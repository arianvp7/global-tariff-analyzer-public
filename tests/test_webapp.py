"""`tariffstudy web`: the research assistant as a local web page whose every passage is a clickable citation.

Most tests serve a four-paragraph corpus written by hand, so the expected links and highlighted text can be
worked out on paper. The last test runs the real check over the full corpus and the 48 + 61 hand-written
questions.
"""

import json
import urllib.error
import urllib.request
from urllib.parse import urlencode

import pytest

from tariffstudy import assistant as A
from tariffstudy import cli
from tariffstudy import webapp as W

# ---------------------------------------------------------------- text fragments, by hand


def test_short_passage_fragment_is_the_whole_passage():
    # 5 words, at most 2 x 4: the whole text, spaces as %20
    assert W.text_fragment("Steel duty is 25 percent.") == "#:~:text=Steel%20duty%20is%2025%20percent."


def test_long_passage_fragment_is_first_and_last_four_words():
    text = "Imports of steel-mill products, aluminum & more rose by 10 percent, the Secretary found, in 2017."
    # first four: "Imports of steel-mill products,"   last four: "Secretary found, in 2017."
    # "-", "," and "&" are reserved in a text directive and must be percent-encoded
    assert W.text_fragment(text) == (
        "#:~:text=Imports%20of%20steel%2Dmill%20products%2C,Secretary%20found%2C%20in%202017.")
    assert "&" not in W.text_fragment("a & b c d e f g h i j")


# ---------------------------------------------------------------- a hand-written corpus

LINES = [
    "Background paragraph one says that the proclamation follows an investigation by the Secretary of Commerce.",
    "The proclamation imposes a tariff of 25 percent on imported steel articles from every country.",
    "Paragraph three explains that comments on the action may be submitted through the federal portal.",
    "Paragraph four, far from the steel passage, names the hearing room in Washington for the hearing.",
]
TEXT = "\n".join(LINES) + "\n"


def _src(sid):
    return A.Source(sid, "Federal Register", f"99 FR 1 (FR Doc. {sid}), Notice", f"title {sid}", "2025-01-01",
                    f"https://example.gov/{sid}")


@pytest.fixture(scope="module")
def tiny():
    return A.Index([(_src("D1"), TEXT)])


@pytest.fixture(scope="module")
def url(tiny):
    with W.running(tiny) as base:
        yield base


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=10) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, ""


def test_server_listens_on_loopback_only(tiny):
    server = W.AssistantServer(tiny, port=0)
    try:
        host, port = server.server_address[:2]
        assert host == "127.0.0.1" and port > 0
        assert server.url == f"http://127.0.0.1:{port}/"
    finally:
        server.server_close()


def test_answer_page_cites_each_passage_with_two_links(url):
    status, page = get(url + "?" + urlencode({"q": "tariff on imported steel articles"}))
    assert status == 200
    # the steel paragraph is line 2: it starts after line 1 and its newline
    start = len(LINES[0]) + 1
    end = start + len(LINES[1])
    official = ("https://example.gov/D1#:~:text=The%20proclamation%20imposes%20a,"
                "articles%20from%20every%20country.")   # last four words
    assert f'<a class="official" href="{official}"' in page
    assert f'<a class="context" href="/source?id=D1&amp;start={start}&amp;end={end}#passage">' in page
    assert f"<blockquote>{LINES[1]}</blockquote>" in page
    assert '<a href="#p1">[1]</a> 99 FR 1' in page   # the summary line names the citation, linked to the passage
    parsed = W._AnswerPage()
    parsed.feed(page)
    assert parsed.passages == len(parsed.official) == len(parsed.context) >= 1
    assert not parsed.refused


def test_context_page_highlights_the_passage_with_one_paragraph_each_side(url):
    start = len(LINES[0]) + 1
    end = start + len(LINES[1])
    status, page = get(url + f"source?id=D1&start={start}&end={end}")
    assert status == 200
    marked = W._ContextPage()
    marked.feed(page)
    assert marked.marked == [LINES[1]]
    assert LINES[0] in page and LINES[2] in page
    assert "hearing room" not in page   # line 4 is two paragraphs away
    assert 'href="https://example.gov/D1"' in page


def test_context_page_only_for_indexed_passages(url):
    assert get(url + "source?id=D1&start=0&end=5")[0] == 404        # not a passage boundary
    assert get(url + "source?id=NOPE&start=0&end=5")[0] == 404
    assert get(url + "source?id=D1&start=x&end=5")[0] == 400
    assert get(url + "source?id=D1")[0] == 400
    assert get(url + "elsewhere")[0] == 404


def test_refusal_shows_the_reason_and_no_links(url):
    status, page = get(url + "?" + urlencode({"q": "cookie recipes with butter"}))
    assert status == 200
    assert "No passage in the corpus answers this." in page
    assert "In no passage: cookie, recipes, butter." in page
    parsed = W._AnswerPage()
    parsed.feed(page)
    assert parsed.refused and parsed.passages == 0 and not parsed.official and not parsed.context


def test_question_is_escaped(url):
    _, page = get(url + "?" + urlencode({"q": "<script>alert(1)</script> steel tariff"}))
    assert "<script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt; steel tariff" in page


def test_json_has_both_links_and_matches_the_page(url):
    status, body = get(url + "api/ask?" + urlencode({"q": "tariff on imported steel articles"}))
    assert status == 200
    d = json.loads(body)
    p = d["passages"][0]
    assert p["text"] == LINES[1] and p["source_id"] == "D1"
    assert p["official_link"] == p["url"] + W.text_fragment(LINES[1])
    assert p["context_link"] == f"/source?id=D1&start={p['start']}&end={p['end']}#passage"
    assert get(url + "api/ask")[0] == 400
    assert not W.check_question(url, "tariff on imported steel articles").problems


def test_check_flags_a_context_page_that_highlights_other_text(url, monkeypatch):
    real = W.context_html

    def wrong(index, sid, start, end):
        return real(index, sid, start, end - 1)   # one character short

    monkeypatch.setattr(W, "context_html", wrong)
    r = W.check_question(url, "tariff on imported steel articles")
    assert r.citations_ok == 0 and "highlights other text" in r.problems[0]
    lines, ok = W.check_lines([r])
    assert not ok and lines[-1].startswith("PROBLEM")


def test_ask_json_is_the_shared_dict(tiny):
    a = tiny.ask("tariff on imported steel articles")
    d = A.as_dict(a)
    assert set(d) == {"question", "terms", "refused", "best_coverage", "missing_terms", "passages"}
    assert d["passages"][0]["text"] == LINES[1]


# ---------------------------------------------------------------- the full corpus


def test_web_check_passes_on_every_question(capsys):
    """Every passage returned for the 48 tuning and 61 hold-out questions and the page's examples carries an
    official link and a
    context page that highlights exactly the quoted text; the counts agree with asking the index directly."""
    assert cli.main(["web", "--check"]) == 0
    out = capsys.readouterr().out
    index = A.Index()
    questions = list(A.load_questions().question) + list(A.load_questions(A.HOLDOUT).question) + W.EXAMPLES
    assert len(questions) == 48 + 61 + 5
    answers = [index.ask(q) for q in questions]
    answered = [a for a in answers if not a.refused]
    passages = sum(len(a.hits) for a in answered)
    assert (f"{len(questions)} questions: {len(answered)} answered with {passages} quoted passages, "
            f"{len(questions) - len(answered)} refused with no links") in out
    assert f"{passages} of {passages} passages have an official link" in out
    assert "PROBLEM" not in out
