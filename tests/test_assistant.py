"""Research assistant: passages, coverage, refusal, citations and the verbatim guarantee."""

import json
import math

import pytest

from tariffstudy import assistant as A
from tariffstudy import cli, edgar, federal_register

# ---------------------------------------------------------------- passages


def test_passages_are_character_ranges_of_prose_lines():
    text = (
        "Short heading\n"                                                            # 2 words: skipped
        "Steel articles from all countries are subject to an additional duty of 25 percent from today on.\n"
        "9701.10.00........ Paintings, drawings and pastels, executed entirely by hand, whether or not framed\n"
        "2024 2023 2022 1,234 5,678 9,012 3,456 7,890 1,111 2,222 3,333 Net sales\n"  # table row: 2 of 12 alpha
    )
    ps = A.passages("X", text)
    assert len(ps) == 1
    assert ps[0].start == len("Short heading\n")
    assert text[ps[0].start:ps[0].end] == (
        "Steel articles from all countries are subject to an additional duty of 25 percent from today on.")


def test_long_paragraph_is_cut_at_sentence_ends():
    s1 = "One two three four five six seven eight nine ten eleven twelve."   # 12 words
    s2 = "Imports from the U.S. rose by ten percent in the year to March."    # 13 words, "U.S." is no boundary
    s3 = "A third sentence closes the paragraph here."                         # 7 words
    line = f"{s1} {s2} {s3}"
    ps = A.passages("X", "intro line of the document that is long enough to be one passage too\n" + line + "\n",
                    max_words=25)
    off = len("intro line of the document that is long enough to be one passage too\n")
    full = "intro line of the document that is long enough to be one passage too\n" + line + "\n"
    got = [full[p.start:p.end] for p in ps[1:]]
    assert got == [f"{s1} {s2}", s3]            # 12 + 13 = 25 fits, adding 7 would not
    assert ps[1].start == off


# ---------------------------------------------------------------- query parsing


def test_query_terms_drop_question_words_and_keep_numbers():
    assert A.query_terms("What is the 25 percent tariff on steel, and when did it start?") == [
        "25", "percent", "tariff", "steel", "start"]
    assert A.query_terms("What is it?") == []


def test_company_names_scope_the_search():
    assert A.named_companies("How much did tariffs cost General Motors in 2025?")[0] == ["GM"]
    tickers, rest = A.named_companies("What did Harley-Davidson's 10-K say about EU tariffs?")
    assert tickers == ["HOG"] and "harley" not in rest
    assert A.named_companies("Compare Ford Motor and Deere")[0] == ["F", "DE"]
    assert A.named_companies("Who affords the tariff?")[0] == []  # "ford" only as a whole word


# ---------------------------------------------------------------- coverage and refusal on a tiny corpus


def _src(sid):
    return A.Source(sid, "Federal Register", f"cite {sid}", f"title {sid}", "2025-01-01", f"https://x/{sid}")


@pytest.fixture(scope="module")
def tiny():
    docs = {
        "D1": "The proclamation imposes a tariff of 25 percent on imported steel articles from every country.\n",
        "D2": "The proclamation imposes a tariff of 10 percent on imported aluminum articles from every country.\n",
        "D3": "Comments on the proposed action must be submitted through the federal portal by the stated date.\n",
        "D4": "The hearing on the proposed action will be held in the main hearing room in Washington on that date.\n",
    }
    return A.Index([(_src(k), v) for k, v in docs.items()])


def test_idf_matches_bm25_formula(tiny):
    assert len(tiny) == 4
    assert tiny.idf(1) == pytest.approx(math.log(3.5 / 1.5 + 1))   # 1.2040
    assert tiny.idf(2) == pytest.approx(math.log(2.0))             # 0.6931


def test_coverage_by_hand_and_ranking(tiny):
    # "steel" is in D1 only (idf 1.2040); "proclamation" is in D1 and D2 (idf 0.6931)
    a = tiny.ask("steel proclamation")
    assert [h.source.source_id for h in a.hits] == ["D1"]  # D2 has one of the two terms: below MIN_TERMS
    assert a.hits[0].coverage == pytest.approx(1.0)
    # "aluminum" D2 only (1.2040), "proclamation" D1, D2 (0.6931), "hearing" D4 only (1.2040)
    a = tiny.ask("aluminum proclamation hearing", min_coverage=0.6)
    w_al, w_pr, w_he = math.log(3.5 / 1.5 + 1), math.log(2.0), math.log(3.5 / 1.5 + 1)
    assert [h.source.source_id for h in a.hits] == ["D2"]
    assert a.hits[0].coverage == pytest.approx((w_al + w_pr) / (w_al + w_pr + w_he))  # 0.6118
    assert tiny.ask("aluminum proclamation hearing").refused  # below MIN_COVERAGE (0.62)
    assert a.hits[0].terms_matched == ["aluminum", "proclamation"]


def test_refuses_below_the_threshold_and_names_missing_terms(tiny):
    # "proclamation" (0.6931) is found; "bourbon" and "whiskey" are in no passage: idf(0) = log(4.5/0.5 + 1)
    a = tiny.ask("bourbon whiskey proclamation")
    assert a.refused and a.hits == []
    assert a.missing_terms == ["bourbon", "whiskey"]
    assert "No passage in the corpus answers this" in A.render(a)
    # the same question is answered when the threshold is lowered below its coverage
    a2 = tiny.ask("proclamation steel bourbon", min_coverage=0.5)
    cov = (math.log(2.0) + math.log(3.5 / 1.5 + 1)) / (math.log(2.0) + math.log(3.5 / 1.5 + 1) + math.log(10))
    assert a2.best_coverage == pytest.approx(cov)  # 0.4519 < 0.5
    assert a2.refused
    assert not tiny.ask("proclamation steel bourbon", min_coverage=0.45).refused


def test_header_terms_count_at_the_header_weight_by_hand():
    # Two documents with the same sentence; only D2's header says "February 2025" and "Canada".
    line = "All articles shall be subject to an additional 25 percent ad valorem rate of duty from that date.\n"
    other = "The Secretary shall publish a notice describing the procedures for the requests for exclusion.\n"
    d1 = A.Source("D1", "Federal Register", "c1", "t1", "2025-01-01", "u1", "Steel order. Proclamation 1. May 2018")
    d2 = A.Source("D2", "Federal Register", "c2", "t2", "2025-01-01", "u2", "Canada order. Executive Order 2. "
                  "February 2025")
    ix = A.Index([(d1, line + other), (d2, line + other)])
    assert len(ix) == 4
    q = "What additional duty applies to Canada in February 2025?"
    assert A.query_terms(q) == ["additional", "duty", "applies", "canada", "february", "2025"]
    # without the header: "applies", "canada", "february", "2025" are in no passage (idf log(4.5/0.5+1) = log 10);
    # "additional" and "duty" are in 2 of 4 passages (idf log(2.5/2.5+1) = log 2); best covers 2 log2 / total
    w2, w0 = math.log(2.0), math.log(10.0)
    a0 = ix.ask(q, min_coverage=0, header_weight=0)
    assert a0.best_coverage == pytest.approx(2 * w2 / (2 * w2 + 4 * w0))  # 0.1308
    assert a0.missing_terms == ["applies", "canada", "february", "2025"]
    # with the header: "canada", "february", "2025" are in D2's two passages' header (df 2, idf log 2), at half
    # weight; "applies" stays in nothing. D2's first passage: 2 log2 + 0.5 * 3 log2 of 5 log2 + log 10
    a = ix.ask(q, min_coverage=0, header_weight=0.5)
    top = a.hits[0]
    assert top.source.source_id == "D2" and top.text == line.strip()
    assert top.coverage == pytest.approx((2 * w2 + 0.5 * 3 * w2) / (5 * w2 + w0))  # 0.4757
    assert top.header_terms == ["canada", "february", "2025"]
    assert top.terms_matched == ["additional", "duty", "canada", "february", "2025"]
    assert a.hits[1].source.source_id == "D1" and a.hits[1].header_terms == []
    assert a.missing_terms == ["applies"]
    assert "from the document's title and date, not the passage: canada, february, 2025" in A.render(a)
    assert A.as_dict(a)["passages"][0]["header_terms"] == ["canada", "february", "2025"]


def test_federal_register_headers_by_hand():
    heads = {s.source_id: s.header for s, _ in A.federal_register_sources()}
    assert heads["FR 2018-05477"] == "Adjusting Imports of Aluminum Into the United States. Proclamation 9704. March 2018"
    assert heads["FR 2025-02406"] == ("Imposing Duties To Address the Flow of Illicit Drugs Across Our Northern "
                                      "Border. Executive Order 14193. February 2025")
    # signed March 26, published April 3
    assert heads["FR 2025-05930"].endswith("Proclamation 10908. March 2025 April 2025")
    assert heads["FR 2019-09681"].endswith(". Notice. May 2019. USTR Trade Representative")
    assert all(heads.values()) and len(heads) == 16
    assert all(s.header == "" for s, _ in A.filing_sources())


def test_ties_in_coverage_are_broken_by_bm25(tiny):
    a = tiny.ask("proposed action date")
    assert [h.source.source_id for h in a.hits] == ["D3", "D4"]  # both cover all three terms
    assert a.hits[0].bm25 <= a.hits[1].bm25  # FTS5 bm25(): lower is better; D3 is the shorter passage


# ---------------------------------------------------------------- the real corpus


@pytest.fixture(scope="module")
def index():
    return A.Index()


def _cached_texts():
    """The cached corpus read straight from disk, not through the assistant."""
    out = {f"FR {n}": federal_register.load_text(n) for n in federal_register.load()}
    for r in edgar.load_filings().itertuples():
        out[f"10-K {r.ticker}"] = edgar.text_for(r)
    return out


def test_every_indexed_passage_is_verbatim_in_the_cached_corpus(index):
    texts = _cached_texts()
    assert set(index.sources) == set(texts) and len(texts) == 31
    stored = dict(index.con.execute("SELECT rowid, body FROM passages"))
    assert len(stored) == len(index.passages)
    for i, p in enumerate(index.passages):
        assert stored[i] == texts[p.source_id][p.start:p.end]


def test_every_returned_passage_exists_verbatim(index):
    texts = _cached_texts()
    questions = list(A.load_questions().question) + list(A.load_questions(A.HOLDOUT).question) + [
        "What did USTR say about retaliation by China?",
        "Which companies mention reciprocal tariffs?",
        "steel",
    ]
    returned = 0
    for q in questions:
        for h in index.ask(q, k=10).hits:
            assert h.text in texts[h.source.source_id]
            assert texts[h.source.source_id][h.passage.start:h.passage.end] == h.text
            returned += 1
    assert returned > 300


def test_citations_point_at_the_official_record(index):
    a = index.ask("How many tariff subheadings were on the proposed list of Chinese products worth $200 billion?")
    h = next(h for h in a.hits if h.source.source_id == "FR 2018-15090")
    assert h.source.citation == "83 FR 33608 (FR Doc. 2018-15090), Notice, published 2018-07-17"
    assert h.source.url.startswith("https://www.federalregister.gov/documents/2018/07/17/2018-15090/")
    a = index.ask("What share of Nike footwear was manufactured in Vietnam?")
    assert {h.source.source_id for h in a.hits} == {"10-K NKE"}
    assert a.hits[0].source.url.startswith("https://www.sec.gov/Archives/edgar/data/320187/")


def test_unrelated_questions_are_refused(index):
    for q in ["What is a good recipe for chocolate chip cookies?", "How do I renew a US passport?",
              "Who won the 2018 FIFA World Cup?"]:
        assert index.ask(q).refused, q


# ---------------------------------------------------------------- question set and evaluation


def test_question_set_is_well_formed(index):
    q = A.load_questions()
    assert len(q) == 48 and q.qid.is_unique
    assert set(q.split) == {"dev", "test"}
    answerable = q[q.expect != "refuse"]
    assert len(answerable) == 34
    for r in answerable.itertuples():
        sources = [s.strip() for s in r.expect.split(";")]
        assert all(s in index.texts for s in sources), r.qid
        # the phrase is in every listed source
        assert all(r.answer_contains.lower() in index.texts[s].lower() for s in sources), r.qid
    assert (q[q.expect == "refuse"].answer_contains == "").all()


def test_holdout_set_is_separate_and_its_labels_check_out(index):
    q = A.load_questions(A.HOLDOUT)
    tuning = A.load_questions()
    assert len(q) == 61 and q.qid.is_unique and set(q.split) == {"holdout"}
    assert not set(q.qid) & set(tuning.qid)
    assert not {s.lower() for s in q.question} & {s.lower() for s in tuning.question}
    answerable = q[q.expect != "refuse"]
    assert (len(answerable), len(q) - len(answerable)) == (25, 36)
    for r in answerable.itertuples():
        sources = [s.strip() for s in r.expect.split(";")]
        assert all(s in index.texts for s in sources), r.qid
        assert all(r.answer_contains.lower() in index.texts[s].lower() for s in sources), r.qid
    # every cached text holding the phrase is listed, except where the phrase is generic and the question
    # names one document's subject (checked by hand: H02 aluminum not steel, H08 Mexico, H11 auto parts,
    # H13 Mexico, H20 Whirlpool, H22 Apple, H23 Nucor, H24 a decision not a hearing or a date)
    hand_checked = {"H02", "H08", "H11", "H13", "H20", "H22", "H23", "H24"}
    for r in answerable.itertuples():
        holders = {s for s, t in index.texts.items() if r.answer_contains.lower() in t.lower()}
        if r.qid not in hand_checked:
            assert holders == {s.strip() for s in r.expect.split(";")}, r.qid
    # the things the refuse questions ask about are in no cached text
    for word in ["almond", "toyota", "softwood", "smoot-hawley", "phase one", "nvidia", "mona lisa", "kilimanjaro"]:
        assert not any(word in t.lower() for t in index.texts.values()), word
    assert (q[q.expect == "refuse"].answer_contains == "").all()


def test_is_hit_needs_the_source_and_the_phrase(tiny):
    a = tiny.ask("steel proclamation")
    assert A.is_hit(a, "D1", "25 PERCENT")
    assert not A.is_hit(a, "D2", "25 percent")
    assert not A.is_hit(a, "D1;D2", "10 percent")


def test_scores_arithmetic():
    import pandas as pd
    res = pd.DataFrame({
        "answerable": [True, True, True, False, False],
        "refused": [False, False, True, True, False],
        "hit_at_5": [True, False, False, None, None],
        "correct_decision": [True, True, False, True, False],
    })
    s = A.scores(res)
    assert s["hit_rate_at_5"] == pytest.approx(1 / 3, abs=1e-3)
    assert s["refusal_accuracy"] == pytest.approx(3 / 5)
    assert (s["false_refusals"], s["false_answers"]) == (1, 1)


def test_settings_are_the_ones_the_tuning_questions_choose(index):
    q = A.load_questions()
    chosen, grid = A.choose_min_coverage(index, q)
    assert chosen == A.MIN_COVERAGE == 0.62
    assert len(grid) == 41
    # version 1.0.0: no header, threshold chosen on the development half
    assert A.choose_min_coverage(index, q[q.split == "dev"], header_weight=0)[0] == A.V1["min_coverage"]
    # every header weight but 0 and 0.75 gives the same tuning score; 0.5 is a round value inside that range
    by_w = {g["header_weight"]: g["hit_rate_at_5"] + g["refusal_accuracy"] for g in A.tuning_grid(index, q)}
    plateau = {w for w, v in by_w.items() if v == pytest.approx(0.941 + 0.938)}
    assert plateau == set(A.HEADER_WEIGHTS) - {0.0, 0.75}
    assert by_w[0.75] > by_w[0.5] > by_w[0.0]
    assert A.HEADER_WEIGHT in plateau


def test_scores_of_both_versions_on_both_question_sets(index):
    """The numbers in results.md and the README; header weight 0 reproduces version 1.0.0 exactly."""
    tune = A.compare_on(index, A.load_questions())
    hold = A.compare_on(index, A.load_questions(A.HOLDOUT))
    got = {(name, v): (c["scores"]["hit_rate_at_5"], c["scores"]["refusal_accuracy"],
                       c["scores"]["false_refusals"], c["scores"]["false_answers"])
           for name, cmp in (("tuning", tune), ("holdout", hold)) for v, c in cmp.items()}
    assert got == {
        ("tuning", "v1.0.0"): (0.882, 0.896, 1, 4),    # as published for 1.0.0: 30 of 34, 43 of 48
        ("tuning", "current"): (0.941, 0.938, 0, 3),   # 32 of 34, 45 of 48
        ("holdout", "v1.0.0"): (0.64, 0.738, 7, 9),    # 16 of 25, 45 of 61
        ("holdout", "current"): (0.68, 0.787, 6, 7),   # 17 of 25, 48 of 61
    }
    # every off-topic hold-out question is refused by both versions
    off = ["H54", "H55", "H56", "H57", "H58", "H59", "H60"]
    for v in ("v1.0.0", "current"):
        r = hold[v]["results"].set_index("qid")
        assert r.loc[off, "refused"].all()


# ---------------------------------------------------------------- optional Ollama summary


class _Resp:
    def __init__(self, body):
        self.body = body

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_summary_sends_only_the_passages_to_the_local_model(tiny):
    a = tiny.ask("steel proclamation")
    seen = {}

    def opener(req, timeout):
        seen["url"], seen["body"] = req.full_url, json.loads(req.data)
        return _Resp(json.dumps({"response": " A 25 percent tariff [1]. "}).encode())

    out = A.summarize(a, model="m", url="http://localhost:11434/", opener=opener)
    assert out == "A 25 percent tariff [1]."
    assert seen["url"] == "http://localhost:11434/api/generate"
    assert seen["body"]["model"] == "m" and seen["body"]["stream"] is False
    assert "[1] (cite D1)\nThe proclamation imposes a tariff of 25 percent" in seen["body"]["prompt"]
    assert "aluminum" not in seen["body"]["prompt"]
    with pytest.raises(ValueError):
        A.summarize(tiny.ask("bourbon whiskey"), opener=opener)


def test_ask_command_is_off_line_by_default(capsys, monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("ask must not open a connection without --summary")

    monkeypatch.setattr("urllib.request.urlopen", no_network)
    assert cli.main(["ask", "--json", "-k", "2", "What", "tariff", "applies", "to", "imported", "automobiles?"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert not out["refused"] and len(out["passages"]) == 2
    texts = _cached_texts()
    for p in out["passages"]:
        assert texts[p["source_id"]][p["start"]:p["end"]] == p["text"]
    assert cli.main(["ask", "What is the boiling point of water at sea level?"]) == 0
    assert "No passage in the corpus answers this" in capsys.readouterr().out
