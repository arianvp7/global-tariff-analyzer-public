"""Research assistant in the browser: `tariffstudy web`.

The same retrieval as `tariffstudy ask` (assistant.py), served as a web page on 127.0.0.1 only. The page
never writes an answer of its own: an answer is the list of passages the assistant returned, each quoted
verbatim and numbered, and every number is a clickable citation with two links:

- the official document (federalregister.gov or sec.gov), with a text fragment (`#:~:text=first words,
  last words`) that asks the browser to scroll to and highlight the passage. Browsers without text
  fragments, or a page whose text differs from the cached copy, simply open the document at the top;
- "in context": a page of this server showing the passage highlighted inside the cached text it was cut
  from, with the paragraph before and after it. It is served only for a range that is an indexed passage,
  so what it highlights is exactly what the answer quoted.

A refusal shows why (the best coverage against the 57.5% needed, the words in no passage) and no links.

Routes: `/` (form; `/?q=...` answers), `/source?id=...&start=...&end=...` (passage in context) and
`/api/ask?q=...` (the answer as JSON, the fields of `tariffstudy ask --json` plus both links per passage).

`check()` asks questions over HTTP, follows every "in context" link and confirms that it answers 200 and
highlights the same text the answer quoted, and that each official link is the source's URL plus the
passage's text fragment. It does not open the official sites: that needs the network and a browser.
"""

from __future__ import annotations

import html
import json
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, quote, urlencode, urlsplit

from . import assistant

HOST = "127.0.0.1"   # loopback only: the assistant is not reachable from other machines
PORT = 8001          # next to the site preview's 8000, so both can run at once
MAX_QUESTION = 500   # characters; longer questions are cut
FRAGMENT_WORDS = 4   # words at each end of a passage used in its text fragment

EXAMPLES = [
    "What tariff applies to imported automobiles under the 2025 proclamation?",
    "What duty rate applies to steel articles imported from China?",
    "What were Ford's gross tariff costs in 2025?",
    "What share of Nike footwear was manufactured in Vietnam?",
    "What is the best pizza topping in Naples?",
]


# ---------------------------------------------------------------- links

def _encode(words: str) -> str:
    # percent-encode everything a text directive reserves: "," "&" and "-" (quote leaves "-" alone)
    return quote(words, safe="").replace("-", "%2D")


def text_fragment(text: str, words: int = FRAGMENT_WORDS) -> str:
    """`#:~:text=` directive for a passage: the whole passage if it has at most 2 x `words` words,
    otherwise its first and last `words` words as a start,end range."""
    ws = text.split()
    if len(ws) <= 2 * words:
        return "#:~:text=" + _encode(" ".join(ws))
    return f"#:~:text={_encode(' '.join(ws[:words]))},{_encode(' '.join(ws[-words:]))}"


def official_link(hit: assistant.Hit) -> str:
    return hit.source.url + text_fragment(hit.text)


def context_link(hit: assistant.Hit) -> str:
    query = urlencode({"id": hit.source.source_id, "start": hit.passage.start, "end": hit.passage.end})
    return f"/source?{query}#passage"


def answer_dict(answer: assistant.Answer) -> dict:
    out = assistant.as_dict(answer)
    for p, h in zip(out["passages"], answer.hits):
        p["official_link"] = official_link(h)
        p["context_link"] = context_link(h)
    return out


# ---------------------------------------------------------------- pages

STYLE = """
body{font:16px/1.5 -apple-system,"Segoe UI",Helvetica,Arial,sans-serif;max-width:860px;margin:2em auto;
     padding:0 1em;color:#1b1b1b}
h1{font-size:1.5em;margin-bottom:.2em} .note{color:#555;font-size:.9em}
form{display:flex;gap:.5em;margin:1em 0} input[type=text]{flex:1;font-size:1em;padding:.4em}
button{font-size:1em;padding:.4em 1em}
ol.passages{padding-left:0;list-style:none} li.passage{border-top:1px solid #ddd;padding:.8em 0}
blockquote{margin:.4em 0 .4em 1em;padding-left:.8em;border-left:3px solid #2b6cb0}
.cite{font-weight:600} .meta{color:#555;font-size:.85em}
.refused{background:#fff4e5;border:1px solid #f0c36d;padding:.8em}
mark{background:#fff3a3} pre.ctx{white-space:pre-wrap;font:inherit}
"""


def _page(title: str, body: str) -> str:
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><style>{STYLE}</style>'
            f"</head><body>{body}</body></html>")


def _form(question: str = "") -> str:
    examples = "".join(f'<li><a href="/?{urlencode({"q": q})}">{html.escape(q)}</a></li>' for q in EXAMPLES)
    return (
        "<h1>Tariff research assistant</h1>"
        '<p class="note">Answers only by quoting the 16 Federal Register documents behind the event table and '
        "the latest 10-K of 15 companies, each passage with its citation. It matches words, not meaning, and "
        "refuses when no passage covers enough of the question. It runs on this computer only.</p>"
        f'<form action="/" method="get"><input type="text" name="q" value="{html.escape(question)}" '
        f'maxlength="{MAX_QUESTION}" placeholder="Ask about the tariff notices or the 10-Ks" autofocus>'
        "<button>Ask</button></form>"
        f'<details><summary class="note">Example questions</summary><ul>{examples}</ul></details>')


def answer_html(answer: assistant.Answer) -> str:
    """The answer section: numbered quoted passages with clickable citations, or the reason for a refusal."""
    q = html.escape(answer.question)
    if answer.refused:
        why = []
        if answer.best_coverage > 0:
            why.append(f"The best passage covered {answer.best_coverage:.1%} of the question's weighted terms "
                       f"(it needs {assistant.MIN_COVERAGE:.1%}).")
        elif answer.terms:
            why.append(f"No passage contains {min(assistant.MIN_TERMS, len(answer.terms))} of the question's "
                       "terms.")
        else:
            why.append("The question has no search terms once common words are dropped.")
        if answer.missing_terms:
            why.append("In no passage: " + html.escape(", ".join(answer.missing_terms)) + ".")
        return (f'<section class="refused" id="answer"><h2>{q}</h2><p><strong>No passage in the corpus answers '
                f"this.</strong> {' '.join(why)}</p></section>")
    sources = ", ".join(f'<a href="#p{h.rank}">[{h.rank}]</a> {html.escape(h.source.citation.split(" (")[0])}'
                        for h in answer.hits)
    items = []
    for h in answer.hits:
        items.append(
            f'<li class="passage" id="p{h.rank}">'
            f'<span class="cite">[{h.rank}]</span> '
            f'<a class="official" href="{html.escape(official_link(h))}" target="_blank" rel="noopener">'
            f"{html.escape(h.source.kind)}: {html.escape(h.source.citation)}</a>"
            f'<div class="meta">{html.escape(h.source.title)}</div>'
            f"<blockquote>{html.escape(h.text)}</blockquote>"
            f'<div class="meta"><a class="context" href="{html.escape(context_link(h))}">Show in context</a> '
            f"(characters {h.passage.start}-{h.passage.end} of the cached text) &middot; terms "
            f"{html.escape(', '.join(h.terms_matched))} &middot; coverage {h.coverage:.0%}"
            + (f" &middot; from the document's title and date, not the passage: {html.escape(', '.join(h.header_terms))}"
               if h.header_terms else "") + "</div></li>")
    return (f'<section id="answer"><h2>{q}</h2>'
            f"<p>{len(answer.hits)} quoted passage{'s' if len(answer.hits) != 1 else ''} from: {sources}. "
            '<span class="note">Each number links to the official document; "Show in context" opens the '
            "passage in the cached copy it was quoted from.</span></p>"
            f'<ol class="passages">{"".join(items)}</ol></section>')


def home_html(answer: assistant.Answer | None = None) -> str:
    body = _form(answer.question if answer else "")
    if answer is not None:
        body += answer_html(answer)
    return _page("Tariff research assistant", body)


def context_html(index: assistant.Index, source_id: str, start: int, end: int) -> str:
    """The passage highlighted in its cached text, with the paragraph (line) before and after it."""
    text = index.texts[source_id]
    src = index.sources[source_id]
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    line_end = len(text) if line_end == -1 else line_end
    before_start = text.rfind("\n", 0, max(line_start - 1, 0)) + 1 if line_start else 0
    after_end = text.find("\n", line_end + 1)
    after_end = len(text) if after_end == -1 else after_end
    ctx = (html.escape(text[before_start:start]) + f'<mark id="passage">{html.escape(text[start:end])}</mark>'
           + html.escape(text[end:after_end]))
    body = (f'<p><a href="javascript:history.back()">Back to the answer</a> &middot; <a href="/">New question</a></p>'
            f"<h1>{html.escape(src.title)}</h1>"
            f'<p>{html.escape(src.kind)}: <a class="official" href="{html.escape(src.url)}" target="_blank" '
            f'rel="noopener">{html.escape(src.citation)}</a></p>'
            f'<p class="note">Characters {start}-{end} of the cached text, highlighted, with the paragraph '
            "before and after. The cached text was saved from the link above by "
            "<code>tariffstudy fetch</code>.</p>"
            f'<pre class="ctx">{ctx}</pre>')
    return _page(src.title, body)


# ---------------------------------------------------------------- server

class _Handler(BaseHTTPRequestHandler):
    server: "AssistantServer"

    def log_message(self, format, *args):  # noqa: A002 - signature from BaseHTTPRequestHandler
        if not self.server.quiet:
            print(f"  {self.address_string()} {format % args}", flush=True)

    def _send(self, status: int, body: str, kind: str = "text/html; charset=utf-8") -> None:
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _ask(self, query: dict) -> assistant.Answer | None:
        q = " ".join(query.get("q", [""])[0].split())[:MAX_QUESTION]
        return self.server.ask(q) if q else None

    def do_GET(self) -> None:  # noqa: N802 - name from BaseHTTPRequestHandler
        parts = urlsplit(self.path)
        query = parse_qs(parts.query)
        if parts.path == "/":
            self._send(200, home_html(self._ask(query)))
        elif parts.path == "/api/ask":
            answer = self._ask(query)
            if answer is None:
                self._send(400, json.dumps({"error": "give a question as ?q=..."}), "application/json")
            else:
                self._send(200, json.dumps(answer_dict(answer), indent=2), "application/json")
        elif parts.path == "/source":
            try:
                sid = query["id"][0]
                start, end = int(query["start"][0]), int(query["end"][0])
            except (KeyError, ValueError):
                self._send(400, _page("Bad request", "<p>Needs id, start and end.</p>"))
                return
            if (sid, start, end) not in self.server.ranges:
                self._send(404, _page("Not found", "<p>No indexed passage has that source and range.</p>"))
                return
            self._send(200, context_html(self.server.index, sid, start, end))
        else:
            self._send(404, _page("Not found", '<p>Not found. <a href="/">Ask a question</a>.</p>'))


class AssistantServer(ThreadingHTTPServer):
    """The web assistant on 127.0.0.1:`port` (0 picks a free port), not yet running."""

    daemon_threads = True

    def __init__(self, index: assistant.Index | None = None, port: int = PORT, quiet: bool = True):
        self.index = assistant.Index() if index is None else index
        self.ranges = {(p.source_id, p.start, p.end) for p in self.index.passages}
        self.quiet = quiet
        self._lock = threading.Lock()   # one SQLite connection, shared by the request threads
        super().__init__((HOST, port), _Handler)

    def ask(self, question: str) -> assistant.Answer:
        with self._lock:
            return self.index.ask(question)

    @property
    def url(self) -> str:
        host, port = self.server_address[:2]
        return f"http://{host}:{port}/"


class running:
    """`with running(index) as url:` serves the assistant on a free loopback port in a background thread."""

    def __init__(self, index: assistant.Index | None = None, port: int = 0):
        self.server = AssistantServer(index, port)

    def __enter__(self) -> str:
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self.server.url

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


# ---------------------------------------------------------------- check

class _AnswerPage(HTMLParser):
    """The citations of an answer page: official and context links, in order."""

    def __init__(self):
        super().__init__()
        self.official: list[str] = []
        self.context: list[str] = []
        self.passages = 0
        self.refused = False

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        cls = a.get("class", "")
        if tag == "a" and cls in ("official", "context"):
            getattr(self, cls).append(a["href"])
        elif tag == "li" and cls == "passage":
            self.passages += 1
        elif tag == "section" and cls == "refused":
            self.refused = True


class _ContextPage(HTMLParser):
    """The text inside <mark id="passage"> of a context page."""

    def __init__(self):
        super().__init__()
        self.marked: list[str] = []
        self._in = False

    def handle_starttag(self, tag, attrs):
        if tag == "mark" and dict(attrs).get("id") == "passage":
            self._in = True
            self.marked.append("")

    def handle_endtag(self, tag):
        if tag == "mark":
            self._in = False

    def handle_data(self, data):
        if self._in:
            self.marked[-1] += data


def _get(url: str) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return r.status, r.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        return exc.code, ""


@dataclass
class Checked:
    question: str
    refused: bool
    passages: int = 0          # quoted passages on the answer page
    citations_ok: int = 0      # passages whose two links passed every check
    problems: list[str] = field(default_factory=list)


def check_question(base: str, question: str) -> Checked:
    """Ask over HTTP and check every citation on the answer page against the JSON answer."""
    status, page = _get(base + "?" + urlencode({"q": question}))
    st_json, body = _get(base + "api/ask?" + urlencode({"q": question}))
    out = Checked(question, refused=False)
    if status != 200 or st_json != 200:
        out.problems.append(f"answer page {status}, JSON {st_json}")
        return out
    answer = json.loads(body)
    parsed = _AnswerPage()
    parsed.feed(page)
    out.refused, out.passages = parsed.refused, parsed.passages
    if answer["refused"] != parsed.refused:
        out.problems.append("page and JSON disagree on refusing")
    if answer["refused"]:
        if parsed.passages or parsed.official or parsed.context:
            out.problems.append("a refusal shows passages or links")
        return out
    n = len(answer["passages"])
    if not (parsed.passages == len(parsed.official) == len(parsed.context) == n):
        out.problems.append(f"{n} passages but {parsed.passages} items, {len(parsed.official)} official and "
                            f"{len(parsed.context)} context links")
        return out
    for p, official, context in zip(answer["passages"], parsed.official, parsed.context):
        problems = []
        if official != p["url"] + text_fragment(p["text"]) or official != p["official_link"]:
            problems.append(f"[{p['rank']}] official link is not the source URL plus the passage fragment")
        if context != p["context_link"]:
            problems.append(f"[{p['rank']}] context link differs from the JSON")
        st, ctx = _get(base + context.lstrip("/").split("#")[0])
        marked = _ContextPage()
        marked.feed(ctx)
        if st != 200:
            problems.append(f"[{p['rank']}] context page answered {st}")
        elif marked.marked != [p["text"]]:
            problems.append(f"[{p['rank']}] context page highlights other text than the quote")
        out.problems += problems
        out.citations_ok += not problems
    return out


def check(base: str, questions: list[str]) -> list[Checked]:
    return [check_question(base, q) for q in questions]


def check_lines(results: list[Checked]) -> tuple[list[str], bool]:
    """The report printed by `tariffstudy web --check`, and whether every check passed."""
    answered = [r for r in results if not r.refused]
    passages = sum(r.passages for r in answered)
    ok = sum(r.citations_ok for r in answered)
    lines = [f"{len(results)} questions: {len(answered)} answered with {passages} quoted passages, "
             f"{len(results) - len(answered)} refused with no links",
             f"{ok} of {passages} passages have an official link (source URL plus text fragment) and a context "
             "page that answered 200 and highlights the quoted text"]
    bad = [r for r in results if r.problems]
    for r in bad:
        lines.append(f"PROBLEM {r.question!r}: " + "; ".join(r.problems))
    return lines, not bad
