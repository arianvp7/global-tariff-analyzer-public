"""Research assistant: cited passage retrieval over Federal Register notices and 10-K filings.

The assistant answers only with text that is already in the corpus, and
says so when it has nothing.

Corpus. The cached full text of the 16 Federal Register documents in the
event table (federal_register_text/) and of the 15 cached 10-Ks
(sec_10k_text/). Both are stored one paragraph per line.

Passages. Every paragraph of at least MIN_WORDS words becomes one or more
passages: a paragraph longer than MAX_WORDS words is cut at sentence ends
into pieces of at most MAX_WORDS words (a single longer sentence stays
whole). A passage is stored as a character range of its document's cached
text, so it is the text verbatim. Rows of tables are skipped: lines with a
dot leader (annex lists of HTS subheadings) and lines where fewer than
MIN_ALPHA of the words contain a letter (financial tables).

Search. The question is lower-cased and cut into words; common words
(STOPWORDS) are dropped. A question that names one of the 15 companies
(COMPANY_NAMES) is searched in that company's 10-K only, without the name. SQLite FTS5 with the Porter stemmer looks up every
passage containing any of the remaining terms and ranks them by BM25
(Robertson and Zaragoza 2009), the standard term-frequency, inverse
document frequency score.

Document header. A passage rarely repeats what its document is: "the
February 2025 order on Canada" is said by the order's title and date, not by
the sentence that sets the rate. So each Federal Register document has a
short header (source_header(): its title, "Proclamation 9705" or "Executive
Order 14257" or "Notice", the month and year it was signed and published,
and "USTR" for the Trade Representative's notices), indexed in a second FTS5
table. A question term that is in a passage's header but not in its text
still counts for that passage, at HEADER_WEIGHT of its weight. 10-Ks get no
header: a question that names the company is already searched in its 10-K
only. With header_weight=0 the search is exactly the one of version 1.0.0.

Coverage, ranking and refusal. BM25 always ranks something first, even for
a question the corpus cannot answer. So each of the CANDIDATES best BM25
passages also gets a coverage score: the share of the question's terms it
contains, each term weighted by its BM25 inverse document frequency (rare
terms count more, and a term that is in no passage at all counts most;
document frequency counts a passage when the term is in its text or its
header). Passages with fewer than MIN_TERMS of the terms are dropped. If
the best remaining passage covers less than MIN_COVERAGE, the assistant
refuses; otherwise it returns the TOP_K passages with the highest coverage,
ties broken by BM25.

The settings were chosen on the 48 hand-written tuning questions
(data/assistant_questions.csv), never on the 61 hold-out questions
(data/assistant_holdout.csv, issue #46). Ranking by coverage found more
answers than ranking by BM25 alone (version 1.0.0). With the header, every
HEADER_WEIGHT from 0.25 to 1.0 gave the same tuning score except 0.75, one
question better; 0.5 was taken as a round value inside that range, not the
one-question spike. At 0.5,
every threshold from 0.59 to 0.65 gave the best tuning score (hit rate plus
refusal accuracy), so MIN_COVERAGE is the middle, 0.62. tuning_grid() and
choose_min_coverage() repeat both searches.

Summary. With summarize(), a local Ollama model may be asked for a short
answer that cites the returned passages by number. It is off by default,
only runs when passages were found, sends nothing outside the machine (the
default address is localhost) and is labelled as model text, not a quote.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import textwrap
import urllib.request
from dataclasses import dataclass, field

import pandas as pd

from . import edgar, federal_register, paths

MIN_WORDS = 12
MAX_WORDS = 120
MIN_ALPHA = 0.6
CANDIDATES = 200
TOP_K = 5
MIN_COVERAGE = 0.62
MIN_TERMS = 2
HEADER_WEIGHT = 0.5
V1 = {"header_weight": 0.0, "min_coverage": 0.575}  # version 1.0.0, chosen on the dev half only
QUESTIONS = paths.DATA / "assistant_questions.csv"
HOLDOUT = paths.DATA / "assistant_holdout.csv"  # never used to choose a setting (issue #46)

OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.2"

# Question words and function words. Kept short on purpose: domain words such
# as "tariff", "duty" or "percent" are never dropped.
STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers
him his how i if in into is it its itself just me more most my no nor not now of off on once only or other our
ours out over own same she should so some such than that the their theirs them then there these they this those
through to too under until up very was we were what when where which while who whom why will with would you your
yours tell say says said give list show explain describe much many kind
""".split())

# Names a question may use for each company, hand-written. A question that
# names a company searches only that company's 10-K, and the name itself is
# not a search term (filings call themselves "GM", "the Company" or "we").
COMPANY_NAMES = {
    "AAPL": ["apple"], "BBY": ["best buy"], "NKE": ["nike"], "HAS": ["hasbro"], "MAT": ["mattel"],
    "WHR": ["whirlpool"], "NUE": ["nucor"], "AA": ["alcoa"], "F": ["ford motor", "ford"],
    "GM": ["general motors", "gm"], "HOG": ["harley-davidson", "harley davidson", "harley"],
    "CAT": ["caterpillar"], "DE": ["john deere", "deere"], "BA": ["boeing"], "TSN": ["tyson foods", "tyson"],
}

_LEADER = re.compile(r"\.{5,}")
_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class Source:
    source_id: str      # "FR 2018-15090" or "10-K GM"
    kind: str           # "Federal Register" or "SEC 10-K"
    citation: str       # how to cite it
    title: str
    date: str           # publication or filing date
    url: str
    header: str = ""    # what the document is: title, type, month and year (Federal Register only)


@dataclass(frozen=True)
class Passage:
    source_id: str
    start: int          # character range in the source's cached text
    end: int


@dataclass
class Hit:
    rank: int
    source: Source
    passage: Passage
    text: str
    bm25: float         # FTS5 bm25(): lower is better
    coverage: float
    terms_matched: list[str]
    header_terms: list[str] = field(default_factory=list)  # matched only through the document's header


@dataclass
class Answer:
    question: str
    terms: list[str]
    hits: list[Hit]
    missing_terms: list[str] = field(default_factory=list)  # terms in no passage at all
    best_coverage: float = 0.0

    @property
    def refused(self) -> bool:
        return not self.hits


# ---------------------------------------------------------------- corpus

_ACT = re.compile(r"\b(Proclamation \d+|Executive Order \d+)")
_MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
           "November", "December"]


def source_header(d: dict, text: str) -> str:
    """What a Federal Register document is, in the words a question uses for it.

    The title; the act named in the first lines of the text ("Proclamation 9705",
    "Executive Order 14257"), or "Notice"; the month and year of signing and of
    publication; and "USTR Trade Representative" for the Trade Representative's notices.
    """
    act = _ACT.search(text[:700])
    kind = act.group(1) if act else ("Notice" if d["type"] == "Notice" else "")
    months = []
    for day in (d.get("signing_date"), d["publication_date"]):
        if day:
            m = f"{_MONTHS[int(day[5:7]) - 1]} {day[:4]}"
            if m not in months:
                months.append(m)
    ustr = "USTR Trade Representative" if any("Trade Representative" in a for a in d.get("agencies", [])) else ""
    return ". ".join(x for x in [d["title"], kind, " ".join(months), ustr] if x)


def federal_register_sources() -> list[tuple[Source, str]]:
    out = []
    for number, d in sorted(federal_register.load().items()):
        text = federal_register.load_text(number)
        out.append((Source(f"FR {number}", "Federal Register",
                           f"{d['citation']} (FR Doc. {number}), {d['type']}, published {d['publication_date']}",
                           d["title"], d["publication_date"], d["html_url"], source_header(d, text)),
                    text))
    return out


def filing_sources() -> list[tuple[Source, str]]:
    out = []
    for r in edgar.load_filings().itertuples():
        out.append((Source(f"10-K {r.ticker}", "SEC 10-K",
                           f"{r.name}, Form 10-K for the year ended {r.report_date}, filed {r.filing_date} "
                           f"(accession {r.accession})",
                           f"{r.name} annual report", r.filing_date, r.url),
                    edgar.text_for(r)))
    return out


def load_corpus() -> list[tuple[Source, str]]:
    return federal_register_sources() + filing_sources()


def _is_prose(line: str) -> bool:
    words = line.split()
    if len(words) < MIN_WORDS or _LEADER.search(line):
        return False
    return sum(any(c.isalpha() for c in w) for w in words) / len(words) >= MIN_ALPHA


def passages(source_id: str, text: str, max_words: int = MAX_WORDS) -> list[Passage]:
    """Passages of one cached text, as character ranges (see the module docstring)."""
    out = []
    pos = 0
    for line in text.split("\n"):
        line_start, pos = pos, pos + len(line) + 1
        if not _is_prose(line):
            continue
        spans, cursor = [], 0
        for s in edgar.sentences(line):
            i = line.index(s, cursor)
            spans.append((i, i + len(s), len(s.split())))
            cursor = i + len(s)
        chunk: list[tuple[int, int, int]] = []
        for span in spans:
            if chunk and sum(w for *_, w in chunk) + span[2] > max_words:
                out.append(Passage(source_id, line_start + chunk[0][0], line_start + chunk[-1][1]))
                chunk = []
            chunk.append(span)
        if chunk:
            out.append(Passage(source_id, line_start + chunk[0][0], line_start + chunk[-1][1]))
    return out


# ---------------------------------------------------------------- index

class Index:
    """An in-memory SQLite FTS5 index of every passage in the corpus."""

    def __init__(self, corpus: list[tuple[Source, str]] | None = None):
        corpus = load_corpus() if corpus is None else corpus
        self.sources = {s.source_id: s for s, _ in corpus}
        self.texts = {s.source_id: t for s, t in corpus}
        self.passages = [p for s, t in corpus for p in passages(s.source_id, t)]
        self.con = sqlite3.connect(":memory:", check_same_thread=False)  # webapp.py locks around it
        self.con.execute("CREATE VIRTUAL TABLE passages USING fts5(body, tokenize='porter unicode61')")
        self.con.executemany("INSERT INTO passages(rowid, body) VALUES (?, ?)",
                             ((i, self.text(p)) for i, p in enumerate(self.passages)))
        self.con.execute("CREATE VIRTUAL TABLE headers USING fts5(source_id UNINDEXED, body, "
                         "tokenize='porter unicode61')")
        self.con.executemany("INSERT INTO headers(source_id, body) VALUES (?, ?)",
                             ((s.source_id, s.header) for s in self.sources.values() if s.header))
        self.con.commit()
        self.by_source: dict[str, list[int]] = {}
        for i, p in enumerate(self.passages):
            self.by_source.setdefault(p.source_id, []).append(i)

    def text(self, p: Passage) -> str:
        return self.texts[p.source_id][p.start:p.end]

    def __len__(self) -> int:
        return len(self.passages)

    def _rows(self, match: str, limit: int | None = None) -> list[tuple[int, float]]:
        sql = "SELECT rowid, bm25(passages) FROM passages WHERE passages MATCH ? ORDER BY bm25(passages)"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return self.con.execute(sql, (match,)).fetchall()

    def idf(self, df: int) -> float:
        """BM25 inverse document frequency, as in FTS5's own bm25()."""
        n = len(self.passages)
        return math.log((n - df + 0.5) / (df + 0.5) + 1)

    def header_sources(self, term: str) -> set[str]:
        """Sources whose header contains the term (same Porter stemming as the passages)."""
        return {s for (s,) in self.con.execute("SELECT source_id FROM headers WHERE headers MATCH ?", (f'"{term}"',))}

    def ask(self, question: str, k: int = TOP_K, min_coverage: float = MIN_COVERAGE,
            min_terms: int = MIN_TERMS, header_weight: float = HEADER_WEIGHT) -> Answer:
        tickers, rest = named_companies(question)
        terms = query_terms(rest)
        if not terms:
            return Answer(question, terms, [])
        scope = {f"10-K {t}" for t in tickers}

        def in_scope(rowid: int) -> bool:
            return not scope or self.passages[rowid].source_id in scope

        in_text = {t: {r for r, _ in self._rows(f'"{t}"') if in_scope(r)} for t in terms}
        in_header = {t: set() for t in terms}
        if header_weight > 0:
            for t in terms:
                in_header[t] = {r for s in self.header_sources(t) for r in self.by_source.get(s, [])
                                if in_scope(r)} - in_text[t]
        holders = {t: in_text[t] | in_header[t] for t in terms}
        weight = {t: self.idf(len(holders[t])) for t in terms}
        total = sum(weight.values())
        missing = [t for t in terms if not holders[t]]
        ranked = [r for r in self._rows(" OR ".join(f'"{t}"' for t in terms)) if in_scope(r[0])][:CANDIDATES]
        need = min(min_terms, len(terms))
        cands = []
        for rowid, score in ranked:
            matched = [t for t in terms if rowid in holders[t]]
            if len(matched) >= need:
                cov = sum(weight[t] * (header_weight if rowid in in_header[t] else 1.0) for t in matched) / total
                cands.append((cov, score, rowid, matched))
        best = max((c[0] for c in cands), default=0.0)
        if best < min_coverage:
            return Answer(question, terms, [], missing, best)
        cands.sort(key=lambda c: (-round(c[0], 9), c[1]))  # coverage first, then BM25
        hits = []
        for cov, score, rowid, matched in cands[:k]:
            p = self.passages[rowid]
            hits.append(Hit(len(hits) + 1, self.sources[p.source_id], p, self.text(p), score, cov, matched,
                            [t for t in matched if rowid in in_header[t]]))
        return Answer(question, terms, hits, missing, best)


def named_companies(question: str) -> tuple[list[str], str]:
    """Tickers of the companies a question names, and the question without the names."""
    found, text = [], question.lower()
    for ticker, names in COMPANY_NAMES.items():
        for name in names:  # longest first, so "ford motor" goes before "ford"
            pattern = re.compile(rf"\b{re.escape(name)}(?:'s|s')?\b")
            if pattern.search(text):
                if ticker not in found:
                    found.append(ticker)
                text = pattern.sub(" ", text)
    return found, text


def query_terms(question: str) -> list[str]:
    """Distinct non-stopword terms of a question, in order."""
    out = []
    for w in _WORD.findall(question.lower()):
        if w not in STOPWORDS and (len(w) > 1 or w.isdigit()) and w not in out:
            out.append(w)
    return out


# ---------------------------------------------------------------- output

def render(answer: Answer, width: int = 100) -> str:
    lines = [f"Question: {answer.question}"]
    if answer.refused:
        lines.append("No passage in the corpus answers this. The corpus is the 16 Federal Register documents "
                     "behind the event table and the latest 10-K of 15 companies.")
        if answer.best_coverage > 0:
            lines.append(f"  best passage covered {answer.best_coverage:.1%} of the question's weighted terms "
                         f"(needs {MIN_COVERAGE:.1%})")
        elif answer.terms:
            lines.append(f"  no passage contains {min(MIN_TERMS, len(answer.terms))} of the question's terms")
        if answer.missing_terms:
            lines.append("  in no passage: " + ", ".join(answer.missing_terms))
        return "\n".join(lines)
    for h in answer.hits:
        lines.append("")
        lines.append(f"[{h.rank}] {h.source.kind}: {h.source.citation}")
        lines.append(f"    {h.source.title}")
        lines.append(f"    {h.source.url}")
        lines.append(f"    characters {h.passage.start}-{h.passage.end} of the cached text; "
                     f"terms {', '.join(h.terms_matched)}; coverage {h.coverage:.0%}")
        if h.header_terms:
            lines.append(f"    (from the document's title and date, not the passage: {', '.join(h.header_terms)})")
        lines.extend(textwrap.wrap(f'"{h.text}"', width, initial_indent="    ", subsequent_indent="     "))
    return "\n".join(lines)


def as_dict(answer: Answer) -> dict:
    """The answer as plain data: `tariffstudy ask --json` and the web assistant's /api/ask."""
    return {
        "question": answer.question, "terms": answer.terms, "refused": answer.refused,
        "best_coverage": round(answer.best_coverage, 4), "missing_terms": answer.missing_terms,
        "passages": [{"rank": h.rank, "source_id": h.source.source_id, "citation": h.source.citation,
                      "title": h.source.title, "url": h.source.url, "start": h.passage.start,
                      "end": h.passage.end, "coverage": round(h.coverage, 4), "bm25": round(h.bm25, 4),
                      "terms": h.terms_matched, "header_terms": h.header_terms, "text": h.text}
                     for h in answer.hits],
    }


def summary_prompt(answer: Answer) -> str:
    numbered = "\n\n".join(f"[{h.rank}] ({h.source.citation})\n{h.text}" for h in answer.hits)
    return ("Answer the question in at most three sentences using only the numbered passages below. "
            "Cite every claim with its passage number in square brackets, for example [2]. If the passages "
            "do not answer the question, say that they do not.\n\n"
            f"Question: {answer.question}\n\nPassages:\n{numbered}\n\nAnswer:")


def summarize(answer: Answer, model: str = OLLAMA_MODEL, url: str = OLLAMA_URL,
              opener=urllib.request.urlopen, timeout: int = 120) -> str:
    """Ask a local Ollama model for a cited summary of the returned passages."""
    if answer.refused:
        raise ValueError("nothing to summarize: the assistant refused")
    body = json.dumps({"model": model, "prompt": summary_prompt(answer), "stream": False,
                       "options": {"temperature": 0}}).encode()
    req = urllib.request.Request(url.rstrip("/") + "/api/generate", data=body,
                                 headers={"Content-Type": "application/json"})
    with opener(req, timeout=timeout) as resp:
        return json.loads(resp.read())["response"].strip()


# ---------------------------------------------------------------- evaluation

def load_questions(path=QUESTIONS) -> pd.DataFrame:
    q = pd.read_csv(path, comment="#", dtype=str, keep_default_na=False)
    bad = q[(q.expect != "refuse") & (q.answer_contains == "")]
    if len(bad):
        raise ValueError(f"answerable questions need answer_contains: {list(bad.qid)}")
    return q


def is_hit(answer: Answer, expect: str, phrase: str) -> bool:
    """A returned passage is from an expected source and contains the expected phrase."""
    wanted = {s.strip() for s in expect.split(";")}
    return any(h.source.source_id in wanted and phrase.lower() in h.text.lower() for h in answer.hits)


def _graded(index: Index, questions: pd.DataFrame, header_weight: float) -> list[tuple]:
    """Each question asked once with no threshold: the threshold only decides whether hits are shown."""
    return [(q, index.ask(q.question, min_coverage=0.0, header_weight=header_weight))
            for q in questions.itertuples()]


def _results(graded: list[tuple], min_coverage: float) -> pd.DataFrame:
    rows = []
    for q, a in graded:
        refused = a.refused or a.best_coverage < min_coverage
        answerable = q.expect != "refuse"
        rows.append({"qid": q.qid, "split": q.split, "answerable": answerable, "refused": refused,
                     "hit_at_5": (not refused and is_hit(a, q.expect, q.answer_contains)) if answerable else None,
                     "correct_decision": refused != answerable,
                     "best_coverage": round(a.best_coverage, 3),
                     "top_source": a.hits[0].source.source_id if a.hits and not refused else ""})
    return pd.DataFrame(rows)


def evaluate(index: Index, questions: pd.DataFrame, min_coverage: float = MIN_COVERAGE,
             header_weight: float = HEADER_WEIGHT) -> pd.DataFrame:
    return _results(_graded(index, questions, header_weight), min_coverage)


def scores(results: pd.DataFrame) -> dict:
    ans = results[results.answerable]
    ref = results[~results.answerable]
    return {
        "questions": int(len(results)),
        "answerable": int(len(ans)),
        "unanswerable": int(len(ref)),
        "hit_rate_at_5": round(float(ans.hit_at_5.astype(bool).mean()), 3) if len(ans) else None,
        "refusal_accuracy": round(float(results.correct_decision.mean()), 3),
        "false_refusals": int(ans.refused.sum()),
        "false_answers": int((~ref.refused).sum()),
        "correct_refusals": int(ref.refused.sum()),
    }


THRESHOLDS = [round(0.40 + 0.01 * i, 2) for i in range(41)]
HEADER_WEIGHTS = [0.0, 0.25, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0]


def _choose(graded: list[tuple], grid) -> tuple[float, list[dict]]:
    rows = []
    for th in grid:
        sc = scores(_results(graded, th))
        rows.append({"min_coverage": th, "hit_rate_at_5": sc["hit_rate_at_5"],
                     "refusal_accuracy": sc["refusal_accuracy"]})
    top = max(r["hit_rate_at_5"] + r["refusal_accuracy"] for r in rows)
    best = [r["min_coverage"] for r in rows if r["hit_rate_at_5"] + r["refusal_accuracy"] == top]
    return round((min(best) + max(best)) / 2, 4), rows


def choose_min_coverage(index: Index, questions: pd.DataFrame, grid=None,
                        header_weight: float = HEADER_WEIGHT) -> tuple[float, list[dict]]:
    """Middle of the thresholds with the best hit rate plus refusal accuracy on the tuning questions."""
    return _choose(_graded(index, questions, header_weight), THRESHOLDS if grid is None else grid)


def tuning_grid(index: Index, questions: pd.DataFrame, weights=None) -> list[dict]:
    """For each header weight: the best thresholds on the tuning questions, their middle and its scores."""
    out = []
    for w in HEADER_WEIGHTS if weights is None else weights:
        graded = _graded(index, questions, w)
        chosen, rows = _choose(graded, THRESHOLDS)
        top = max(r["hit_rate_at_5"] + r["refusal_accuracy"] for r in rows)
        best = [r["min_coverage"] for r in rows if r["hit_rate_at_5"] + r["refusal_accuracy"] == top]
        sc = scores(_results(graded, chosen))
        out.append({"header_weight": w, "best_from": min(best), "best_to": max(best), "min_coverage": chosen,
                    "hit_rate_at_5": sc["hit_rate_at_5"], "refusal_accuracy": sc["refusal_accuracy"]})
    return out


def compare_on(index: Index, questions: pd.DataFrame) -> dict:
    """Version 1.0.0 and the current settings on one question set, each asked once."""
    out = {}
    for name, hw, th in (("v1.0.0", V1["header_weight"], V1["min_coverage"]),
                         ("current", HEADER_WEIGHT, MIN_COVERAGE)):
        res = evaluate(index, questions, th, hw)
        out[name] = {"header_weight": hw, "min_coverage": th, "scores": scores(res), "results": res}
    return out
