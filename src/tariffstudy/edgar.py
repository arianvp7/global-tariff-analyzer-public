"""SEC EDGAR: company SIC codes, the latest 10-K and its plain text, and tariff sentences.

SEC fair access rules ask every automated client to declare who it is in the
User-Agent header ("Sample Company Name AdminContact@<sample company
domain>.com") and to stay under 10 requests a second. The User-Agent is read
from the environment variable SEC_USER_AGENT and never hard-coded, so each
person running the fetch declares their own contact; a value without a name
and an e-mail address is refused before any request is made. Requests are
spaced at least PAUSE_SECONDS apart.

What is fetched for each company in COMPANIES:

* the submissions JSON (data.sec.gov/submissions/CIK##########.json): name,
  SIC code, fiscal year end and the list of recent filings;
* the latest form 10-K filed on or before CUTOFF (amendments, 10-K/A, are not
  used), its primary document only (exhibits are not read).

The primary document (inline XBRL HTML) is kept in data/raw/sec (git-ignored)
and converted to plain text, one paragraph or table row per line. The text is
committed gzipped under data/extract/sec_10k_text/ (SEC filings are public),
so quotes can be checked against it offline.

Tariff sentences: the text is split into sentences and every sentence that
contains the word stem "tariff" is kept. A profile quotes the first few of
them from Item 1A (Risk Factors), and separately the sentences that put a
dollar or percent figure next to tariffs, which is where a company states a
measured cost rather than a possible risk. Quotes are verbatim substrings of
the cached text, which the tests check.
"""

from __future__ import annotations

import datetime as dt
import gzip
import json
import os
import re
import time
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import pandas as pd

from . import fetch, paths

ENV_USER_AGENT = "SEC_USER_AGENT"
SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"
LICENCE = "SEC EDGAR filings; public US government records, used under the SEC fair access rules."
PAUSE_SECONDS = 0.2
# The latest 10-K on or before this date. 2026-10-31 is the end of the newest
# monthly Financial Statement and Notes data set published on 2026-12-04, so the
# geographic revenue of every chosen 10-K can be looked up.
CUTOFF = "2026-10-31"

RAW_DIR = paths.RAW / "sec"
TEXT_DIR = "sec_10k_text"
FILINGS_FILE = "sec_companies.csv"


@dataclass(frozen=True)
class Company:
    ticker: str
    cik: int
    why: str


# Fixed list, chosen before reading any filing: companies named in the tariff
# actions of the event table or selling goods the actions covered, spread over
# several Fama-French industries so each profile links to a measured industry.
COMPANIES = [
    Company("AAPL", 320193, "consumer electronics assembled largely in China"),
    Company("BBY", 764478, "retailer of imported consumer electronics"),
    Company("NKE", 320187, "footwear and apparel sourced from Asia"),
    Company("HAS", 46080, "toys, a category in the 2019 List 4 action"),
    Company("MAT", 63276, "toys, a category in the 2019 List 4 action"),
    Company("WHR", 106640, "washing machines (2018 safeguard) and steel inputs"),
    Company("NUE", 73309, "steel producer, protected by the Section 232 duties"),
    Company("AA", 1675149, "aluminium producer, Section 232 and Canadian supply"),
    Company("F", 37996, "cars, Section 232 on steel and the 2025 auto tariffs"),
    Company("GM", 1467858, "cars, Section 232 on steel and the 2025 auto tariffs"),
    Company("HOG", 793952, "motorcycles, hit by EU and Chinese retaliation in 2018"),
    Company("CAT", 18230, "machinery, steel inputs and exports to China"),
    Company("DE", 315189, "farm machinery, steel inputs and farm-export retaliation"),
    Company("BA", 12927, "aircraft exports, a target of Chinese retaliation threats"),
    Company("TSN", 100493, "meat and poultry exports facing retaliation"),
]

FILING_COLUMNS = ["ticker", "cik", "name", "sic", "sic_description", "fiscal_year_end", "form",
                  "accession", "filing_date", "report_date", "primary_document", "url", "text_file"]


class EdgarError(RuntimeError):
    pass


# ---------------------------------------------------------------- requests

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")


def user_agent(env: dict | None = None) -> str:
    """The SEC User-Agent from SEC_USER_AGENT: a name and a contact e-mail address."""
    value = (os.environ if env is None else env).get(ENV_USER_AGENT, "").strip()
    m = _EMAIL.search(value)
    if not value or m is None or not value.replace(m.group(0), "").strip():
        raise EdgarError(
            f"set {ENV_USER_AGENT} to your name or organisation and a contact e-mail, for example "
            f'{ENV_USER_AGENT}="Jane Doe jane.doe@example.com" (SEC fair access rules); '
            "the cached extract is used without it")
    return value


class SecClient:
    """GET with the declared User-Agent, at most one request per PAUSE_SECONDS."""

    def __init__(self, agent: str, pause: float = PAUSE_SECONDS, opener=urllib.request.urlopen,
                 clock=time.monotonic, sleep=time.sleep):
        self.agent, self.pause, self.opener, self.clock, self.sleep = agent, pause, opener, clock, sleep
        self._last: float | None = None

    def headers(self) -> dict[str, str]:
        return {"User-Agent": self.agent, "Accept-Encoding": "gzip, deflate"}

    def get(self, url: str, retries: int = 3, timeout: int = 120) -> bytes:
        last: Exception | None = None
        for attempt in range(retries):
            if self._last is not None:
                wait = self.pause - (self.clock() - self._last)
                if wait > 0:
                    self.sleep(wait)
            self._last = self.clock()
            try:
                req = urllib.request.Request(url, headers=self.headers())
                with self.opener(req, timeout=timeout) as resp:
                    body = resp.read()
                    if resp.headers.get("Content-Encoding") == "gzip":
                        body = gzip.decompress(body)
                    return body
            except Exception as exc:  # retried with backoff, then re-raised
                last = exc
                self.sleep(2 ** attempt)
        raise EdgarError(f"failed to fetch {url}: {last}")


# ---------------------------------------------------------------- submissions

def latest_10k(sub: dict, cutoff: str = CUTOFF) -> dict:
    """The newest original 10-K filed on or before `cutoff` in a submissions JSON."""
    r = sub["filings"]["recent"]
    rows = [
        {"form": r["form"][i], "accession": r["accessionNumber"][i], "filing_date": r["filingDate"][i],
         "report_date": r["reportDate"][i], "primary_document": r["primaryDocument"][i]}
        for i in range(len(r["form"]))
        if r["form"][i] == "10-K" and r["filingDate"][i] <= cutoff
    ]
    if not rows:
        raise EdgarError(f"no 10-K on or before {cutoff} for CIK {sub.get('cik')}")
    return max(rows, key=lambda x: (x["filing_date"], x["accession"]))


def filing_url(cik: int, accession: str, document: str) -> str:
    return ARCHIVE.format(cik=int(cik), acc=accession.replace("-", ""), doc=document)


def filing_row(company: Company, sub: dict, cutoff: str = CUTOFF) -> dict:
    k = latest_10k(sub, cutoff)
    return {
        "ticker": company.ticker, "cik": company.cik, "name": sub["name"], "sic": int(sub["sic"]),
        "sic_description": " ".join(sub["sicDescription"].split()),
        "fiscal_year_end": sub["fiscalYearEnd"], **k,
        "url": filing_url(company.cik, k["accession"], k["primary_document"]),
        "text_file": f"{company.ticker}_{k['accession']}.txt.gz",
    }


# ---------------------------------------------------------------- HTML to text

BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table", "section",
         "title", "ul", "ol", "center", "blockquote", "pre"}
CELL = {"td", "th"}
SKIP = {"script", "style", "head", "ix:header"}
VOID = {"br", "hr", "img", "meta", "link", "input", "col", "area", "base", "wbr"}
_HIDDEN = re.compile(r"display\s*:\s*none", re.I)


class _TextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.lines: list[str] = []
        self.buf: list[str] = []
        self.stack: list[bool] = []  # True where the element (or a parent) is hidden

    @property
    def hidden(self) -> bool:
        return bool(self.stack) and self.stack[-1]

    def _flush(self):
        line = " ".join("".join(self.buf).split())
        if line:
            self.lines.append(line)
        self.buf = []

    def handle_starttag(self, tag, attrs):
        hide = self.hidden or tag in SKIP or bool(_HIDDEN.search(dict(attrs).get("style") or ""))
        if tag in BLOCK and not self.hidden:
            self._flush()
        if tag in CELL and not self.hidden:
            self.buf.append(" ")
        if tag not in VOID:
            self.stack.append(hide)

    def handle_startendtag(self, tag, attrs):
        if tag in BLOCK and not self.hidden:
            self._flush()

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if self.stack:
            self.stack.pop()
        if tag in BLOCK and not self.hidden:
            self._flush()

    def handle_data(self, data):
        if not self.hidden:
            self.buf.append(data)


def html_to_text(markup: str) -> str:
    """Visible text of an HTML filing, one paragraph or table row per line.

    Hidden content (the inline XBRL header, display:none blocks, scripts and
    styles) is dropped; non-breaking spaces and runs of whitespace become one
    space.
    """
    p = _TextParser()
    p.feed(markup.replace("\xa0", " "))
    p.close()
    p._flush()
    return "\n".join(p.lines) + "\n"


def save_text(text: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 so the same text always gives the same bytes
    with open(path, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as gz:
        gz.write(text.encode("utf-8"))
    return path


def load_text(path: Path) -> str:
    return gzip.decompress(Path(path).read_bytes()).decode("utf-8")


# ---------------------------------------------------------------- sentences

# Abbreviations that end with a full stop but do not end a sentence.
ABBREV = {"u.s", "inc", "co", "corp", "ltd", "no", "nos", "e.g", "i.e", "etc", "vs", "mr", "ms", "dr",
          "st", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
          "approx", "u.k", "e.u", "p.r.c", "s.a", "n.a", "l.p", "llc", "plc", "fig", "sec", "ref", "u.s.a"}
_BOUNDARY = re.compile(r"[.!?][\"”’)]*\s+(?=[\"“(]?[A-Z0-9])")
TARIFF = re.compile(r"\btariff", re.I)
QUANTIFIED = re.compile(r"\$\s?\d|\d\s?(%|percent\b|per cent\b)", re.I)


def sentences(line: str) -> list[str]:
    """Split one paragraph into sentences without breaking after U.S., Inc. and the like."""
    out, start = [], 0
    for m in _BOUNDARY.finditer(line):
        before = line[start:m.start() + 1].rstrip(".!?\"”’)")
        word = re.sub(r"^\W+", "", before.split()[-1].lower()) if before.split() else ""
        if line[m.start()] == "." and (word in ABBREV or re.fullmatch(r"[a-z]", word)):
            continue
        out.append(line[start:m.end()].strip())
        start = m.end()
    tail = line[start:].strip()
    if tail:
        out.append(tail)
    return out


_ITEM_1A = re.compile(r"^item\s*1a\b\.?\s*:?\s*(risk\s+factors.*)?$", re.I)
_ITEM_NEXT = re.compile(r"^item\s*(1b|1c|2)\b", re.I)


def risk_factor_span(lines: list[str]) -> tuple[int, int] | None:
    """Line range of Item 1A, Risk Factors.

    The heading also appears in the table of contents, and some filings put
    "Item 1A." and "Risk Factors" on separate lines, so every line that is an
    Item 1A heading is tried with the next Item 1B, 1C or 2 heading after it as
    the end, and the longest span wins.
    """
    starts = [i for i, s in enumerate(lines) if _ITEM_1A.match(s)]
    ends = [i for i, s in enumerate(lines) if _ITEM_NEXT.match(s)]
    best = None
    for a in starts:
        b = next((e for e in ends if e > a), len(lines))
        if best is None or b - a > best[1] - best[0]:
            best = (a, b)
    return best


@dataclass
class TariffText:
    words: int                  # words in the whole primary document
    sentences: int              # sentences containing "tariff"
    risk_sentences: int         # of which inside Item 1A
    risk_found: bool            # Item 1A was located
    risk_quotes: list[str]      # first sentences in Item 1A that mention tariffs
    quantified_quotes: list[str]  # sentences with a tariff and a $ or % figure


def tariff_text(text: str, n_risk: int = 3, n_quantified: int = 2, max_chars: int = 700) -> TariffText:
    lines = text.splitlines()
    span = risk_factor_span(lines)
    hits: list[tuple[int, str]] = []
    for i, line in enumerate(lines):
        if TARIFF.search(line):
            hits.extend((i, s) for s in sentences(line) if TARIFF.search(s))
    in_risk = [s for i, s in hits if span and span[0] <= i < span[1]]
    quotable = [s for s in in_risk if len(s) <= max_chars]
    seen, risk = set(), []
    for s in quotable:
        if s not in seen:
            seen.add(s)
            risk.append(s)
    quantified = []
    for _, s in hits:
        if QUANTIFIED.search(s) and len(s) <= max_chars and s not in seen:
            seen.add(s)
            quantified.append(s)
    return TariffText(len(text.split()), len(hits), len(in_risk), span is not None,
                      risk[:n_risk], quantified[:n_quantified])


# ---------------------------------------------------------------- fetch and cache

def fetch_filings(client: SecClient | None = None, companies: list[Company] = COMPANIES,
                  extract_dir: Path = paths.EXTRACT, raw_dir: Path = RAW_DIR,
                  manifest: Path = paths.MANIFEST, cutoff: str = CUTOFF) -> pd.DataFrame:
    """Download submissions and 10-K primary documents, write the text cache and the filings table."""
    client = client or SecClient(user_agent())
    raw_dir.mkdir(parents=True, exist_ok=True)
    entries = fetch.load_manifest(manifest)
    rows = []
    for c in companies:
        sub_path = raw_dir / f"submissions_CIK{c.cik:010d}.json"
        sub_path.write_bytes(client.get(SUBMISSIONS.format(cik=c.cik)))
        row = filing_row(c, json.loads(sub_path.read_text()), cutoff)
        doc_path = raw_dir / f"{c.ticker}_{row['accession']}_{row['primary_document']}"
        if not doc_path.exists():
            doc_path.write_bytes(client.get(row["url"]))
        text_path = save_text(html_to_text(doc_path.read_bytes().decode("utf-8", errors="replace")),
                              extract_dir / TEXT_DIR / row["text_file"])
        fetch.record(entries, f"sec_10k_{c.ticker}", row["url"], doc_path, LICENCE)
        entries[f"sec_10k_{c.ticker}"]["text_file"] = f"{TEXT_DIR}/{text_path.name}"
        entries[f"sec_10k_{c.ticker}"]["text_sha256"] = fetch.sha256(text_path)
        rows.append(row)
    table = pd.DataFrame(rows, columns=FILING_COLUMNS)
    path = extract_dir / FILINGS_FILE
    keep = {f"sec_10k_{c.ticker}" for c in companies}
    for old in (extract_dir / TEXT_DIR).glob("*.txt.gz"):  # texts of 10-Ks no longer chosen
        if old.name not in set(table.text_file):
            old.unlink()
    with open(path, "w", newline="") as f:
        f.write(f"# SEC EDGAR submissions, latest 10-K filed on or before {cutoff}; "
                f"retrieved {dt.date.today().isoformat()}\n")
        table.to_csv(f, index=False)
    fetch.record(entries, "sec_companies", "https://data.sec.gov/submissions/CIK{cik}.json", path, LICENCE)
    fetch.save_manifest({k: v for k, v in entries.items() if not k.startswith("sec_10k_") or k in keep},
                        manifest)
    return table


def load_filings(extract_dir: Path = paths.EXTRACT) -> pd.DataFrame:
    return pd.read_csv(extract_dir / FILINGS_FILE, comment="#", dtype={"fiscal_year_end": str})


def load_or_fetch(extract_dir: Path = paths.EXTRACT, force: bool = False, client: SecClient | None = None,
                  manifest: Path = paths.MANIFEST) -> pd.DataFrame:
    if not force and (extract_dir / FILINGS_FILE).exists():
        return load_filings(extract_dir)
    return fetch_filings(client, extract_dir=extract_dir, manifest=manifest)


def text_for(row, extract_dir: Path = paths.EXTRACT) -> str:
    return load_text(extract_dir / TEXT_DIR / row.text_file)
