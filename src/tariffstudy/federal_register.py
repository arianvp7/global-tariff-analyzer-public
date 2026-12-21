"""Federal Register API client for the official documents behind each event.

Two things are stored, both US government works in the public domain:

* document metadata (title, type, dates, citation, links, abstract) in
  federal_register_documents.json;
* the full text of each document, from the GPO plain-text page named in
  raw_text_url, in federal_register_text/<document number>.txt.gz.

The GPO page is fixed-width text inside <pre>, hard-wrapped at about 70
characters. plain_text() turns it into one paragraph per line: page markers
([[Page 11625]]) and rule lines are dropped, the lines of a paragraph are
joined with single spaces (also across a page break), and a paragraph ends
at a blank line, at an annex row with a dot leader, or where a line is
indented further than the line before it (notices indent the first
line of a paragraph by four spaces, so two such lines in a row are two
paragraphs; presidential documents indent every line by 16). Annex tables of HTS subheadings come
out as one row fragment per line; the research assistant skips them.
"""

from __future__ import annotations

import gzip
import html
import json
import re
from pathlib import Path

from . import fetch, paths

API = "https://www.federalregister.gov/api/v1/documents/{number}.json"
FIELDS = [
    "document_number",
    "title",
    "type",
    "publication_date",
    "signing_date",
    "citation",
    "html_url",
    "raw_text_url",
    "abstract",
    "agencies",
]
LICENCE = "Federal Register API; US government work, public domain."
CACHE = paths.EXTRACT / "federal_register_documents.json"
TEXT_DIR = paths.EXTRACT / "federal_register_text"


def document_url(number: str) -> str:
    query = "&".join(f"fields[]={f}" for f in FIELDS)
    return API.format(number=number) + "?" + query


def _tidy(doc: dict) -> dict:
    agencies = [a.get("name") or a.get("raw_name") for a in doc.get("agencies") or []]
    return {
        "document_number": doc["document_number"],
        "title": doc["title"],
        "type": doc["type"],
        "publication_date": doc["publication_date"],
        "signing_date": doc.get("signing_date"),
        "citation": doc.get("citation"),
        "html_url": doc.get("html_url"),
        "raw_text_url": doc.get("raw_text_url"),
        "abstract": doc.get("abstract"),
        "agencies": agencies,
    }


def fetch_documents(numbers: list[str], getter=fetch.http_get) -> dict[str, dict]:
    out = {}
    for n in sorted(set(numbers)):
        out[n] = _tidy(json.loads(getter(document_url(n))))
    return out


def save(docs: dict[str, dict], path: Path = CACHE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(docs, indent=2, sort_keys=True) + "\n")


def load(path: Path = CACHE) -> dict[str, dict]:
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------- full text

_PRE = re.compile(r"<pre>(.*?)</pre>", re.S | re.I)
_TAG = re.compile(r"<[^>]+>")
_PAGE = re.compile(r"^\s*\[\[Page \d+\]\]\s*$")
# A page marker sits between two blank lines even in mid-paragraph; drop all three.
_PAGE_BREAK = re.compile(r"\n[ \t]*\n[ \t]*\[\[Page \d+\]\][ \t]*\n[ \t]*(?=\n)")
_LEADER = re.compile(r"\.{5,}")  # dot leader of an annex table row
_RULE = re.compile(r"^\s*[=\-]{5,}\s*$")


def plain_text(page: str) -> str:
    """One paragraph per line from a GPO full-text page (see the module docstring)."""
    m = _PRE.search(page)
    body = html.unescape(_TAG.sub("", m.group(1) if m else page))
    body = _PAGE_BREAK.sub("", body.replace("\r\n", "\n").replace("\x00", ""))  # GPO pads some lines with NUL
    paras: list[str] = []
    cur: list[str] = []
    prev_indent = None

    def flush():
        line = " ".join(" ".join(cur).split())
        if line:
            paras.append(line)
        cur.clear()

    for raw in body.splitlines():
        if _PAGE.match(raw):
            continue  # page markers can fall inside a paragraph
        if not raw.strip() or _RULE.match(raw):
            flush()
            prev_indent = None
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if cur and prev_indent is not None and (indent > prev_indent or 0 < indent == prev_indent <= 4
                                                or _LEADER.search(raw)):
            flush()
        cur.append(raw.strip())
        prev_indent = indent
    flush()
    return "\n".join(paras) + "\n"


def text_path(number: str, text_dir: Path = TEXT_DIR) -> Path:
    return Path(text_dir) / f"{number}.txt.gz"


def save_text(text: str, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", mtime=0, filename="") as gz:
        gz.write(text.encode("utf-8"))  # mtime=0: the same text always gives the same bytes
    return path


def load_text(number: str, text_dir: Path = TEXT_DIR) -> str:
    return gzip.decompress(text_path(number, text_dir).read_bytes()).decode("utf-8")


def fetch_texts(docs: dict[str, dict], getter=fetch.http_get, text_dir: Path = TEXT_DIR,
                manifest: Path = paths.MANIFEST, force: bool = False) -> dict[str, Path]:
    """Download the full text of every document (unless cached) and record it in the manifest."""
    entries = fetch.load_manifest(manifest)
    out = {}
    for number, doc in sorted(docs.items()):
        path = text_path(number, text_dir)
        if force or not path.exists():
            save_text(plain_text(getter(doc["raw_text_url"]).decode("utf-8", errors="replace")), path)
            fetch.record(entries, f"federal_register_text_{number}", doc["raw_text_url"], path, LICENCE)
        out[number] = path
    fetch.save_manifest(entries, manifest)
    return out
