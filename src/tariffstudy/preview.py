"""Local preview of the Quarto website: `tariffstudy preview`.

The command builds the report from the committed extract and the UN Comtrade download in data/raw/comtrade,
which is never committed (`tariffstudy build --extract-only`), renders the
Quarto site (`tariffstudy site`) and serves `site_quarto/_site` over HTTP on 127.0.0.1 only, so the site
can be read in a browser on this machine and nowhere else. Nothing is uploaded or deployed.

`--check` starts the same server, requests every HTML page and every local file those pages link to
(stylesheets, scripts, Plotly, CSVs, other pages), prints what it found and exits: 0 if every request
answered 200, 1 otherwise. CI runs it after the site build, and `scripts/capture_docs.py` takes the README
screenshots from this server rather than from file:// URLs.
"""

from __future__ import annotations

import functools
import threading
import urllib.error
import urllib.request
from dataclasses import dataclass
from html.parser import HTMLParser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlsplit

from . import quarto_site

HOST = "127.0.0.1"   # loopback only: the preview is not reachable from other machines
PORT = 8000
SITE = quarto_site.PROJECT / "_site"


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002 - signature from BaseHTTPRequestHandler
        pass


class _Logged(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        print(f"  {self.address_string()} {format % args}", flush=True)


def serve(directory: Path, port: int = PORT, quiet: bool = True) -> ThreadingHTTPServer:
    """An HTTP server for `directory` bound to 127.0.0.1:`port` (0 picks a free port), not yet running.
    Call serve_forever() on it, or use `running()`."""
    if not (directory / "index.html").is_file():
        raise FileNotFoundError(f"no index.html in {directory}; run `python -m tariffstudy site` first")
    handler = functools.partial(_Quiet if quiet else _Logged, directory=str(directory))
    return ThreadingHTTPServer((HOST, port), handler)


def base_url(server: ThreadingHTTPServer) -> str:
    host, port = server.server_address[:2]
    return f"http://{host}:{port}/"


class running:
    """`with running(directory) as url:` serves `directory` on a free loopback port in a background thread."""

    def __init__(self, directory: Path, port: int = 0):
        self.server = serve(directory, port)

    def __enter__(self) -> str:
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return base_url(self.server)

    def __exit__(self, *exc) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


# ---------------------------------------------------------------- check

class _Links(HTMLParser):
    """Collects the href and src values of a page."""

    def __init__(self):
        super().__init__()
        self.found: list[str] = []

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name in ("href", "src") and value:
                self.found.append(value)


def local_links(page_html: str, page_url: str, base: str) -> list[str]:
    """Absolute URLs of the links on a page that point into the site at `base`, without #fragments or
    ?queries, each once, in page order. Links to other hosts, mailto: and javascript: are left out."""
    parser = _Links()
    parser.feed(page_html)
    out: list[str] = []
    for link in parser.found:
        url = urldefrag(urljoin(page_url, link)).url
        parts = urlsplit(url)
        url = parts._replace(query="").geturl()
        if url.startswith(base) and url not in out and url != page_url:
            out.append(url)
    return out


@dataclass(frozen=True)
class Fetched:
    url: str
    status: int      # HTTP status, or 0 if the request failed without one
    size: int        # bytes in the response body


def fetch(url: str) -> tuple[Fetched, bytes]:
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            body = r.read()
            return Fetched(url, r.status, len(body)), body
    except urllib.error.HTTPError as exc:
        return Fetched(url, exc.code, 0), b""
    except urllib.error.URLError:
        return Fetched(url, 0, 0), b""


def check(base: str, directory: Path) -> tuple[list[Fetched], list[Fetched]]:
    """Request every HTML page in `directory` from the server at `base`, then every local file they link
    to. Returns (pages, linked files)."""
    urls = [urljoin(base, p.name) for p in sorted(directory.glob("*.html"))]
    pages, linked, seen = [], [], set(urls)   # a link to a page is checked as that page, not twice
    for url in urls:
        got, body = fetch(url)
        pages.append(got)
        for link in local_links(body.decode("utf-8", "replace"), url, base):
            if link.endswith("/"):
                link += "index.html"
            if link not in seen:
                seen.add(link)
                linked.append(fetch(link)[0])
    return pages, linked


def check_lines(pages: list[Fetched], linked: list[Fetched], base: str) -> tuple[list[str], bool]:
    """The report printed by `tariffstudy preview --check`, and whether every request answered 200."""
    bad = [f for f in pages + linked if f.status != 200]
    lines = [f"{f.url[len(base):]:<20} {f.status} {f.size:>9,} bytes" for f in pages]
    kb = sum(f.size for f in pages) / 1024
    lines.append(f"{len(pages)} HTML pages, {kb:,.0f} KB; {len(linked)} local files they link to, "
                 f"{sum(f.status == 200 for f in linked)} answered 200")
    for f in bad:
        lines.append(f"BROKEN {f.status or 'no response'}: {f.url[len(base):]}")
    return lines, not bad
