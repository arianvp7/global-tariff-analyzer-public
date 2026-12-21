"""`tariffstudy preview`: the local HTTP server for the rendered site and its link check.

Each test serves a small hand-written site from a temporary folder, so it needs neither Quarto nor a build.
"""

import urllib.request

import pytest

from tariffstudy import cli
from tariffstudy import preview as P


def small_site(root, extra_link=None):
    (root / "css").mkdir()
    (root / "css" / "site.css").write_text("body{}")
    (root / "data.csv").write_text("a,b\n1,2\n")
    links = ['<link rel="stylesheet" href="css/site.css">', '<a href="other.html#top">other</a>',
             '<a href="data.csv?v=1">csv</a>', '<a href="https://example.org/x">outside</a>',
             '<a href="#here">anchor</a>', '<a href="mailto:a@b.c">mail</a>']
    if extra_link:
        links.append(f'<a href="{extra_link}">x</a>')
    (root / "index.html").write_text("<html><body>" + "".join(links) + "</body></html>")
    (root / "other.html").write_text('<html><body><a href="./">home</a><a href="index.html">home</a></body></html>')
    return root


def test_server_listens_on_loopback_only(tmp_path):
    server = P.serve(small_site(tmp_path), port=0)
    try:
        host, port = server.server_address[:2]
        assert host == "127.0.0.1" and port > 0       # port 0 asks the system for a free port
        assert P.base_url(server) == f"http://127.0.0.1:{port}/"
    finally:
        server.server_close()


def test_server_refuses_a_folder_without_index_html(tmp_path):
    with pytest.raises(FileNotFoundError, match="tariffstudy site"):
        P.serve(tmp_path, port=0)


def test_running_server_returns_the_files_byte_for_byte(tmp_path):
    small_site(tmp_path)
    with P.running(tmp_path) as url:
        with urllib.request.urlopen(url + "data.csv") as r:
            assert r.status == 200 and r.read() == b"a,b\n1,2\n"
        with urllib.request.urlopen(url) as r:            # / serves index.html
            assert r.read() == (tmp_path / "index.html").read_bytes()


def test_local_links_keep_site_files_and_drop_the_rest():
    base = "http://127.0.0.1:9/"
    page = ('<link href="css/a.css"><script src="lib/p.js"></script><a href="E01.html#x">e</a>'
            '<a href="E01.html">again</a><a href="b.csv?v=2">b</a><a href="https://example.org/">ext</a>'
            '<a href="#top">top</a><a href="mailto:a@b.c">m</a><a href="index.html">self</a>')
    assert P.local_links(page, base + "index.html", base) == [
        base + "css/a.css", base + "lib/p.js", base + "E01.html", base + "b.csv"]


def test_check_requests_every_page_and_each_linked_file_once(tmp_path):
    small_site(tmp_path)
    with P.running(tmp_path) as url:
        pages, linked = P.check(url, tmp_path)
    assert [(f.url[len(url):], f.status) for f in pages] == [("index.html", 200), ("other.html", 200)]
    assert pages[0].size == len((tmp_path / "index.html").read_bytes())
    # other.html is a page already requested, so it is not fetched again as a link
    assert [(f.url[len(url):], f.status) for f in linked] == [("css/site.css", 200), ("data.csv", 200)]
    lines, ok = P.check_lines(pages, linked, url)
    assert ok
    assert lines[-1] == "2 HTML pages, 0 KB; 2 local files they link to, 2 answered 200"


def test_check_reports_a_broken_link(tmp_path):
    small_site(tmp_path, extra_link="../results.md")       # above the site root: the server answers 404
    with P.running(tmp_path) as url:
        pages, linked = P.check(url, tmp_path)
    lines, ok = P.check_lines(pages, linked, url)
    assert not ok
    assert lines[-1] == "BROKEN 404: results.md"
    assert lines[-2].endswith("3 local files they link to, 2 answered 200")


def test_cli_check_exit_code_follows_the_links(tmp_path, capsys):
    good, bad = tmp_path / "good", tmp_path / "bad"
    good.mkdir(), bad.mkdir()
    small_site(good)
    small_site(bad, extra_link="missing.html")
    assert cli.main(["preview", "--no-build", "--check", "--dir", str(good)]) == 0
    out = capsys.readouterr().out
    assert "  index.html" in out and "BROKEN" not in out
    assert cli.main(["preview", "--no-build", "--check", "--dir", str(bad)]) == 1
    assert "BROKEN 404: missing.html" in capsys.readouterr().out
    assert cli.main(["preview", "--no-build", "--check", "--dir", str(tmp_path / "none")]) == 2
