"""Full text of the Federal Register documents: GPO page to one paragraph per line, and the cache."""

import json
from pathlib import Path

from tariffstudy import events, federal_register as fr, fetch

FIXTURES = Path(__file__).parent / "fixtures"


def _page(name):
    return (FIXTURES / name).read_text(encoding="utf-8")


def test_notice_paragraphs_join_wrapped_lines_and_split_at_indents():
    lines = fr.plain_text(_page("gpo_2018-15090_excerpt.html")).splitlines()
    assert lines[0].startswith("[Federal Register Volume 83, Number 137 (Tuesday, July 17, 2018)]")
    assert lines[0].endswith("[FR Doc No: 2018-15090]")  # the <a> tag around www.gpo.gov is gone
    assert lines[1] == "C. Proposed Supplemental Action"
    # one paragraph, 24 wrapped lines in the page, joined with single spaces
    assert lines[2].startswith("Section 301(b) of the Trade Act of 1974, as amended (Trade Act) provides that")
    assert ("The Trade Representative proposes an additional 10 percent ad valorem duty on products of China "
            "covered in the attached list of 6,031 tariff subheadings.") in lines[2]
    assert "  " not in lines[2]


def test_page_marker_inside_a_paragraph_does_not_split_it():
    text = fr.plain_text(_page("gpo_2018-15090_excerpt.html"))
    assert "[[Page" not in text
    assert ("please submit a request to appear and a PDF of the summary of proposed testimony by email to "
            "[email protected]. In the subject line of the email") in text


def test_annex_rows_start_new_lines_at_each_dot_leader():
    lines = fr.plain_text(_page("gpo_2018-15090_excerpt.html")).splitlines()
    rows = [s for s in lines if s[:4].isdigit() and "....." in s]
    assert [r[:10] for r in rows] == ["9701.10.00", "9701.90.00", "9702.00.00"]
    assert "entirely by hand, whether or not framed." in lines  # the wrapped half of the first row


def test_presidential_document_blocks_and_nul_padding():
    lines = fr.plain_text(_page("gpo_2018-05478_excerpt.html")).splitlines()
    assert "\x00" not in "".join(lines)
    assert lines[1:7] == [
        "Presidential Documents",
        "Federal Register / Vol. 83 , No. 51 / Thursday, March 15, 2018 / Presidential Documents",
        "Proclamation 9705 of March 8, 2018",
        "Adjusting Imports of Steel Into the United States",
        "By the President of the United States of America",
        "A Proclamation",
    ]
    assert lines[7] == (
        "1. On January 11, 2018, the Secretary of Commerce (Secretary) transmitted to me a report on his "
        "investigation into the effect of imports of steel mill articles (steel articles) on the national "
        "security of the United States under section 232 of the Trade Expansion Act of 1962, as amended "
        "(19 U.S.C. 1862).")


def test_fetch_texts_caches_and_records_without_network(tmp_path):
    docs = {"2018-15090": {"raw_text_url": "https://example.test/2018-15090.txt"}}
    calls = []

    def getter(url):
        calls.append(url)
        return _page("gpo_2018-15090_excerpt.html").encode("utf-8")

    manifest = tmp_path / "manifest.json"
    out = fr.fetch_texts(docs, getter=getter, text_dir=tmp_path / "t", manifest=manifest)
    assert calls == ["https://example.test/2018-15090.txt"]
    assert fr.load_text("2018-15090", tmp_path / "t") == fr.plain_text(_page("gpo_2018-15090_excerpt.html"))
    entry = json.loads(manifest.read_text())["federal_register_text_2018-15090"]
    assert entry["sha256"] == fetch.sha256(out["2018-15090"])
    first = out["2018-15090"].read_bytes()
    fr.fetch_texts(docs, getter=getter, text_dir=tmp_path / "t", manifest=manifest)
    assert len(calls) == 1  # cached
    fr.fetch_texts(docs, getter=getter, text_dir=tmp_path / "t", manifest=manifest, force=True)
    assert out["2018-15090"].read_bytes() == first  # same text, same gzip bytes


def test_committed_text_for_every_event_document_matches_the_manifest():
    numbers = {d for e in events.load() for d in e.fr_documents}
    manifest = fetch.load_manifest()
    meta = fr.load()
    for n in numbers:
        path = fr.text_path(n)
        assert path.exists(), n
        assert manifest[f"federal_register_text_{n}"]["sha256"] == fetch.sha256(path)
        text = fr.load_text(n)
        assert f"[FR Doc No: {n}]" in text.splitlines()[0]
        assert meta[n]["title"].split(":")[0].split()[0] in text
