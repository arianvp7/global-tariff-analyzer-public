"""data/licences.csv accounts for every committed data file, and scripts/licence_check.py
catches a file that may not be redistributed (issue #50)."""

import importlib.util
import subprocess
import sys

import pytest

from tariffstudy import comtrade, fetch, paths, stocks

SPEC = importlib.util.spec_from_file_location("licence_check", paths.ROOT / "scripts" / "licence_check.py")
LC = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = LC  # dataclasses look the module up by name
SPEC.loader.exec_module(LC)

# The data files git tracked before issue #50, at be69b5c, that the register now rules out.
REMOVED = ["data/extract/company_daily_returns.csv", "data/extract/comtrade_hs_chapters.csv",
           "data/extract/comtrade_us_hs2_by_partner.csv", "data/extract/comtrade_us_totals_by_partner.csv",
           "tests/fixtures/comtrade_preview_us_imports_china_2017.json"]


@pytest.fixture(scope="module")
def sources():
    return LC.load()


@pytest.fixture(scope="module")
def files():
    try:
        return LC.tracked()
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git not available")


def test_verdicts_as_read_from_the_terms_on_2026_12_05(sources):
    v = {s.source_id: s.redistribute for s in sources}
    # re-read 2026-12-21: the French library page forbids redistribution "in any form"; FRED's terms bar storing its
    # content in a database given to others. The Board's own site (fed_h10) and WDI (CC BY 4.0) replace them publicly.
    assert v == {"french": "no", "federal_register": "yes", "ustr_dates": "yes", "comtrade": "no",
                 "wits_trains": "unclear", "fred": "no", "naturalearth": "yes", "sec_edgar": "yes",
                 "sec_fsn": "yes", "yahoo": "no", "project": "yes", "fed_h10": "yes", "wdi": "yes", "bls": "yes"}
    by = {s.source_id: s for s in sources}
    assert by["yahoo"].terms_url == "https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html"
    assert "2(h)" in by["yahoo"].licence
    assert by["comtrade"].terms_url == "https://comtrade.un.org/en/license-agreement"
    assert "section 5" in by["comtrade"].licence


def test_this_repository_passes(sources, files):
    assert "data/licences.csv" in files
    found, held = LC.check(paths.ROOT, sources)
    assert found == []
    # only the private development repository may hold them, and only the restricted extracts and fixtures
    if (paths.ROOT / "PRIVATE_REPOSITORY").exists():
        assert all(h.split(":")[0].startswith(("data/extract/ff", "data/extract/fred_", "tests/fixtures/fred_", "french",
                                               "fred")) for h in held), held
    else:
        assert held == []


def test_the_files_removed_in_issue_50_are_not_in_the_working_tree():
    for f in REMOVED:
        assert not (paths.ROOT / f).exists(), f
    # where they are built now: git-ignored
    for d in (comtrade.DIR, stocks.RAW_DIR):
        assert d.is_relative_to(paths.RAW)
    assert "data/raw/" in (paths.ROOT / ".gitignore").read_text().splitlines()


def test_the_files_committed_before_issue_50_would_have_been_flagged(sources, files):
    base = set(LC.problems(sources, files, fetch.load_manifest()))   # private-repository holdings, if any
    found = [p for p in LC.problems(sources, files + REMOVED, fetch.load_manifest()) if p not in base]
    flagged = sorted({p.split(":")[0] for p in found})
    assert flagged == sorted(REMOVED)
    # the four extract files are caught twice: no source lists them, and they carry the name of a banned download
    assert sum(p.startswith("data/extract/company_daily_returns.csv:") for p in found) == 2
    assert sum(p.startswith("tests/fixtures/comtrade_preview_us_imports_china_2017.json:") for p in found) == 1


def _source(**kw):
    base = dict(source_id="a", source="A", tracked_files=("data/a.csv",), manifest_keys=("a_",), licence="L",
                terms_url="https://example.org/terms", redistribute="yes", basis="B")
    return LC.Source(**{**base, **kw})


def test_each_rule_by_hand():
    a = _source()
    assert LC.problems([a], ["data/a.csv", "README.md"], {"a_1": {"file": "x"}}) == []
    assert LC.problems([a], ["data/b.csv"], {}) == ["data/b.csv: belongs to no source, expected exactly one"]
    b = _source(source_id="b", tracked_files=("data/*.csv",), manifest_keys=())
    assert LC.problems([a, b], ["data/a.csv"], {}) == ["data/a.csv: belongs to ['a', 'b'], expected exactly one"]
    assert LC.problems([a], [], {"zz": {}}) == ["manifest entry zz: belongs to no source, expected exactly one"]
    assert LC.problems([_source(redistribute="maybe")], [], {})[0].startswith("a: redistribute is 'maybe'")
    assert LC.problems([_source(terms_url="http://x")], [], {}) == ["a: terms_url is not an https URL"]
    no = _source(redistribute="no")
    assert LC.problems([no], ["data/a.csv"], {}) == [
        "a: may not be redistributed but lists tracked files", "data/a.csv: tracked, but a may not be redistributed"]
    hidden = _source(redistribute="no", tracked_files=())
    other = _source(source_id="o", tracked_files=("tests/fixtures/*",), manifest_keys=())
    assert LC.problems([hidden, other], ["tests/fixtures/x.json"], {"a_1": {"file": "x.json"}}) == [
        "tests/fixtures/x.json: has the name of a downloaded file of a source that may not be redistributed"]


def test_main_prints_the_register_and_exits_zero(capsys, files):
    assert LC.main([]) == 0
    out = capsys.readouterr().out
    assert "| yahoo | no | https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html |" in out
    assert "no file of a source marked no is tracked" in out


def test_licensing_doc_gives_every_verdict_and_terms_url(sources):
    doc = (paths.ROOT / "docs" / "LICENSING.md").read_text()
    table = doc.split("## Summary", 1)[1].split("\n## ", 1)[0]
    rows = [r for r in table.splitlines() if r.startswith("| ") and not r.startswith("| Source")]
    assert len(rows) == len(sources)
    for s, row in zip(sources, rows):
        verdict = row.split(" | ")[2].strip("* ")
        assert verdict.startswith(s.redistribute), (s.source_id, row)
        if s.source_id != "project":
            assert s.terms_url in row, s.source_id
