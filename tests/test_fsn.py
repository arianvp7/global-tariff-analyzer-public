import io
import json
import zipfile

import pandas as pd
import pytest

from tariffstudy import edgar, fsn

NUM_HEADER = "adsh\ttag\tversion\tddate\tqtrs\tuom\tdimh\tiprx\tvalue\tfootnote\tfootlen\tdimn\tcoreg\tdurp\tdatp\tdcml"
A = "0000320193-25-000079"
REV = "RevenueFromContractWithCustomerExcludingAssessedTax"


def _num(adsh, tag, ddate, qtrs, dimh, value, iprx="0", coreg="", uom="USD"):
    return "\t".join([adsh, tag, "us-gaap/2025", ddate, qtrs, uom, dimh, iprx, value, "", "0", "0", coreg,
                      "0.0", "0.0", "-6"])


def _zip(tmp_path):
    """A notes data set with Apple's FY2025 revenue rows (values copied from 2025_10_notes.zip) and traps."""
    num = [NUM_HEADER,
           _num(A, REV, "20250930", "4", "0x00000000", "416161000000.0000"),
           _num(A, REV, "20250930", "4", "0x00000000", "416161000000.0000", iprx="1"),  # duplicate fact
           _num(A, REV, "20250930", "4", "0xgeo_us", "151790000000.0000"),
           _num(A, REV, "20250930", "4", "0xgeo_cn", "64377000000.0000"),
           _num(A, REV, "20250930", "4", "0xgeo_oth", "199994000000.0000"),
           _num(A, REV, "20250930", "4", "0xseg_am", "178353000000.0000"),
           _num(A, REV, "20250930", "1", "0xgeo_us", "27000000000.0000"),               # one quarter
           _num(A, REV, "20240930", "4", "0xgeo_us", "142196000000.0000"),              # prior year
           _num(A, REV, "20250930", "4", "0xgeo_us", "1.0000", coreg="Sub"),            # co-registrant
           _num(A, REV, "20250930", "4", "0xgeo_us", ""),                               # nil value
           _num(A, "Assets", "20250930", "0", "0x00000000", "359241000000.0000"),
           _num("0000000001-25-000001", REV, "20250930", "4", "0xgeo_us", "5.0000")]   # another filing
    dim = ["dimhash\tsegments\tsegt", "0x00000000\t\t0", "0xgeo_us\tGeographical=US;\t0",
           "0xgeo_cn\tGeographical=CN;\t0", "0xgeo_oth\tGeographical=OtherCountries;\t0",
           "0xseg_am\tBusinessSegments=AmericasSegment;ConsolidationItems=OperatingSegments;\t0"]
    path = tmp_path / "2025_10_notes.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("num.tsv", "\n".join(num) + "\n")
        zf.writestr("dim.tsv", "\n".join(dim) + "\n")
    return path


def test_period_for_monthly_and_quarterly_sets():
    assert fsn.period_for("2025-10-31") == "2025_10"
    assert fsn.period_for("2026-07-15") == "2026_07"
    assert fsn.period_for("2025-09-30") == "2025q3"
    assert fsn.period_for("2025-02-20") == "2025q1"


def test_read_facts_keeps_annual_usd_facts_of_the_filing_only(tmp_path):
    f = fsn.read_facts(_zip(tmp_path), {A})
    assert len(f) == 6  # total, 3 countries, the Americas segment, the prior-year US row
    assert set(f.adsh) == {A} and "Assets" not in set(f.tag)
    assert (f.segments == "").sum() == 1


def test_geographic_revenue_by_hand(tmp_path):
    g = fsn.geographic_revenue(fsn.read_facts(_zip(tmp_path), {A})).set_index("member")
    assert list(g.index) == ["US", "CN", "OtherCountries"]  # the segment and the 2024 row are not used
    assert (g.scope == "").all() and (g.ddate == "20250930").all() and (g.tag == REV).all()
    assert (g.total == 416161000000).all()
    # Apple FY2025: US 151,790 / 416,161 = 36.47%; China 64,377 / 416,161 = 15.47% (USD millions).
    share = g.value / g.total
    assert round(share["US"] * 100, 2) == 36.47 and round(share["CN"] * 100, 2) == 15.47
    assert g.value.sum() == 416161000000  # Apple's three members add up to the total


def _facts(rows):
    return pd.DataFrame(rows, columns=["adsh", "tag", "ddate", "segments", "value"])


def test_segment_slice_used_only_when_no_whole_company_split():
    # GM's 10-K: geography only inside the Automotive business group, under a tag with no total.
    gm = _facts([("x", REV, "20251231", "", 167971e6),
                 ("x", "RevenueFromContractWithCustomerIncludingAssessedTax", "20251231",
                  "BusinessGroup=Automotive;Geographical=US;", 138108e6),
                 ("x", "RevenueFromContractWithCustomerIncludingAssessedTax", "20251231",
                  "BusinessGroup=Automotive;Geographical=NonUs;", 29863e6)])
    g = fsn.geographic_revenue(gm)
    assert list(g.member) == ["US", "NonUs"] and (g.scope == "BusinessGroup=Automotive").all()
    assert g.total.isna().all()  # no undimensioned total under the same tag: no share
    # With a whole-company split under a later tag, that split wins over an earlier tag's slice.
    ba = _facts([("x", REV, "20251231", "BusinessSegments=Commercial;Geographical=US;", 16357e6),
                 ("x", "Revenues", "20251231", "", 89463e6),
                 ("x", "Revenues", "20251231", "Geographical=US;", 48083e6)])
    g = fsn.geographic_revenue(ba)
    assert list(g.member) == ["US"] and g.tag.iloc[0] == "Revenues" and g.scope.iloc[0] == ""
    assert round(g.value.iloc[0] / g.total.iloc[0] * 100, 1) == 53.7


def test_nothing_tagged_gives_an_empty_table():
    nue = _facts([("x", REV, "20251231", "", 32494e6),
                  ("x", REV, "20251231", "ProductOrService=SteelMills;", 1e9)])
    assert fsn.geographic_revenue(nue).empty
    assert fsn.geographic_revenue(_facts([])).empty


def test_build_writes_the_extract_from_cached_zips(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _zip(raw)
    filings = pd.DataFrame({"ticker": ["AAPL"], "accession": [A], "filing_date": ["2025-10-31"]})

    def no_network(url):
        raise AssertionError(url)

    g = fsn.build(filings, raw_dir=raw, getter=no_network, extract_dir=tmp_path,
                  manifest=tmp_path / "m.json", retrieved="2026-12-04")
    assert list(g.columns) == fsn.COLUMNS and list(g.member) == ["US", "CN", "OtherCountries"]
    assert (g.period_file == "2025_10").all()
    entries = json.loads((tmp_path / "m.json").read_text())
    assert entries["sec_notes_2025_10"]["url"].endswith("/2025_10_notes.zip")
    with pytest.raises(FileNotFoundError):
        fsn.build(filings.assign(filing_date="2026-01-27"), raw_dir=raw, extract_dir=tmp_path,
                  manifest=tmp_path / "m.json")


def test_committed_extract_by_hand():
    g = fsn.load()
    assert set(g.ticker) == {c.ticker for c in edgar.COMPANIES} - {"NUE"}  # Nucor tags no geography
    by = g.set_index(["ticker", "member"])
    # Nike FY2026 (to 2026-05-31): US 20,358 of 46,398 = 43.88%.
    assert by.loc[("NKE", "US"), "value"] == 20358e6 and by.loc[("NKE", "US"), "total"] == 46398e6
    # Best Buy FY2026: US 38,278 + Canada 3,413 = 41,691, the whole total.
    assert by.loc[("BBY", "US"), "value"] + by.loc[("BBY", "CA"), "value"] == by.loc[("BBY", "US"), "total"]
    # Tyson tags only export sales; the scope says so.
    assert g[g.ticker == "TSN"].scope.unique().tolist() == ["ConcentrationRiskByType=ExportSales"]
    # Every chosen row belongs to the 10-K in sec_companies.csv.
    acc = dict(zip(edgar.load_filings().ticker, edgar.load_filings().accession))
    assert all(acc[t] == a for t, a in zip(g.ticker, g.adsh))
