"""results.md: how it is built, and that the committed file matches the code and the full data.

The README's Results section must quote results.md; that check is in
test_readme_results.py.
"""


import pandas as pd
import pytest

from tariffstudy import extract, paths, results, stocks

COMMITTED = paths.ROOT / "results.md"


def test_table_layout():
    assert results.table(["a", "b"], [[1, "x"], [2, "y"]]) == "| a | b |\n|---|---|\n| 1 | x |\n| 2 | y |"


def test_number_formats():
    assert results.pct(-0.0884) == "-8.84%"
    assert results.pct(0.0801) == "+8.01%"
    assert results.share(0.8817) == "88.2%"
    assert results.pval(0.0004) == "< 0.001"
    assert results.pval(0.3276) == "0.328"


def test_crsp_vintage_read_from_the_french_header(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("This file was created using the 202609 CRSP database.\nIt contains ...\n")
    assert results.crsp_vintage(f) == "202609"
    f.write_text("Extract of something\n")
    assert results.crsp_vintage(f) is None


def test_refuses_to_measure_on_the_extract_unless_asked(tmp_path):
    with pytest.raises(results.MissingFullData):
        results.write(out=tmp_path / "results.md", static=tmp_path / "site", raw_dir=tmp_path / "no_raw")
    assert not (tmp_path / "results.md").exists()


@pytest.fixture(scope="module")
def extract_run(tmp_path_factory):
    """results.md on the committed extract, the way CI can build it."""
    d = tmp_path_factory.mktemp("results")
    out = results.write(out=d / "results.md", static=d / "site", extract_only=True)
    return out.read_text(), d / "site"


def test_extract_run_names_its_command_and_data(extract_run):
    text, _ = extract_run
    assert "```\npython -m tariffstudy results --extract-only\n```" in text
    assert "Returns: committed extract in data/extract, 2017-01-03 to 2025-06-30" in text
    assert "CRSP database" not in text  # the extract has no vintage line
    # the trade data are a local download, not part of the committed extract, and the header says so
    assert "UN Comtrade trade is read from the download in data/raw/comtrade" in text


def test_header_names_the_downloads_that_are_never_committed():
    with_stocks = results.local_sources(True)
    assert "data/raw/comtrade" in with_stocks and "data/raw/stocks;" in with_stocks
    assert with_stocks.endswith("Every other source is read from the committed extract in data/extract.")
    without = results.local_sources(False)
    assert "data/raw/comtrade" in without and "no company returns (data/raw/stocks is empty)" in without


def test_one_section_per_result(extract_run):
    text, _ = extract_run
    heads = [line for line in text.splitlines() if line.startswith("## ")]
    assert [h.split(" (")[0] for h in heads] == [
        "## Headline statements and the evidence behind each", "## Event study", "## High-minus-low exposure spread", "## Slope of CAR on exposure",
        "## Another exposure score: china_import_share", "## Placebo dates",
        "## Pooled test allowing for correlated industries",
        "## Rank and sign tests beside the parametric t", "## Robustness",
        "## Out of sample: do 2018-2019 reactions rank 2025?", "## Trade, crosswalk and exposure",
        "## Trade partners and the map", "## Tariff rates and the dollar", "## Company profiles",
        "## Company stock returns against their industry portfolios",
        "## What-if scenarios", "## Research assistant"]


def test_without_the_local_stock_returns_the_section_says_why():
    text = results.stock_section(None, "E11", {})
    assert text.startswith(results.STOCK_HEADING + " (not in this run)")
    assert "Yahoo's terms forbid redistribution" in text and "fetch --stocks" in text


def test_full_run_refuses_without_the_stock_returns(tmp_path, monkeypatch):
    monkeypatch.setattr(results.extract, "has_full_data", lambda raw_dir: True)
    monkeypatch.setattr(results.stocks, "available", lambda: False)
    with pytest.raises(results.MissingFullData, match="fetch --stocks"):
        results.write(out=tmp_path / "results.md", static=tmp_path / "site")
    assert not (tmp_path / "results.md").exists()


def test_company_stock_counts_recounted_from_the_csv(extract_run):
    """Own-stock and industry CARs recounted by hand rule from company_cars.csv, and kept in separate columns."""
    if not stocks.available():
        pytest.skip(stocks.MISSING)
    text, site = extract_run
    c = pd.read_csv(site / "company_cars.csv")
    own = (c.ci_high < 0) | (c.ci_low > 0)
    pairs = c.drop_duplicates(["industry", "event_id"])
    ind = (pairs.industry_ci_high < 0) | (pairs.industry_ci_low > 0)
    assert (len(c), int(own.sum()), len(pairs), int(ind.sum())) == (180, 19, 120, 19)
    assert ("19 of 180 own-stock CARs have a 95% interval that excludes zero (10 negative, 9 positive); "
            "9.0 would be expected by chance. 19 of the 120 distinct industry-events behind them do") in text
    assert "| BBY | Retail | -13.63% | -19.47% to -7.78% | +0.05% | -13.68% | -19.71% to -7.65% | 0.22 |" in text


def test_event_count_matches_the_car_file(extract_run):
    """The headline count, recounted from car_results.csv by hand rule: interval wholly above or below 0."""
    text, site = extract_run
    cars = pd.read_csv(site / "car_results.csv")
    neg = int((cars.ci_high < 0).sum())
    pos = int((cars.ci_low > 0).sum())
    assert (neg, pos) == (24, 32)
    assert ("588 industry-event CARs over days [+0,+1]. 56 of 588 (9.5%) have a 95% interval that excludes "
            "zero (24 negative, 32 positive); 29.4 would be expected by chance.") in text
    # E11: the lowest CAR is Apparel, the highest Autos
    assert "| E11 | 2025-04-02 | -4.32% | 7 of 49 | Apparel -8.84% (t = -4.57) | Automobiles and Trucks +8.01% (t = 2.10) |" \
        in text


def test_every_row_of_the_csv_files_is_in_the_tables(extract_run):
    text, site = extract_run
    rows = [line for line in text.splitlines() if line.startswith("| ")]
    for name, n in [("spread_results", 13), ("slope_results", 13), ("placebo_results", 13),
                    ("pooled_test_results", 39), ("robustness_results", 21), ("outofsample_results", 8),
                    ("nonparametric_results", 156)]:
        assert len(pd.read_csv(site / f"{name}.csv")) == n
    first = {line.split(" | ")[0][2:] for line in rows}
    assert {f"E{i:02d}" for i in range(1, 13)} | {"pooled"} <= first
    assert sum(line.startswith("| leave one out |") for line in rows) == 12


def test_placebo_pool_of_the_extract(extract_run):
    text, _ = extract_run
    assert "60 drawn from 60 eligible days (2025-01-02 to 2025-06-23, exposure base 2024)" in text
    assert "| E11 | 60 | -3.10% | -2.01% to +2.24% | 1.7 | 1.7% | 7 | 2 | 15.0% |" in text


def test_hand_checkable_extras(extract_run):
    """HS 95 in 2017 from the extract: China USD 26,723,812,652 of 32,704,515,936 from the World = 81.7%."""
    text, _ = extract_run
    assert "| HS 95 | 81.7% | 73.8% |" in text
    assert "| HS 61 | 14.9 | 12.35% | 12.79% |" in text           # MFN China paid on knitted apparel
    assert "15 of the 20 largest partners sold the US more" in text
    assert "| E11 | -2.30% | -5.11% to +0.33% | -0.97% | -1.65% to -0.29% | 0.007 |" in text
    # hits by source add up to the hit rates: 32 of 34 = 94.1% (tuning), 17 of 25 = 68.0% (hold-out)
    assert "| Tuning | 10-K | 12 of 12 |" in text and "| Tuning | Federal Register | 20 of 22 |" in text
    assert "| Hold-out | 10-K | 9 of 12 |" in text and "| Hold-out | Federal Register | 8 of 13 |" in text
    assert "| Now | 0.5 | 62.0% | 25 / 36 | 68.0% | 78.7% | 6 | 7 |" in text   # 48 of 61 right calls
    assert "| Now | 7 of 7 | 22 of 29 | 29 of 36 | 80.6% |" in text


def test_scenarios_are_tagged(extract_run):
    text, _ = extract_run
    part = text.split("## What-if scenarios")[1].split("\n## ")[0]
    assert part.startswith(" (hypothetical scenario;")
    assert "Centre [hypothetical scenario] | 95% range [hypothetical scenario]" in part
    assert "[scenario]" not in text and "(estimate;" not in text and "(reported;" not in text


def test_committed_file_is_from_the_full_french_files():
    text = COMMITTED.read_text()
    assert "```\npython -m tariffstudy results\n```" in text
    assert "Returns: full French files in data/raw, built from the " in text
    assert "--extract-only" not in text


@pytest.mark.skipif(not extract.has_full_data(), reason="full French files not in data/raw")
def test_committed_file_is_what_the_command_writes_now(tmp_path):
    """Regenerate on the full data and compare byte for byte (skipped where data/raw is missing, as in CI)."""
    fresh = results.write(out=tmp_path / "results.md", static=tmp_path / "site")
    assert fresh.read_text() == COMMITTED.read_text()
