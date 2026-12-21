"""SQL data-quality checks (quality.py): a clean hand-written fixture passes every check, and one fault
injected per check is caught by that check and no other.

The fixture is synthetic and small enough to check by hand: two industries and the four Fama-French
factors on the 20 NYSE sessions of January 2025 (23 weekdays less New Year's Day, the Carter funeral
closure on the 9th and Martin Luther King Jr. Day on the 20th), one event announced on Saturday
2025-01-18 (day 0 is Tuesday the 21st, 3 days later), two files in a manifest, three HS chapters, and
US trade of 3,000,000 dollars split so that every partner's chapters add up to its total and the partner
totals add up to the World row.
"""

import copy
import dataclasses
import datetime as dt
import json

import pandas as pd
import pytest

from tariffstudy import cli, comtrade, events, extract, fetch, quality

NAMES = [c.name for c in quality.CHECKS]
SESSIONS = quality.nyse_sessions("2025-01-02", "2025-01-31")


def _event(event_id, day):
    return events.Event(event_id, dt.date.fromisoformat(day), "fixture event", "escalation", "all", (),
                        "fr_signing_date", "https://example.org", False, "")


@pytest.fixture
def clean(tmp_path):
    idx = pd.DatetimeIndex(SESSIONS)
    n = len(idx)
    industry = pd.DataFrame({"Agric": [0.01 * ((i % 3) - 1) for i in range(n)],
                             "Toys": [0.005 * ((i % 5) - 2) for i in range(n)]}, index=idx)
    factors = pd.DataFrame({"Mkt-RF": [0.002 * ((i % 4) - 1.5) for i in range(n)], "SMB": 0.001, "HML": -0.001,
                            "RF": 0.0002}, index=idx)
    files = tmp_path / "files"
    files.mkdir()
    (files / "a.csv").write_text("x,y\n1,2\n")
    (files / "b.txt").write_text("hello\n")
    manifest = {"a": {"file": "a.csv", "sha256": fetch.sha256(files / "a.csv")},
                "b": {"file": "b.txt", "sha256": fetch.sha256(files / "b.txt")},
                "not_downloaded": {"file": "absent.zip", "sha256": "0" * 64}}
    hs2 = pd.DataFrame(
        [(2024, "M", code, iso, ch, "H6", v) for code, iso, values in (
            (0, "W00", (1_000_000, 1_500_000, 500_000)),
            (156, "CHN", (599_600, 400_000, 400)),
            (124, "CAN", (400_400, 1_100_000, 499_600)))
         for ch, v in zip(("01", "02", "03"), values)],
        columns=["year", "flow", "partner_code", "partner_iso", "hs_chapter", "classification", "value_usd"])
    totals = pd.DataFrame([(2024, "M", 0, "W00", "World", 3_000_000), (2024, "M", 156, "CHN", "China", 1_000_000),
                           (2024, "M", 124, "CAN", "Canada", 2_000_000)],
                          columns=["year", "flow", "partner_code", "partner_iso", "partner", "value_usd"])
    chapters = pd.DataFrame({"hs_chapter": ["01", "02", "03"], "description": ["Animals", "Meat", "Fish"]})
    wits = pd.DataFrame([(2021, 0, "World (MFN)", "MFN", "01", 0.66), (2021, 0, "World (MFN)", "MFN", "02", 0.0),
                         (2021, 124, "Canada", "applied", "03", 12.0),
                         (2021, 0, "World (MFN)", "MFN", "24", 204.166667)],   # allow-listed tobacco average
                        columns=["year", "partner_code", "partner", "rate_type", "hs_chapter", "rate"])
    return quality.Inputs(
        industry=industry, factors=factors, events=[_event("E01", "2025-01-18")],
        ranges=[("2025-01-02", "2025-01-31")], manifest=manifest, search_dirs=[files],
        crosswalk=pd.DataFrame({"hs_chapter": ["01", "02", "03"]}), wits=wits,
        hs2=hs2, totals=totals, chapters=chapters)


def _failing(inputs):
    results = quality.run(inputs)
    assert [r.name for r in results] == NAMES
    return {r.name: r for r in results if r.failures}, results


def test_nyse_holidays_by_hand():
    assert quality.nyse_holidays(2018) == {dt.date(2018, m, d) for m, d in (
        (1, 1), (1, 15), (2, 19), (3, 30), (5, 28), (7, 4), (9, 3), (11, 22), (12, 5), (12, 25))}
    assert quality.nyse_holidays(2025) == {dt.date(2025, m, d) for m, d in (
        (1, 1), (1, 9), (1, 20), (2, 17), (4, 18), (5, 26), (6, 19), (7, 4), (9, 1), (11, 27), (12, 25))}
    # New Year's Day on a Saturday is not moved to Friday; a Sunday holiday moves to Monday
    assert dt.date(2021, 12, 31) not in quality.nyse_holidays(2021)
    assert dt.date(2017, 1, 2) in quality.nyse_holidays(2017) and dt.date(2023, 1, 2) in quality.nyse_holidays(2023)
    assert len(SESSIONS) == 20 and dt.date(2025, 1, 9) not in SESSIONS and dt.date(2025, 1, 20) not in SESSIONS


def test_clean_fixture_passes_every_check(clean):
    failing, results = _failing(clean)
    assert failing == {}
    checked = {r.name: r.checked for r in results}
    assert checked["returns_key_unique"] == 2 * 20
    assert checked["factors_key_unique"] == 20
    assert checked["no_missing_value_codes"] == 6 * 20          # 2 industries + 4 factors
    assert checked["trading_days_match_nyse"] == 2 * 20         # sessions, in returns and in factors
    assert checked["event_day0_in_extract"] == 1
    assert checked["manifest_sha256_matches"] == 2              # the file not on disk is not counted
    assert checked["comtrade_chapters_in_crosswalk"] == 3
    assert checked["trade_values_non_negative"] == 9 + 3
    assert checked["trade_sums_match_world"] == 1 + 3           # World row, then each partner's chapters
    assert checked["wits_rates_0_to_100"] == 4


def _duplicate_row(i):
    i.industry = pd.concat([i.industry, i.industry.loc[["2025-01-15"]]]).sort_index()


def _missing_code(i):
    i.industry.loc["2025-01-15", "Toys"] = -99.99    # a code the parser should have turned into a gap


def _missing_day(i):
    i.industry = i.industry.drop(pd.Timestamp("2025-01-15"))
    i.factors = i.factors.drop(pd.Timestamp("2025-01-15"))


def _tampered(i):
    (i.search_dirs[0] / "a.csv").write_text("x,y\n1,3\n")


def _unmapped_chapter(i):
    i.hs2.loc[(i.hs2.partner_iso == "CHN") & (i.hs2.hs_chapter == "03"), "hs_chapter"] = "98"


def _negative_value(i):
    i.hs2.loc[(i.hs2.partner_iso == "CHN") & (i.hs2.hs_chapter == "03"), "value_usd"] = -400


def _tariff_140(i):
    i.wits.loc[i.wits.hs_chapter == "01", "rate"] = 140.0


FAULTS = [
    ("duplicate row", _duplicate_row, "returns_key_unique", 2),         # one date, both industries
    ("-99.99", _missing_code, "no_missing_value_codes", 1),
    ("missing trading day", _missing_day, "trading_days_match_nyse", 2),  # absent from returns and factors
    ("tampered checksum", _tampered, "manifest_sha256_matches", 1),
    ("unmapped chapter", _unmapped_chapter, "comtrade_chapters_in_crosswalk", 1),
    ("negative trade value", _negative_value, "trade_values_non_negative", 1),
    ("140% tariff rate", _tariff_140, "wits_rates_0_to_100", 1),
]


@pytest.mark.parametrize("label, inject, check, rows", FAULTS, ids=[f[0] for f in FAULTS])
def test_each_fault_is_caught_by_exactly_its_check(clean, label, inject, check, rows):
    inject(clean)
    failing, _ = _failing(clean)
    assert set(failing) == {check}, label
    assert failing[check].failures == rows


def test_failing_rows_say_what_is_wrong(clean):
    for inject in (_missing_day, _negative_value, _tariff_140, _tampered):
        inject(clean)
    failing, _ = _failing(clean)
    gap = failing["trading_days_match_nyse"].failing
    assert set(gap.source) == {"industry returns", "factors"}
    assert set(pd.to_datetime(gap.date)) == {pd.Timestamp("2025-01-15")}
    neg = failing["trade_values_non_negative"].failing.iloc[0]
    assert (neg.partner_iso, neg.hs_chapter, neg.value_usd) == ("CHN", "03", -400)
    assert failing["wits_rates_0_to_100"].failing.iloc[0].rate == 140.0
    tam = failing["manifest_sha256_matches"].failing.iloc[0]
    assert tam.key == "a" and tam.actual == fetch.sha256(clean.search_dirs[0] / "a.csv")


def test_the_other_checks_catch_their_faults(clean):
    def only(inputs, check):
        failing, _ = _failing(inputs)
        assert set(failing) == {check}
        return failing[check].failing

    i = copy.deepcopy(clean)
    i.factors = pd.concat([i.factors, i.factors.iloc[[3]]]).sort_index()
    assert len(only(i, "factors_key_unique")) == 1
    i = copy.deepcopy(clean)
    i.industry.loc[pd.Timestamp("2025-01-20")] = 0.0   # MLK Day: the NYSE was closed
    i.industry = i.industry.sort_index()
    assert only(i, "trading_days_match_nyse").problem.tolist() == ["data on a day the NYSE was closed"]
    i = copy.deepcopy(clean)
    i.industry.loc["2025-01-15", "Agric"] = -0.30
    assert only(i, "daily_returns_within_25pct").series.tolist() == ["Agric"]
    i.return_allowlist = (("Agric", "2025-01-15", "fixture: a real crash would be named here"),)
    assert _failing(i)[0] == {}
    i = dataclasses.replace(copy.deepcopy(clean), events=[_event("E01", "2025-01-18"), _event("E02", "2025-03-03")])
    assert only(i, "event_day0_in_extract").event_id.tolist() == ["E02"]
    i = copy.deepcopy(clean)
    i.totals.loc[i.totals.partner_iso == "W00", "value_usd"] = 3_010_000   # 0.33% off: beyond the 0.1% tolerance
    # the World row no longer equals the partners' sum, nor the World chapters' sum
    off = only(i, "trade_sums_match_world")
    assert off.partner_iso.tolist() == ["W00", "W00"] and off.parts.tolist() == ["all partners", "chapters"]
    assert off.rel_diff.tolist() == pytest.approx([-10_000 / 3_010_000] * 2)
    i = copy.deepcopy(clean)
    i.wits.loc[i.wits.hs_chapter == "02", "rate"] = -0.5
    assert len(only(i, "wits_rates_0_to_100")) == 1


def test_comtrade_checks_skip_without_the_download(clean):
    clean.hs2 = clean.totals = clean.chapters = None
    results = quality.run(clean)
    skipped = [r.name for r in results if r.skipped]
    assert skipped == ["comtrade_chapters_in_crosswalk", "trade_values_non_negative", "trade_sums_match_world"]
    assert not quality.failed(results)
    assert all("skipped" in r.line() for r in results if r.skipped)


def test_committed_extract_passes_every_check():
    results = quality.run(quality.load_inputs())
    assert not quality.failed(results), quality.report_lines(results)
    checked = {r.name: r.checked for r in results}
    ind, fac, _ = extract.load_returns(prefer_full=False)
    assert checked["returns_key_unique"] == ind.notna().sum().sum()
    # the French calendar of the extract is exactly the NYSE calendar of its two date ranges
    expected = [d for a, b in extract.RANGES for d in quality.nyse_sessions(a, b)]
    assert [d.date() for d in fac.index] == expected
    assert checked["trading_days_match_nyse"] == 2 * len(expected)
    assert checked["event_day0_in_extract"] == len(events.load())
    assert checked["wits_rates_0_to_100"] == 4532
    if comtrade.available():
        assert not any(r.skipped for r in results)


def test_check_data_command_prints_one_line_per_check_and_exits_1_on_failure(clean, capsys, monkeypatch):
    assert cli.main(["check-data"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in out[:len(NAMES)]] == NAMES
    assert out[-1].startswith(f"{len(NAMES)} checks, 0 failed")
    _tariff_140(clean)
    monkeypatch.setattr(quality, "load_inputs", lambda: clean)
    assert cli.main(["check-data"]) == 1
    out = capsys.readouterr().out
    assert "wits_rates_0_to_100" in out and "failures    1  FAIL" in out and "140.0" in out
    assert out.splitlines()[-1] == f"{len(NAMES)} checks, 1 failed"


def test_csv_has_one_row_per_check(clean, tmp_path):
    path = quality.write_csv(quality.run(clean), tmp_path)
    frame = pd.read_csv(path)
    assert frame.check.tolist() == NAMES
    assert (frame.failures == 0).all() and (frame.status == "pass").all()
    assert json.loads(frame.to_json())  # plain values only
