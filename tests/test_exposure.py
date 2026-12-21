import datetime as dt

import pandas as pd
import pytest

from tariffstudy import comtrade, crosswalk, events, exposure, extract


@pytest.fixture(scope="module")
def trade():
    hs2, _, chapters = comtrade.load()
    table = crosswalk.load(sic_map=extract.load_sic_map(), chapters=list(chapters["hs_chapter"]))
    return hs2, table


@pytest.fixture(scope="module")
def by_event(trade):
    hs2, table = trade
    return exposure.for_events(events.load(), hs2, table)


def _ev(event_id, date):
    return events.Event(event_id, dt.date.fromisoformat(date), "", "escalation", "", (),
                        "fr_signing_date", "", False, "")


# --- look-ahead rule ------------------------------------------------------


def test_every_score_uses_data_from_before_its_event_year(by_event):
    year = pd.to_datetime(by_event["event_date"]).dt.year
    assert (by_event["data_year"] < year).all()
    exposure.check_pre_event(by_event)  # raises otherwise


def test_base_years_are_2017_for_2018_2019_events_and_2024_for_2025(by_event):
    got = by_event.groupby("event_id")["data_year"].first().to_dict()
    expected = {e.event_id: (2017 if e.announce_date.year in (2018, 2019) else 2024)
                for e in events.load()}
    assert got == expected
    assert set(got.values()) == {2017, 2024}


@pytest.mark.parametrize("event_year, expected", [(2018, 2017), (2019, 2017), (2024, 2017),
                                                  (2025, 2024), (2026, 2024)])
def test_base_year_is_latest_year_strictly_before(event_year, expected):
    assert exposure.base_year(event_year, (2017, 2024)) == expected


def test_no_data_before_the_event_is_an_error():
    with pytest.raises(exposure.ExposureError, match="no trade data dated before 2017"):
        exposure.base_year(2017, (2017, 2024))


def test_check_fails_when_a_score_uses_event_year_data():
    frame = pd.DataFrame({"event_id": ["E01", "E11"], "event_date": ["2018-03-08", "2025-04-02"],
                          "data_year": [2017, 2025]})
    with pytest.raises(exposure.ExposureError, match=r"\('E11', 2025\)"):
        exposure.check_pre_event(frame)
    frame.loc[1, "data_year"] = 2026  # after the event is just as bad
    with pytest.raises(exposure.ExposureError):
        exposure.check_pre_event(frame)


def test_trade_from_the_event_year_onward_cannot_change_a_score(trade, by_event):
    # Add a fake 2025 year with 1000x the 2024 values and offer it as a base
    # year. 2025 events must still use 2024 and every score must be unchanged.
    hs2, table = trade
    fake = hs2[hs2.year == 2024].assign(year=2025, value_usd=lambda d: d.value_usd * 1000)
    poisoned = pd.concat([hs2, fake], ignore_index=True)
    again = exposure.for_events(events.load(), poisoned, table, years=(2017, 2024, 2025))
    pd.testing.assert_frame_equal(again, by_event)


def test_scores_only_read_their_own_year(trade):
    hs2, table = trade
    alone = exposure.scores(hs2[hs2.year == 2017], table, 2017)
    pd.testing.assert_frame_equal(alone, exposure.scores(hs2, table, 2017))


# --- hand-computed scores ---------------------------------------------------
# Values typed from data/raw/comtrade/comtrade_us_hs2_by_partner.csv (downloaded 2026-12-03 and again 2026-12-05, same rows), 2017, World
# (partner 0) and China (partner 156). Both industries take whole chapters
# (weight 1) in data/hs2_ff49_crosswalk.csv, so each figure is a plain sum.

# Toys: HS 92 musical instruments + HS 95 toys, games and sports goods.
TOYS_M = 1_335_265_162 + 32_704_515_936            # = 34,039,781,098
TOYS_X = 720_835_708 + 6_904_695_462               # = 7,625,531,170
TOYS_MC = 564_841_860 + 26_723_812_652             # = 27,288,654,512
TOYS_XC = 35_014_600 + 190_405_597                 # = 225,420,197

# Steel Works Etc: HS 72 iron and steel, 74 copper, 75 nickel, 76 aluminium,
# 78 lead, 79 zinc, 80 tin, 81 other base metals.
STEEL_M = (28_816_847_585 + 10_100_351_786 + 2_419_698_673 + 23_380_915_146
           + 1_558_742_658 + 2_233_003_548 + 791_847_093 + 2_663_409_374)  # = 71,964,815,863
STEEL_X = (16_105_489_764 + 7_183_465_515 + 2_007_420_430 + 11_587_898_818
           + 168_756_426 + 451_696_673 + 149_446_041 + 2_875_454_987)      # = 40,529,628,654
STEEL_MC = (681_416_428 + 557_189_347 + 54_254_320 + 3_541_544_925
            + 4_673_891 + 141_984_658 + 31_619_098 + 442_514_619)          # = 5,455,197,286
STEEL_XC = (1_067_839_316 + 1_936_206_908 + 229_784_609 + 1_511_551_277
            + 2_468_004 + 52_335_509 + 6_951_115 + 143_337_013)            # = 4,950,473,751


@pytest.mark.parametrize(
    "industry, m, x, mc, xc, shares",
    [
        # import_share, china_import_share, china_export_share, china_trade_share,
        # each worked out by hand from the sums above (to 6 decimals).
        ("Toys", TOYS_M, TOYS_X, TOYS_MC, TOYS_XC, (0.816981, 0.801670, 0.029561, 0.660359)),
        ("Steel", STEEL_M, STEEL_X, STEEL_MC, STEEL_XC, (0.639719, 0.075804, 0.122145, 0.092499)),
    ],
)
def test_hand_computed_2017_scores(by_event, industry, m, x, mc, xc, shares):
    row = by_event[(by_event.event_id == "E02") & (by_event.industry == industry)].iloc[0]
    assert row.data_year == 2017
    assert (row.imports_usd, row.exports_usd) == (m, x)
    assert (row.china_imports_usd, row.china_exports_usd) == (mc, xc)
    imp, cm, cx, ct = shares
    assert row.import_share == pytest.approx(imp, abs=1e-6)
    assert row.export_share == pytest.approx(1 - imp, abs=1e-6)
    assert row.china_import_share == pytest.approx(cm, abs=1e-6)
    assert row.china_export_share == pytest.approx(cx, abs=1e-6)
    assert row.china_trade_share == pytest.approx(ct, abs=1e-6)


def test_toys_is_most_china_import_exposed_in_both_base_years(by_event):
    for year in (2017, 2024):
        g = by_event[by_event.data_year == year].drop_duplicates("industry")
        assert g.sort_values("china_import_share").iloc[-1].industry == "Toys"


# --- structure ----------------------------------------------------------------


def test_split_chapters_share_value_between_industries(trade):
    # HS 84 is split 50/50 between Mach and Hardw; a one-chapter trade table
    # gives both industries half of it.
    _, table = trade
    hs2 = pd.DataFrame({"year": [2017] * 4, "flow": ["M", "X", "M", "X"],
                        "partner_code": [0, 0, 156, 156], "hs_chapter": ["84"] * 4,
                        "value_usd": [100.0, 60.0, 40.0, 0.0]})
    s = exposure.scores(hs2, table, 2017).set_index("industry")
    assert list(s.index) == ["Hardw", "Mach"]
    for ind in s.index:
        assert (s.loc[ind, "imports_usd"], s.loc[ind, "exports_usd"]) == (50.0, 30.0)
        assert s.loc[ind, "import_share"] == pytest.approx(50 / 80)
        assert s.loc[ind, "china_import_share"] == pytest.approx(0.4)
        assert s.loc[ind, "china_export_share"] == 0.0


def test_zero_exports_give_nan_not_zero(trade):
    _, table = trade
    hs2 = pd.DataFrame({"year": [2017, 2017], "flow": ["M", "M"], "partner_code": [0, 156],
                        "hs_chapter": ["95", "95"], "value_usd": [10.0, 4.0]})
    s = exposure.scores(hs2, table, 2017).iloc[0]
    assert s.import_share == 1.0 and s.china_import_share == 0.4
    assert pd.isna(s.china_export_share)


def test_china_above_world_is_rejected(trade):
    _, table = trade
    hs2 = pd.DataFrame({"year": [2017, 2017], "flow": ["M", "M"], "partner_code": [0, 156],
                        "hs_chapter": ["95", "95"], "value_usd": [10.0, 12.0]})
    with pytest.raises(exposure.ExposureError, match="exceeds"):
        exposure.scores(hs2, table, 2017)


def test_scores_cover_the_29_traded_industries_with_valid_shares(by_event):
    assert by_event.groupby("event_id").size().eq(29).all()
    assert exposure.shares_in_range(by_event)
    assert not by_event.duplicated(["event_id", "industry"]).any()


def test_unknown_event_year_is_an_error(trade):
    hs2, table = trade
    with pytest.raises(exposure.ExposureError):
        exposure.for_events([_ev("X1", "2016-06-01")], hs2, table)


def test_build_writes_and_prints_exposure(tmp_path, capsys):
    from tariffstudy import cli

    assert cli.main(["build", "--extract-only", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Industry trade exposure" in out
    assert "2017 trade (events E01, E02, E03, E04, E05, E06, E07), 29 industries" in out
    assert "highest share of imports from China: Toys 80.2%" in out
    written = pd.read_csv(tmp_path / "exposure_scores.csv")
    assert len(written) == 12 * 29
    exposure.check_pre_event(written)
    # a build into another folder keeps its DuckDB warehouse there, checked against the Python CARs
    assert (tmp_path / "warehouse.duckdb").exists()
    assert f"DuckDB warehouse {tmp_path / 'warehouse.duckdb'}: 2352 SQL CARs over 4 windows" in out
