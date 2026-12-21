"""Checks on the committed real-data extract (runs offline)."""

import datetime as dt

import pandas as pd

from tariffstudy import events, extract, federal_register


def test_extract_loads_with_expected_shape():
    ind, fac, label = extract.load_returns(prefer_full=False)
    assert label.startswith("committed extract")
    assert ind.shape[1] == 49
    assert list(ind.index) == list(fac.index)
    assert ind.index.is_monotonic_increasing


def test_extract_values_match_source_rows_checked_by_hand():
    # Row 20250403 of the French files as downloaded on 2026-12-03:
    # factors: Mkt-RF -5.13, RF 0.02; industries: Agric -3.88, Toys -12.12, Clths -14.05
    ind, fac, _ = extract.load_returns(prefer_full=False)
    day = pd.Timestamp("2025-04-03")
    assert abs(fac.loc[day, "MKT"] - (-0.0511)) < 1e-12
    assert abs(ind.loc[day, "Agric"] - (-0.0388)) < 1e-12
    assert abs(ind.loc[day, "Toys"] - (-0.1212)) < 1e-12
    assert abs(ind.loc[day, "Clths"] - (-0.1405)) < 1e-12


def test_every_event_has_estimation_history_in_extract():
    ind, _, _ = extract.load_returns(prefer_full=False)
    for e in events.load():
        day0 = events.to_trading_day(e.announce_date, ind.index)
        assert ind.index.get_loc(day0) >= 250, e.event_id
        assert len(ind.loc[day0:]) > 5, e.event_id


def test_sic_ranges_extract_round_trips():
    m = extract.load_sic_map()
    assert len(m.industries) == 49
    assert m.sic_to_industry(3312) == "Steel"
    assert m.sic_to_industry(3711) == "Autos"
    assert m.sic_to_industry(3674) == "Chips"


def test_event_dates_agree_with_federal_register_records():
    docs = federal_register.load()
    for e in events.load():
        for number in e.fr_documents:
            d = docs[number]
            published = dt.date.fromisoformat(d["publication_date"])
            assert published >= e.announce_date, (e.event_id, number)
            if e.date_source == "fr_signing_date":
                assert d["signing_date"] == e.announce_date.isoformat(), (e.event_id, number)
            if e.date_source == "fr_publication_date":
                assert published == e.announce_date, (e.event_id, number)


def test_extract_equals_full_files_on_same_dates():
    import pytest

    if not extract.has_full_data():
        pytest.skip("full French files not downloaded (run: python -m tariffstudy fetch)")
    full_ind, full_fac, _ = extract.load_returns(prefer_full=True)
    ind, fac, _ = extract.load_returns(prefer_full=False)
    pd.testing.assert_frame_equal(full_ind.loc[ind.index], ind)
    pd.testing.assert_frame_equal(full_fac.loc[fac.index], fac)
