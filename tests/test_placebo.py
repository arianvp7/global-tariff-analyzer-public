"""Placebo dates.

Hand example for the candidate rule (test_candidates_by_hand). Thirty
weekdays starting Monday 2018-01-01, then a jump to 2019-01-01 for ten more
weekdays, so positions 0-29 are one data segment and 30-39 another. Small
windows: estimation days -6 to -3, event days 0 to +1, path days -2 to +2,
exclusion 2 trading days, one event at position 15.

* Position p needs p - 6 >= 0 and p + 2 inside the same segment:
  6 <= p <= 27 in the first segment, and p - 6 >= 30 means p >= 36 with
  p + 2 <= 39, so 36 or 37 in the second.
* Only 2018 is allowed, which removes 36 and 37.
* Excluding |p - 15| <= 2 removes 13 to 17.
  Left: 6-12 and 18-27, 17 positions.

Hand example for the percentile (test_where_by_hand). Placebo spreads
-3%, -1%, 0%, +1%, +2% and a real spread of -2%: one of five placebo values
is at or below it, so percentile 20; two (-3% and +2%) are at least 2 points
from zero, so 40% are as extreme. Placebo counts 0, 1, 2, 3, 10 and a real
count of 3: four of five are at or below 3 (percentile 80), two are 3 or
more (40%).
"""

import numpy as np
import pandas as pd
import pytest

from tariffstudy import eventstudy, events, extract, pipeline, placebo, warehouse


def _toy_calendar():
    dates = pd.bdate_range("2018-01-01", periods=30).append(pd.bdate_range("2019-01-01", periods=10))
    rng = np.random.default_rng(0)
    return placebo.Calendar(dates, rng.normal(size=(40, 2)), rng.normal(size=40), ["A", "B"])


def test_candidates_by_hand():
    cal = _toy_calendar()
    w = eventstudy.Windows(est_start=-6, est_end=-3, event_start=0, event_end=1, min_est_obs=3)
    got = placebo.candidates(cal, {"E": 15}, {2018}, w, days=(-2, 2), exclude=2)
    assert list(got) == list(range(6, 13)) + list(range(18, 28))
    # without the year rule the two second-segment days appear; nothing crosses the gap
    got = placebo.candidates(cal, {"E": 15}, {2018, 2019}, w, days=(-2, 2), exclude=2)
    assert list(got[-2:]) == [36, 37]


def test_where_by_hand():
    s = placebo._where(-0.02, np.array([-0.03, -0.01, 0.0, 0.01, 0.02]))
    assert s["percentile"] == pytest.approx(20.0)
    assert s["share_as_extreme"] == pytest.approx(0.4)
    n = placebo._where(3, np.array([0, 1, 2, 3, 10]))
    assert n["percentile"] == pytest.approx(80.0)
    assert n["share_at_least"] == pytest.approx(0.4)


@pytest.fixture(scope="module")
def real():
    ind, fac, _ = extract.load_returns(prefer_full=False)
    cal = placebo.calendar(ind, fac)
    evs = events.load()
    pl = placebo.run_placebos(cal, evs, pipeline.exposure_scores())
    return cal, evs, ind, fac, pl


def test_no_placebo_day_inside_any_event_window(real):
    cal, evs, _, _, pl = real
    lo, hi = eventstudy.PATH_DAYS
    pos = placebo.event_positions(cal, evs)
    event_days = {cal.dates[p + k] for p in pos.values() for k in range(lo, hi + 1)}
    event_window = {cal.dates[p + k] for p in pos.values() for k in (0, 1)}
    assert len(pl) > 0
    for p in pl.position:
        # day 0 and day +1 of a placebo are never a day of an event's [0,+1] window
        assert cal.dates[p] not in event_window and cal.dates[p + 1] not in event_window
        # and the placebo's days -5..+5 never share a day with any event's days -5..+5
        assert not {cal.dates[p + k] for k in range(lo, hi + 1)} & event_days
        assert min(abs(p - e) for e in pos.values()) > placebo.EXCLUDE
    assert pl.date.is_unique


def test_placebo_days_use_same_period_and_do_not_cross_the_data_gap(real):
    cal, evs, _, _, pl = real
    w = eventstudy.Windows()
    years = pd.to_datetime(pl.date).dt.year
    assert set(years[pl.base_year == 2017]) <= {2018, 2019}
    assert set(years[pl.base_year == 2024]) == {2025}
    for p in pl.position:
        start, end = cal.dates[p + w.est_start], cal.dates[p + eventstudy.PATH_DAYS[1]]
        # the extract jumps from 2019 to 2024; a window never spans that jump
        assert (end - start).days < 400


def test_cars_on_matches_event_study_on_a_real_event(real):
    cal, evs, ind, fac, _ = real
    w = eventstudy.Windows()
    e11 = [e for e in evs if e.event_id == "E11"]
    con = warehouse.connect(ind, fac, e11, lo=w.est_start, hi=eventstudy.PATH_DAYS[1])
    panel = warehouse.event_panel(con)
    ref = eventstudy.run(panel, w).set_index("industry")
    paths = eventstudy.car_paths(panel, w)
    got = placebo.cars_on(cal, placebo.event_positions(cal, e11)["E11"], w).set_index("industry")
    assert len(got) == len(ref) == 49
    np.testing.assert_allclose(got.car, ref.car[got.index], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(got.se, ref.se[got.index], rtol=1e-10)
    apparel = paths[paths.industry == "Clths"].sort_values("rel_day").car_path.to_numpy()
    np.testing.assert_allclose(got.loc["Clths", "path"], apparel, atol=1e-12)


def test_compare_is_reproducible_and_pooled_row_is_consistent(real):
    _, evs, _, _, pl = real
    r = pipeline.run(prefer_full=False)
    a = placebo.compare(pl, evs, r.spread, r.results)
    b = placebo.compare(pl, evs, r.spread, r.results)
    pd.testing.assert_frame_equal(a, b)
    ev, pool = a[a.event_id != "pooled"], a.set_index("event_id").loc["pooled"]
    assert len(ev) == 12
    assert pool.spread == pytest.approx(ev.spread.mean())
    assert pool.n_sig == ev.n_sig.sum() == 56
    assert ((a.spread_percentile >= 0) & (a.spread_percentile <= 100)).all()


def test_band_is_zero_on_day_minus_one(real):
    *_, pl = real
    b = placebo.band(pl, 2024).set_index("rel_day")
    assert b.loc[-1, "p2_5"] == 0.0 and b.loc[-1, "p97_5"] == 0.0
    assert (b.p2_5 <= b.p97_5).all()
