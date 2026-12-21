"""Robustness table: alternative windows, flagged events dropped, leave-one-event-out.

Hand checks:

* Shape. 4 windows + 2 other normal-return models (market-adjusted and
  Fama-French three-factor) + 3 flagged-event samples + 12 leave-one-out
  rows = 21. Events per row: 12 for every window and model; 12 - 5 anticipated = 7; 12 - 3
  confounded = 9; the two flags do not overlap, so 12 - 8 = 4; 11 for each
  leave-one-out row. With 49 industries, 12 events give 588 industry-events.
* Leave one out. The pooled spread is the plain mean of the 12 per-event
  spreads, so without event k it is (12 x pooled - spread_k) / 11. Example
  with three events of -3%, 0% and +0.3%: pooled = -0.9%; dropping the -3%
  event leaves (3 x -0.9% - (-3%)) / 2 = +0.15%, the mean of 0% and +0.3%.
* Windows. car_path(t) in eventstudy is anchored at zero at the close of day
  -1 with path(-2) = -AR(-1), so CAR[-1,+1] = path(+1) - path(-2) and
  CAR[0,+5] = path(+5), from the same fitted market model.
"""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from tariffstudy import eventstudy, events, extract, pipeline, robustness, spread, warehouse


def _event(eid, anticipated=False, confounded=False):
    return events.Event(eid, dt.date(2025, 1, 1), "x", "escalation", "x", ("1",), "fr_signing_date",
                        "https://x", anticipated, "", confounded)


def test_samples_by_hand():
    evs = [_event("A", anticipated=True), _event("B", confounded=True),
           _event("C", anticipated=True, confounded=True), _event("D")]
    got = dict(robustness.samples(evs))
    assert got == {"drop anticipated": {"A", "C"}, "drop confounded": {"B", "C"},
                   "drop anticipated and confounded": {"A", "B", "C"}}


def test_windows_keep_the_estimation_window():
    ws = robustness.windows()
    assert [w.label for w in ws] == ["[-1,+1]", "[+0,+1]", "[+0,+2]", "[+0,+5]"]
    assert {(w.est_start, w.est_end, w.min_est_obs) for w in ws} == {(-250, -30, 200)}


def test_leave_one_out_formula_by_hand():
    s = np.array([-0.03, 0.0, 0.003])
    pooled = s.mean()
    assert pooled == pytest.approx(-0.009)
    assert (3 * pooled - s[0]) / 2 == pytest.approx(0.0015)


@pytest.fixture(scope="module")
def real():
    ind, fac, _ = extract.load_returns(prefer_full=False)
    evs = events.load()
    con = warehouse.connect(ind, fac, evs, lo=-250, hi=5)
    panel = eventstudy.add_factors(warehouse.event_panel(con), fac)
    dates = {k: v.date().isoformat() for k, v in warehouse.day0(con).items()}
    scores = pipeline.exposure_scores()
    rob = robustness.table(panel, scores, evs, dates, lead="E11")
    return panel, scores, evs, dates, rob


def test_table_shape(real):
    *_, evs, _, rob = real
    assert len(rob) == 4 + 2 + 3 + len(evs) == 21
    assert list(rob.check.value_counts().sort_index().items()) == [
        ("leave one out", 12), ("model", 2), ("sample", 3), ("window", 4)]
    assert list(rob.n_events) == [12, 12, 12, 12, 12, 12, 7, 9, 4] + [11] * 12
    assert list(rob.n_industry_events) == [588] * 6 + [343, 441, 196] + [539] * 12
    assert list(rob.model) == ["market"] * 4 + ["market_adjusted", "ff3"] + ["market"] * 15
    assert (rob.n_clusters == rob.n_events).all()  # no two events share a day 0
    assert set(rob[rob.check == "leave one out"].dropped) == {e.event_id for e in evs}
    assert rob.lead_spread.isna().sum() == 1  # only the row without E11
    num = ["spread", "spread_ci_low", "spread_ci_high", "slope", "slope_ci_low", "slope_ci_high", "slope_p"]
    assert rob[num].notna().all().all()
    assert ((rob.spread_ci_low <= rob.spread) & (rob.spread <= rob.spread_ci_high)).all()
    assert ((rob.slope_ci_low <= rob.slope) & (rob.slope <= rob.slope_ci_high)).all()


def test_baseline_row_is_the_headline_result(real):
    r = pipeline.run(prefer_full=False)
    _, _, _, _, rob = real
    b = robustness.baseline(rob)
    sp = r.spread.set_index("event_id").loc["pooled"]
    sl = r.slopes.set_index("event_id").loc["pooled"]
    assert b.window == "[+0,+1]"
    assert b.spread == pytest.approx(sp.spread, abs=1e-12)
    assert (b.spread_ci_low, b.spread_ci_high) == pytest.approx((sp.ci_low, sp.ci_high), abs=1e-12)
    assert b.slope == pytest.approx(sl.slope, abs=1e-12)
    assert b.slope_p == pytest.approx(sl.p, abs=1e-12)
    assert b.lead_spread == pytest.approx(r.spread.set_index("event_id").loc["E11", "spread"], abs=1e-12)
    n_sig = int(((r.results.ci_low > 0) | (r.results.ci_high < 0)).sum())
    assert b.n_sig == n_sig


def test_leave_one_out_matches_the_formula(real):
    panel, scores, *_ , rob = real
    per = spread.table(eventstudy.run(panel), scores)[0].set_index("event_id")
    pooled = per.loc["pooled", "spread"]
    for row in rob[rob.check == "leave one out"].itertuples():
        expect = (12 * pooled - per.loc[row.dropped, "spread"]) / 11
        assert row.spread == pytest.approx(expect, abs=1e-12), row.dropped


def test_alternative_windows_match_the_car_path(real):
    panel, *_ = real
    path = eventstudy.car_paths(panel).set_index(["event_id", "industry", "rel_day"]).car_path.unstack()
    w = {x.label: x for x in robustness.windows()}
    pre = eventstudy.run(panel, w["[-1,+1]"]).set_index(["event_id", "industry"]).car
    long = eventstudy.run(panel, w["[+0,+5]"]).set_index(["event_id", "industry"]).car
    np.testing.assert_allclose(pre, (path[1] - path[-2]).loc[pre.index], atol=1e-12)
    np.testing.assert_allclose(long, path[5].loc[long.index], atol=1e-12)


def test_panel_too_short_is_refused(real):
    _, scores, evs, dates, _ = real
    ind, fac, _ = extract.load_returns(prefer_full=False)
    short = warehouse.event_panel(warehouse.connect(ind, fac, evs, lo=-250, hi=1))
    with pytest.raises(ValueError, match="panel"):
        robustness.table(short, scores, evs, dates)


def test_summary_lines_mention_every_check(real):
    *_, rob = real
    lines = robustness.summary_lines(rob)
    assert len(lines) == 4
    assert "21 checks" in lines[0] and "of 21" in lines[1]
    assert lines[2].startswith("Other normal-return models, days [+0,+1]: market-adjusted ")
    assert "Fama-French three-factor" in lines[2]


def test_model_rows_use_that_models_cars(real):
    panel, scores, evs, dates, rob = real
    for m in robustness.ALT_MODELS:
        row = rob[(rob.check == "model") & (rob.model == m)].iloc[0]
        assert row.window == "[+0,+1]" and row.dropped == ""
        sp = spread.table(eventstudy.run(panel, model=m), scores)[0].set_index("event_id")
        assert row.spread == pytest.approx(sp.loc["pooled", "spread"], abs=1e-12)
    base = robustness.baseline(rob)
    assert (rob[rob.check == "model"].spread != base.spread).all()


def test_ff3_rows_need_the_factor_columns(real):
    panel, scores, evs, dates, _ = real
    bare = panel.drop(columns=["rf", "mkt_rf", "smb", "hml"])
    with pytest.raises(ValueError, match="add_factors"):
        robustness.table(bare, scores, evs, dates)
    assert len(robustness.table(bare, scores, evs, dates, models=("market_adjusted",))) == 20
