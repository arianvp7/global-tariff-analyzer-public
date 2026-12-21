"""High-minus-low exposure spread.

The first tests use small numbers worked out by hand. The recovery tests use
SYNTHETIC panels (tariffstudy.synthetic), not market data.

Hand example, one event, six industries (exposure, CAR):
    A (0.10, -1%)  B (0.20, +1%)  | C (0.30, 0%)  D (0.40, 2%) | E (0.50, -3%)  F (0.90, -5%)
    n = 6, so 6 // 3 = 2 per outer group: low = A, B; high = E, F.
    mean low = (-1 + 1) / 2 = 0%, mean high = (-3 - 5) / 2 = -4%, spread = -4%.
    Bootstrap draws only reuse {-1, +1} and {-3, -5}, so the spread can only
    range from -5 - 1 = -6% to -3 + 1 = -2%: the interval must lie in [-6%, -2%].
"""

import numpy as np
import pandas as pd
import pytest

from tariffstudy import eventstudy, spread, synthetic


def _hand():
    scores = pd.DataFrame({"event_id": "E", "industry": list("ABCDEF"),
                           "x": [0.1, 0.2, 0.3, 0.4, 0.5, 0.9]})
    cars = pd.DataFrame({"event_id": "E", "industry": list("ABCDEF"),
                         "car": [-0.01, 0.01, 0.0, 0.02, -0.03, -0.05]})
    return scores, cars


def test_tercile_split_by_hand():
    scores, _ = _hand()
    g = spread.terciles(scores, "x").set_index("industry").group
    assert list(g[list("ABCDEF")]) == ["low", "low", "mid", "mid", "high", "high"]


def test_tercile_sizes_for_29_industries_and_missing_scores_dropped():
    scores = pd.DataFrame({"event_id": "E", "industry": [f"I{k:02d}" for k in range(30)],
                           "x": [float(k) for k in range(29)] + [np.nan]})
    g = spread.terciles(scores, "x")
    assert len(g) == 29
    assert g.group.value_counts().to_dict() == {"low": 9, "mid": 11, "high": 9}
    assert set(g.loc[g.group == "high", "exposure"]) == set(range(20, 29))


def test_ties_broken_by_industry_code():
    scores = pd.DataFrame({"event_id": "E", "industry": ["C", "A", "B"], "x": [1.0, 1.0, 1.0]})
    g = spread.terciles(scores, "x").set_index("industry").group
    assert g["A"] == "low" and g["C"] == "high"


def test_spread_by_hand():
    scores, cars = _hand()
    ev = spread.per_event(cars, spread.terciles(scores, "x"))
    r = ev.iloc[0]
    assert r.car_low == pytest.approx(0.0)
    assert r.car_high == pytest.approx(-0.04)
    assert r.spread == pytest.approx(-0.04)
    assert -0.06 - 1e-12 <= r.ci_low <= r.spread <= r.ci_high <= -0.02 + 1e-12


def test_pooled_is_equal_weighted_mean_of_events():
    ev = pd.DataFrame({"event_id": ["E1", "E2", "E3"], "spread": [-0.04, 0.01, -0.03],
                       "car_high": [0.0, 0.0, 0.0], "car_low": [0.0, 0.0, 0.0]})
    p = spread.pooled(ev)
    # (-4 + 1 - 3) / 3 = -2%
    assert p["spread"] == pytest.approx(-0.02)
    assert p["n_events"] == 3 and p["n_negative"] == 2
    # resampled means of three values lie between the smallest and largest
    assert -0.04 <= p["ci_low"] <= p["ci_high"] <= 0.01


def test_bootstrap_is_reproducible():
    scores, cars = _hand()
    g = spread.terciles(scores, "x")
    a = spread.per_event(cars, g)
    b = spread.per_event(cars, g)
    pd.testing.assert_frame_equal(a, b)


def test_car_path_anchored_at_day_minus_one_and_matches_run():
    panel, _ = synthetic.exposure_panel(n_industries=4, slope=-0.1, seed=7)
    paths = eventstudy.car_paths(panel)
    cars = eventstudy.run(panel).set_index("industry")
    for ind, g in paths.groupby("industry"):
        g = g.set_index("rel_day")
        assert list(g.index) == list(range(-5, 6))
        assert g.loc[-1, "car_path"] == 0.0
        # day +1 of the path is the [0,+1] CAR
        assert g.loc[1, "car_path"] == pytest.approx(cars.loc[ind, "car"])
        # day -3 is minus the abnormal returns of days -2 and -1
        assert g.loc[-3, "car_path"] == pytest.approx(-(g.loc[-2, "ar"] + g.loc[-1, "ar"]))
        assert g.loc[5, "car_path"] == pytest.approx(g.loc[0:5, "ar"].sum())


def test_path_days_must_follow_estimation_window():
    panel, _ = synthetic.exposure_panel(n_industries=3)
    with pytest.raises(ValueError):
        eventstudy.car_paths(panel, days=(-40, 5))


def test_synthetic_exposure_shock_spread_is_recovered():
    # 30 industries with exposure k/29 and a day-0 shock of -10% x exposure.
    # Low group k = 0..9 (mean exposure 4.5/29), high group k = 20..29
    # (mean 24.5/29), so the true spread is -10% x 20/29 = -6.90%.
    panel, scores = synthetic.exposure_panel(n_industries=30, slope=-0.10, seed=11)
    cars = eventstudy.run(panel)
    ev = spread.per_event(cars, spread.terciles(scores, "exposure")).iloc[0]
    true = -0.10 * 20 / 29
    assert ev.n_high == 10 and ev.n_low == 10
    assert ev.ci_low <= true <= ev.ci_high
    assert ev.ci_high < 0
    assert ev.spread == pytest.approx(true, abs=0.02)


def test_synthetic_pooled_spread_recovered_and_null_not_flagged():
    true = -0.05 * 20 / 29
    for slope, expect_sig in ((-0.05, True), (0.0, False)):
        cars, scores = [], []
        for i in range(8):
            p, s = synthetic.exposure_panel(slope=slope, seed=200 + i, event_id=f"S{i}")
            cars.append(eventstudy.run(p))
            scores.append(s)
        out, _ = spread.table(pd.concat(cars), pd.concat(scores), "exposure")
        pool = out.set_index("event_id").loc["pooled"]
        sig = pool.ci_low > 0 or pool.ci_high < 0
        assert sig == expect_sig, (slope, pool.to_dict())
        if slope:
            assert pool.ci_low <= true <= pool.ci_high


def test_synthetic_group_paths_split_on_day_zero():
    panel, scores = synthetic.exposure_panel(slope=-0.10, seed=12)
    paths = spread.group_paths(eventstudy.car_paths(panel), spread.terciles(scores, "exposure"))
    paths = paths.set_index("rel_day")
    assert paths.loc[-1, "spread"] == 0.0
    # before day 0 there is no shock, after it the high group sits about 6.9% lower
    assert abs(paths.loc[-5, "spread"]) < 0.02
    assert paths.loc[0, "spread"] == pytest.approx(-0.069, abs=0.02)
