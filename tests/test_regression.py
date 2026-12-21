"""Cross-sectional regression of CAR on exposure.

Hand example 1, one event, three industries (exposure x, CAR y):
    x = 0, 1, 2   y = 1, 3, 2
    mean x = 1, mean y = 2
    Sxx = (-1)^2 + 0^2 + 1^2 = 2
    Sxy = (-1)(-1) + 0(1) + 1(0) = 1
    slope b = Sxy / Sxx = 0.5, intercept a = 2 - 0.5 * 1 = 1.5
    fitted 1.5, 2.0, 2.5, residuals e = -0.5, 1.0, -0.5
    HC0 Var(b) = sum (x - mean x)^2 e^2 / Sxx^2 = (0.25 + 0 + 0.25) / 4 = 0.125
    HC1 = HC0 * n / (n - k) = 0.125 * 3 / 1 = 0.375, se = sqrt(0.375) = 0.612372
    (the classical se would be sqrt(1.5 / 2) = 0.866025, so HC1 is really used)
    t = 0.5 / 0.612372 = 0.816497; with 1 degree of freedom t(0.975) = 12.706205,
    so the 95% interval is 0.5 +/- 7.780930.

Hand example 2, a second event with the same x and y = 0, 0, 3:
    mean y = 1, Sxy = (-1)(-1) + 0(-1) + 1(2) = 3, its own slope 1.5
    Pooled with event fixed effects (within each event, demean x and y):
    b = (1 + 3) / (2 + 2) = 1.0
    demeaned x = -1, 0, 1 in both events; demeaned y = -1, 1, 0 and -1, -1, 2
    residuals = demeaned y - b * demeaned x = 0, 1, -1 and 0, -1, 1
    Cluster scores sum(x_d * e) per event: event 1: -1, event 2: +1
    Var0 = (1 + 1) / (2 + 2)^2 = 0.125
    small-sample factor G/(G-1) * (N-1)/(N-K) = 2/1 * 5/3 = 10/3
    Var = 0.416667, se = 0.645497
    HC1: sum x_d^2 e^2 = 2, Var0 = 2 / 16 = 0.125, * N/(N-K) = 6/3 -> 0.25, se 0.5
"""

import numpy as np
import pandas as pd
import pytest

from tariffstudy import eventstudy, regression, synthetic


def _frames(events):
    cars, scores = [], []
    for e, ys in events.items():
        for k, y in enumerate(ys):
            cars.append({"event_id": e, "industry": f"I{k}", "car": y})
            scores.append({"event_id": e, "industry": f"I{k}", "x": float(k)})
    return pd.DataFrame(cars), pd.DataFrame(scores)


def test_three_point_slope_and_hc1_error_by_hand():
    cars, scores = _frames({"E1": [1.0, 3.0, 2.0]})
    r = regression.per_event(cars, scores, "x").iloc[0]
    assert r.n_obs == 3
    assert r.slope == pytest.approx(0.5)
    assert r.se == pytest.approx(np.sqrt(0.375))
    assert r.se == pytest.approx(0.612372, abs=1e-6)
    assert r.t == pytest.approx(0.816497, abs=1e-6)
    assert r.ci_low == pytest.approx(0.5 - 7.780930, abs=1e-5)
    assert r.ci_high == pytest.approx(0.5 + 7.780930, abs=1e-5)
    fit = regression.fit_event(np.array([1.0, 3.0, 2.0]), np.array([0.0, 1.0, 2.0]))
    assert fit.params[0] == pytest.approx(1.5)
    assert fit.resid == pytest.approx([-0.5, 1.0, -0.5])


def test_pooled_slope_with_event_fixed_effects_and_clustered_error_by_hand():
    cars, scores = _frames({"E1": [1.0, 3.0, 2.0], "E2": [0.0, 0.0, 3.0]})
    ev = regression.per_event(cars, scores, "x").set_index("event_id")
    assert ev.loc["E2", "slope"] == pytest.approx(1.5)
    p = regression.pooled(cars, scores, "x")
    assert p["slope"] == pytest.approx(1.0)
    assert p["se"] == pytest.approx(np.sqrt(10 / 24))
    assert p["se"] == pytest.approx(0.645497, abs=1e-6)
    assert p["se_hc1"] == pytest.approx(0.5)
    assert p["n_obs"] == 6 and p["n_events"] == 2 and p["n_clusters"] == 2


def test_fixed_effects_remove_event_level_shifts():
    # adding a constant to every CAR in one event (a market-wide move) leaves the slope unchanged
    cars, scores = _frames({"E1": [1.0, 3.0, 2.0], "E2": [0.0, 0.0, 3.0]})
    shifted = cars.assign(car=cars.car + np.where(cars.event_id == "E2", 5.0, 0.0))
    a = regression.pooled(cars, scores, "x")
    b = regression.pooled(shifted, scores, "x")
    assert b["slope"] == pytest.approx(a["slope"])
    assert b["se"] == pytest.approx(a["se"])


def test_clusters_follow_dates_not_event_ids():
    cars, scores = _frames({"E1": [1.0, 3.0, 2.0], "E2": [0.0, 0.0, 3.0], "E3": [2.0, 1.0, 0.0]})
    p = regression.pooled(cars, scores, "x", dates={"E1": "2018-04-03", "E2": "2018-04-03",
                                                    "E3": "2019-05-09"})
    assert p["n_events"] == 3 and p["n_clusters"] == 2
    with pytest.raises(ValueError):
        regression.pooled(cars, scores, "x", dates={"E1": "2018-04-03"})


def test_missing_scores_dropped_and_table_shape():
    cars, scores = _frames({"E1": [1.0, 3.0, 2.0, 9.0], "E2": [0.0, 0.0, 3.0, 9.0]})
    scores.loc[scores.industry == "I3", "x"] = np.nan
    out = regression.table(cars, scores, "x")
    assert list(out.event_id) == ["E1", "E2", "pooled"]
    assert list(out.n_obs) == [3, 3, 6]
    assert out.set_index("event_id").loc["pooled", "slope"] == pytest.approx(1.0)
    assert (out.measure == "x").all()


def test_summary_line_scales_to_ten_points():
    line = regression.summary_line({"event_id": "E11", "slope": -0.12, "ci_low": -0.2,
                                    "ci_high": -0.04, "p": 0.004}, "[+0,+1]")
    assert "-1.20% per 10 points" in line and "excludes zero" in line


def test_synthetic_slope_recovered_and_null_not_flagged():
    # SYNTHETIC: day-0 shock = slope x exposure, exposure spread evenly over [0, 1]
    for slope, expect_sig in ((-0.05, True), (0.0, False)):
        cars, scores = [], []
        for i in range(8):
            p, s = synthetic.exposure_panel(slope=slope, seed=300 + i, event_id=f"S{i}")
            cars.append(eventstudy.run(p))
            scores.append(s)
        out = regression.table(pd.concat(cars), pd.concat(scores), "exposure")
        pool = out.set_index("event_id").loc["pooled"]
        sig = pool.ci_low > 0 or pool.ci_high < 0
        assert sig == expect_sig, (slope, pool.to_dict())
        assert pool.ci_low <= slope <= pool.ci_high
