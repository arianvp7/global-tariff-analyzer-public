"""Pooled significance test: BMP t, Kolari-Pynnonen adjustment, residual correlation.

Hand checks:

* BMP. SCAR = [1, 2, 3, 6]: mean 3; deviations -2, -1, 0, 3, squares sum to
  14, sample variance 14 / 3, sd = 2.16025. t = 3 / (2.16025 / sqrt(4))
  = 6 / 2.16025 = 2.77746.
* KP factor. n = 4, r = 0.1: sqrt((1 - 0.1) / (1 + 3 x 0.1)) = sqrt(0.9 / 1.3)
  = 0.83205, so t_KP = 2.77746 x 0.83205 = 2.31099. With r = 0 the factor is 1.
* Average correlation. Residual columns a = [1, -1, 1, -1], b = 2a and
  c = [1, 1, -1, -1]: corr(a, b) = 1, corr(a, c) = corr(b, c) = 0 (the
  cross products 1 - 1 - 1 + 1 sum to zero), so the average over the 3 pairs
  is 1/3.
* Block correlation. Events of 3 and 2 industries with r = 1/3 and 0.5:
  pairs inside events 3 x 2 x 1/3 + 2 x 1 x 0.5 = 3 out of 5 x 4 = 20 pairs,
  so r_pooled = 0.15.
* Count test. 2 independent 5% tests: P(at least 1 rejects) = 1 - 0.95^2
  = 0.0975.
* Pooled table. E1 (escalation) SCARs [1, 2, 3] with residuals a, b, c above
  (r = 1/3); E2 (de-escalation) SCARs [-1, -2, -3] with uncorrelated
  residuals (r = 0). Flipping E2 gives [1, 2, 3, 1, 2, 3]: mean 2, sample sd
  sqrt(4 / 5) = 0.894427, t_BMP = 2 / (0.894427 / sqrt(6)) = 5.47723.
  r_pooled = 3 x 2 x 1/3 / (6 x 5) = 1/15; factor sqrt((14/15) / (1 + 5/15))
  = sqrt(0.7) = 0.836660; t_KP = 4.58258.
"""

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tariffstudy import eventstudy, events, pipeline, pooled, synthetic


def test_bmp_by_hand():
    b = pooled.bmp([1, 2, 3, 6])
    assert b["n"] == 4
    assert b["mean_scar"] == 3
    assert b["sd_scar"] == pytest.approx(math.sqrt(14 / 3), abs=1e-12)
    assert b["t_bmp"] == pytest.approx(2.77746, abs=1e-5)
    assert b["p_bmp"] == pytest.approx(2 * stats.t.sf(2.77746, 3), abs=1e-5)


def test_bmp_matches_one_sample_t_test():
    x = np.array([0.4, -1.2, 2.1, 0.3, 0.9, -0.1])
    b = pooled.bmp(x)
    ref = stats.ttest_1samp(x, 0.0)
    assert b["t_bmp"] == pytest.approx(ref.statistic, abs=1e-12)
    assert b["p_bmp"] == pytest.approx(ref.pvalue, abs=1e-12)


def test_kp_factor_by_hand():
    assert pooled.kp_factor(4, 0.1) == pytest.approx(math.sqrt(0.9 / 1.3), abs=1e-12)
    assert pooled.kp_factor(4, 0.1) * 2.77746 == pytest.approx(2.31099, abs=1e-5)
    assert pooled.kp_factor(49, 0.0) == 1.0
    # 49 industries at the 2025 level of correlation: a t of 3 becomes about 1
    assert pooled.kp_factor(49, 0.13) == pytest.approx(math.sqrt(0.87 / 7.24), abs=1e-12)
    with pytest.raises(ValueError):
        pooled.kp_factor(4, -0.5)  # 1 + 3 x (-0.5) < 0 is impossible for 4 series


def test_kp_interval_by_hand():
    """SCARs 1, 2, 3, 6 with r = 0.1: mean 3, sd sqrt(14/3) = 2.16025, se 2.16025 / 2 = 1.08012,
    divided by the KP factor sqrt(0.9 / 1.3) = 0.83205 gives 1.29815; t(0.975, 3) = 3.18245 from a
    t table, so the half-width is 4.13125 and the interval -1.13125 to 7.13125. It includes zero,
    as it must: t_KP = 3 / 1.29815 = 2.311 is below 3.18245."""
    lo, hi = pooled.kp_interval(3.0, math.sqrt(14 / 3), 4, math.sqrt(0.9 / 1.3))
    assert lo == pytest.approx(-1.13125, abs=1e-4)
    assert hi == pytest.approx(7.13125, abs=1e-4)
    # with no correlation it is the ordinary one-sample t interval
    x = np.array([0.4, -1.2, 2.1, 0.3, 0.9, -0.1])
    ref = stats.ttest_1samp(x, 0.0).confidence_interval(0.95)
    lo, hi = pooled.kp_interval(x.mean(), x.std(ddof=1), len(x), 1.0)
    assert (lo, hi) == (pytest.approx(ref.low, abs=1e-12), pytest.approx(ref.high, abs=1e-12))


def test_mean_correlation_by_hand():
    a = np.array([1.0, -1, 1, -1])
    e = np.column_stack([a, 2 * a, [1.0, 1, -1, -1]])
    assert pooled.mean_correlation(e) == pytest.approx(1 / 3, abs=1e-12)


def test_block_correlation_by_hand():
    assert pooled.block_correlation([3, 2], [1 / 3, 0.5]) == pytest.approx(0.15, abs=1e-12)
    assert pooled.block_correlation([49], [0.13]) == pytest.approx(0.13, abs=1e-12)


def test_count_p_by_hand():
    assert pooled.count_p(1, 2) == pytest.approx(0.0975, abs=1e-12)
    assert pooled.count_p(0, 49) == pytest.approx(1.0)
    assert pooled.count_p(3, 3) == pytest.approx(0.05 ** 3, abs=1e-15)


def _event(eid, direction):
    return events.Event(eid, dt.date(2025, 3, 1), "x", direction, "x", ("1",), "fr_signing_date",
                        "https://x", False, "", False)


def test_pooled_table_by_hand():
    evs = [_event("E1", "escalation"), _event("E2", "de-escalation")]
    cars = pd.DataFrame({"event_id": ["E1"] * 3 + ["E2"] * 3, "industry": list("ABC") * 2,
                         "car": [0.01, 0.04, 0.03, -0.02, -0.02, -0.06],
                         "se": [0.01, 0.02, 0.01, 0.02, 0.01, 0.02]})
    cars["ci_low"] = cars.car - 1.96 * cars.se
    cars["ci_high"] = cars.car + 1.96 * cars.se
    a = [1.0, -1, 1, -1]
    res = {"E1": {"A": a, "B": [2 * v for v in a], "C": [1.0, 1, -1, -1]},
           "E2": {"A": a, "B": [1.0, 1, -1, -1], "C": [1.0, -1, -1, 1]}}
    resid = pd.DataFrame([{"event_id": e, "industry": i, "rel_day": d, "resid": v}
                          for e, cols in res.items() for i, vals in cols.items()
                          for d, v in enumerate(vals)])
    t = pooled.table(cars, resid, evs).set_index("event_id")
    assert list(t.group.unique()) == ["all"]
    e1, e2, pool = t.loc["E1"], t.loc["E2"], t.loc["pooled"]
    assert e1.rbar == pytest.approx(1 / 3, abs=1e-12)
    assert e2.rbar == pytest.approx(0.0, abs=1e-12)
    assert e2.mean_scar == pytest.approx(-2.0)        # per-event rows are not flipped
    assert bool(pool.signed) and not bool(e1.signed)
    assert pool.n == 6
    assert pool.mean_scar == pytest.approx(2.0)
    assert pool.t_bmp == pytest.approx(5.47723, abs=1e-5)
    assert pool.rbar == pytest.approx(1 / 15, abs=1e-12)
    assert pool.kp_factor == pytest.approx(math.sqrt(0.7), abs=1e-12)
    assert pool.t_kp == pytest.approx(4.58258, abs=1e-5)
    # the interval uses the same KP standard error, so it excludes zero exactly when |t_KP| > t(0.975, n - 1)
    se_kp = pool.mean_scar / pool.t_kp
    half = stats.t.ppf(0.975, 5) * se_kp
    assert (pool.scar_ci_low, pool.scar_ci_high) == (pytest.approx(2.0 - half), pytest.approx(2.0 + half))
    assert pool.scar_ci_low > 0 and e1.scar_ci_low < e1.mean_scar < e1.scar_ci_high
    assert pool.mean_car == pytest.approx((0.08 + 0.10) / 6)
    assert pool.n_sig == int(((cars.ci_low > 0) | (cars.ci_high < 0)).sum())


def test_wide_cars_and_residuals_match_eventstudy():
    w = eventstudy.Windows()
    p = synthetic.correlated_panel(n_industries=6, rho=0.2, seed=3, shock=0.01)
    res = eventstudy.run(p, w)
    wide = p.pivot(index="rel_day", columns="industry", values="ret")
    mkt = p.groupby("rel_day").mkt.first()
    est = (wide.index >= w.est_start) & (wide.index <= w.est_end)
    win = (wide.index >= w.event_start) & (wide.index <= w.event_end)
    car, se, e = pooled.wide_cars(wide.values[est], mkt.values[est], wide.values[win], mkt.values[win])
    np.testing.assert_allclose(car, res.car.to_numpy(), atol=1e-12)
    np.testing.assert_allclose(se, res.se.to_numpy(), atol=1e-12)
    long = pooled.residuals(p, w).pivot(index="rel_day", columns="industry", values="resid")
    np.testing.assert_allclose(long.to_numpy(), e, atol=1e-12)


def test_correlated_panel_has_the_requested_correlation():
    p = synthetic.correlated_panel(n_industries=10, rho=0.3, seed=1)
    resid = pooled.residuals(p)
    wide = resid.pivot(index="rel_day", columns="industry", values="resid")
    assert pooled.mean_correlation(wide.to_numpy()) == pytest.approx(0.3, abs=0.08)
    with pytest.raises(ValueError):
        synthetic.correlated_panel(rho=1.0)


def _size(rho: float, sims: int, n: int = 49) -> tuple[float, float]:
    """Rejection rates of BMP and KP at 5% on SYNTHETIC no-shock panels."""
    w = eventstudy.Windows()
    rej_b = rej_k = 0
    for s in range(sims):
        p = synthetic.correlated_panel(n_industries=n, rho=rho, sigma=0.008, seed=500 + s)
        wide = p.pivot(index="rel_day", columns="industry", values="ret")
        mkt = p.groupby("rel_day").mkt.first()
        est = (wide.index >= w.est_start) & (wide.index <= w.est_end)
        win = (wide.index >= w.event_start) & (wide.index <= w.event_end)
        car, se, e = pooled.wide_cars(wide.values[est], mkt.values[est], wide.values[win], mkt.values[win])
        b = pooled.bmp(car / se)
        t_kp = b["t_bmp"] * pooled.kp_factor(n, pooled.mean_correlation(e))
        rej_b += b["p_bmp"] < 0.05
        rej_k += pooled.two_sided_p(t_kp, n - 1) < 0.05
    return rej_b / sims, rej_k / sims


def test_kp_keeps_size_on_correlated_synthetic_panels():
    bmp_rate, kp_rate = _size(rho=0.13, sims=300)
    assert bmp_rate > 0.25          # the unadjusted test rejects far too often
    assert 0.02 <= kp_rate <= 0.09  # the adjusted one stays near 5%


@pytest.fixture(scope="module")
def real():
    return pipeline.run(prefer_full=False)


def test_real_pooled_rows(real):
    t = real.pooled
    assert set(t.group) == {"all", "high", "low"}
    pool = t[(t.event_id == "pooled") & (t.group == "all")].iloc[0]
    assert pool.n == len(real.results)
    sig = int(((real.results.ci_low > 0) | (real.results.ci_high < 0)).sum())
    assert pool.n_sig == sig
    assert len(t[(t.group == "all") & (t.event_id != "pooled")]) == 12
    # adjusting for positive correlation can only shrink |t|
    assert (t.t_kp.abs() <= t.t_bmp.abs() + 1e-12).all()
    for r in t.itertuples():
        assert r.kp_factor == pytest.approx(pooled.kp_factor(r.n, r.rbar))


def test_real_groups_match_the_terciles(real):
    t = real.pooled.set_index(["event_id", "group"])
    for (eid, g), n in real.groups[real.groups.group != "mid"].groupby(["event_id", "group"]).size().items():
        assert t.loc[(eid, g), "n"] == n


def test_without_spread_only_all_industries():
    r = pipeline.run(prefer_full=False, with_spread=False)
    assert set(r.pooled.group) == {"all"}


def test_summary_line_mentions_both_tests(real):
    row = real.pooled[(real.pooled.event_id == "pooled") & (real.pooled.group == "all")].iloc[0]
    line = pooled.summary_line(row, "[+0,+1]")
    assert "BMP t" in line and "Kolari-Pynnonen" in line and "industry-events" in line
