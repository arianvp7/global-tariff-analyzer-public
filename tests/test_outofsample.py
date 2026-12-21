"""Out-of-sample rank check: Spearman correlation and permutation p-value.

Hand checks:

* Ranks. [3, 1, 2, 2]: 1 is lowest (rank 1); the two 2s share ranks 2 and 3,
  so each gets 2.5; 3 gets rank 4 -> [4, 1, 2.5, 2.5].
* No ties. x = 1..5, y = [2, 1, 4, 3, 5]. Rank differences d = -1, +1, -1,
  +1, 0, so sum d^2 = 4 and rho = 1 - 6 x 4 / (5 x (25 - 1)) = 1 - 24/120
  = 0.8.
* Ties. x = [1, 2, 2, 3] has ranks [1, 2.5, 2.5, 4]; y = [1, 3, 2, 4] has
  ranks [1, 3, 2, 4]. Both means are 2.5. Deviations: x [-1.5, 0, 0, 1.5],
  y [-1.5, 0.5, -0.5, 1.5]. Cross products sum to 2.25 + 0 + 0 + 2.25 =
  4.5; squares sum to 4.5 (x) and 5 (y). rho = 4.5 / sqrt(4.5 x 5) =
  sqrt(0.9) = 0.94868. (The d^2 shortcut would give 1 - 6 x 0.5 / 60 = 0.95,
  which is wrong with ties.)
* Exact permutation p. x = y = [1, 2, 3]: rho = 1. Of the 3! = 6 orderings
  of y, only [1, 2, 3] (rho = +1) and [3, 2, 1] (rho = -1) reach |rho| = 1;
  the other four give +0.5 or -0.5. Two-sided p = 2/6 = 1/3. With four
  values, 2 of 24 orderings reach |rho| = 1, so p = 1/12.
"""

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from tariffstudy import events, outofsample, pipeline


def test_ranks_with_ties_by_hand():
    np.testing.assert_array_equal(outofsample.ranks([3, 1, 2, 2]), [4, 1, 2.5, 2.5])
    np.testing.assert_array_equal(outofsample.ranks([5, 5, 5]), [2, 2, 2])
    np.testing.assert_array_equal(outofsample.ranks([-0.02, 0.01, -0.03]), [2, 3, 1])


def test_spearman_no_ties_by_hand():
    x, y = [1, 2, 3, 4, 5], [2, 1, 4, 3, 5]
    d = outofsample.ranks(x) - outofsample.ranks(y)
    assert (d ** 2).sum() == 4
    assert outofsample.spearman(x, y) == pytest.approx(0.8, abs=1e-12)
    assert outofsample.spearman(x, [5, 4, 3, 2, 1]) == pytest.approx(-1.0, abs=1e-12)


def test_spearman_ties_by_hand():
    assert outofsample.spearman([1, 2, 2, 3], [1, 3, 2, 4]) == pytest.approx(math.sqrt(0.9), abs=1e-12)
    assert math.sqrt(0.9) == pytest.approx(0.94868, abs=1e-5)


def test_spearman_uses_order_only():
    x = np.array([-0.031, 0.002, 0.010, -0.004, 0.025])
    y = np.array([-0.020, 0.001, 0.003, 0.004, 0.030])
    rho = outofsample.spearman(x, y)
    assert outofsample.spearman(np.exp(x * 50), y ** 3) == pytest.approx(rho, abs=1e-12)
    assert outofsample.spearman(x, -y) == pytest.approx(-rho, abs=1e-12)


def test_spearman_matches_scipy_with_ties():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 6, 40).astype(float)
    y = x + rng.integers(0, 4, 40)
    assert outofsample.spearman(x, y) == pytest.approx(stats.spearmanr(x, y).statistic, abs=1e-12)


def test_spearman_refuses_bad_input():
    with pytest.raises(ValueError):
        outofsample.spearman([1, 2], [1, 2])
    with pytest.raises(ValueError):
        outofsample.spearman([1, 2, 3], [1, 2, np.nan])
    with pytest.raises(ValueError):
        outofsample.spearman([1, 1, 1], [1, 2, 3])


def test_exact_permutation_p_by_hand():
    p, n, exact = outofsample.permutation_p([1, 2, 3], [1, 2, 3])
    assert (p, n, exact) == (pytest.approx(1 / 3), 6, True)
    p, n, exact = outofsample.permutation_p([1, 2, 3, 4], [1, 2, 3, 4])
    assert (p, n, exact) == (pytest.approx(1 / 12), 24, True)
    # every ordering of y is at least as far from zero as rho = 0 -> p = 1
    assert outofsample.spearman([1, 2, 3], [2, 1, 3]) == pytest.approx(0.5)
    p, *_ = outofsample.permutation_p([1, 2, 3], [2, 1, 3])
    assert p == pytest.approx(1.0)  # all six orderings give |rho| of 0.5 or 1


def test_monte_carlo_p_approaches_the_exact_value():
    p, n, exact = outofsample.permutation_p([1, 2, 3], [1, 2, 3], n_perm=20_000, exact_max=0)
    assert not exact and n == 20_000
    assert p == pytest.approx(1 / 3, abs=0.01)
    # same seed, same answer
    assert outofsample.permutation_p([1, 2, 3], [1, 2, 3], n_perm=20_000, exact_max=0)[0] == p


def test_monte_carlo_p_is_never_zero_and_near_the_t_approximation():
    rng = np.random.default_rng(2)
    x = rng.normal(size=49)
    y = 0.4 * x + rng.normal(size=49)
    p, *_ = outofsample.permutation_p(x, y, n_perm=10_000)
    assert p >= 1 / 10_001
    assert p == pytest.approx(stats.spearmanr(x, y).pvalue, abs=0.01)


def _event(eid, year, direction="escalation", confounded=False):
    return events.Event(eid, dt.date(year, 3, 1), "x", direction, "x", ("1",), "fr_signing_date",
                        "https://x", False, "", confounded)


def _cars(values: dict[str, list[float]], industries=("A", "B", "C", "D")) -> pd.DataFrame:
    return pd.DataFrame([{"event_id": k, "industry": i, "car": v}
                         for k, vals in values.items() for i, v in zip(industries, vals)])


def test_bootstrap_interval_on_a_perfect_ranking_is_one():
    # every resample of pairs from an increasing line is still increasing (ties move together)
    x = np.arange(10.0)
    assert outofsample.bootstrap_interval(x, 3 * x + 1) == (pytest.approx(1.0), pytest.approx(1.0))
    assert outofsample.bootstrap_interval(x, -x) == (pytest.approx(-1.0), pytest.approx(-1.0))


def test_bootstrap_interval_matches_a_plain_loop():
    """Same draws, recomputed one at a time with spearman(), whose ranks are hand-checked above."""
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=12), rng.normal(size=12)
    idx = np.random.default_rng(7).integers(0, 12, size=(300, 12))
    rhos = [outofsample.spearman(x[i], y[i]) for i in idx]
    assert outofsample.bootstrap_interval(x, y, n_boot=300, seed=7) == (
        pytest.approx(np.percentile(rhos, 2.5), abs=1e-12), pytest.approx(np.percentile(rhos, 97.5), abs=1e-12))
    lo, hi = outofsample.bootstrap_interval(x, y)
    assert lo < outofsample.spearman(x, y) < hi
    with pytest.raises(ValueError):
        outofsample.bootstrap_interval(x[:2], y[:2])


def test_signed_sensitivity_by_hand():
    """Two 2018 events, one a de-escalation; industry A: (-0.02 + -(+0.01)) / 2 = -0.015."""
    evs = [_event("P1", 2018), _event("P2", 2018, "de-escalation"), _event("N1", 2025)]
    cars = _cars({"P1": [-0.02, 0.0, 0.01, 0.03], "P2": [0.01, 0.0, -0.01, 0.01],
                  "N1": [-0.04, -0.01, 0.0, 0.02]})
    s = outofsample.sensitivities(cars, evs).set_index("industry")
    assert s.loc["A", "signed_2018-2019"] == pytest.approx(-0.015)
    assert s.loc["A", "raw_2018-2019"] == pytest.approx(-0.005)
    assert s.loc["D", "signed_2018-2019"] == pytest.approx(0.01)
    assert s.loc["A", "signed_2025"] == pytest.approx(-0.04)
    assert (s["n_events_2018-2019"] == 2).all() and (s.n_events_2025 == 1).all()


def test_table_by_hand():
    """Signed 2018-2019 sensitivities A..E = -1.5, 0, 1, 1, 2 ranked against 2025 (P2 is flipped)."""
    ind = ("A", "B", "C", "D", "E")
    evs = [_event("P1", 2018), _event("P2", 2019, "de-escalation"), _event("N1", 2025),
           _event("N2", 2025, confounded=True)]
    # whole numbers (think basis points) so that C and D tie exactly; 0.03 - 0.01 is not 0.02 in floats
    cars = _cars({"P1": [-2, 0, 1, 3, 2], "P2": [1, 0, -1, 1, -2],
                  "N1": [-5, -1, 0, 2, 3], "N2": [-5, -1, 0, 2, 3]}, ind)
    t = outofsample.table(cars, evs).set_index("comparison")
    assert list(t.index) == ["2025 average, signed", "2025 average, raw",
                             "2025 average, signed, without confounded", "N1 only, signed", "N2 only, signed"]
    # signed 2018-2019: A (-2 - 1)/2 = -1.5, B 0, C (1 + 1)/2 = 1, D (3 - 1)/2 = 1, E (2 + 2)/2 = 2
    # -> ranks 1, 2, 3.5, 3.5, 5
    # 2025 average (N2 repeats N1) -> ranks 1..5. Deviations from 3: x -2, -1, .5, .5, 2;
    # y -2, -1, 0, 1, 2. Cross products 9.5, squares 9.5 and 10: rho = sqrt(0.95)
    assert t.loc["2025 average, signed", "rho"] == pytest.approx(math.sqrt(0.95), abs=1e-12)
    assert t.loc["N1 only, signed", "rho"] == pytest.approx(math.sqrt(0.95), abs=1e-12)
    assert t.loc["2025 average, signed", "exact"] and t.loc["2025 average, signed", "n_perm"] == 120
    # five values, exact: p is a multiple of 1/120
    assert (t.loc["2025 average, signed", "p_perm"] * 120) == pytest.approx(
        round(t.loc["2025 average, signed", "p_perm"] * 120))
    assert t.loc["2025 average, signed, without confounded", "events_2025"] == "N1"
    assert t.loc["2025 average, signed", "events_2018_2019"] == "P1 P2"
    # only 5 industries: the "most hurt" group is all of them, chance overlap 5 x 5 / 5
    assert t.loc["2025 average, signed", "bottom_overlap"] == 5
    assert t.loc["2025 average, signed", "bottom_overlap_chance"] == pytest.approx(5.0)


def test_missing_industry_is_dropped_everywhere():
    evs = [_event("P1", 2018), _event("N1", 2025)]
    cars = _cars({"P1": [-0.02, 0.0, 0.01, 0.03], "N1": [-0.05, -0.01, 0.0, 0.02]})
    cars = cars[~((cars.event_id == "N1") & (cars.industry == "D"))]
    t = outofsample.table(cars, evs)
    assert (t.n_industries == 3).all()


@pytest.fixture(scope="module")
def real():
    r = pipeline.run(prefer_full=False, with_spread=False)
    evs = events.load()
    return r.results, evs, outofsample.table(r.results, evs)


def test_real_table_shape(real):
    _, evs, t = real
    later = sorted(e.event_id for e in evs if e.announce_date.year == 2025)
    assert later == ["E08", "E09", "E10", "E11", "E12"]
    assert list(t.comparison) == (["2025 average, signed", "2025 average, raw",
                                   "2025 average, signed, without confounded"]
                                  + [f"{k} only, signed" for k in later])
    assert (t.n_industries == 49).all()
    assert (t.n_perm == outofsample.N_PERM).all() and not t.exact.any()
    assert ((t.p_perm > 0) & (t.p_perm <= 1)).all()
    assert t.events_2018_2019.iloc[0] == "E01 E02 E03 E04 E05 E06 E07"
    assert t.events_2018_2019.iloc[2] == "E01 E03 E04 E05 E06 E07"  # E02 confounded
    assert t.events_2025.iloc[2] == "E09 E10 E11"                    # E08, E12 confounded


def test_real_headline_matches_scipy(real):
    cars, evs, t = real
    s = outofsample.sensitivities(cars, evs)
    ref = stats.spearmanr(s["signed_2018-2019"], s["signed_2025"])
    head = t.iloc[0]
    assert head.rho == pytest.approx(ref.statistic, abs=1e-12)
    assert head.p_perm == pytest.approx(ref.pvalue, abs=0.02)


def test_flipping_a_de_escalation_flips_rho(real):
    cars, evs, t = real
    s = outofsample.sensitivities(cars, evs).set_index("industry")
    e12 = cars[cars.event_id == "E12"].set_index("industry").car
    raw = outofsample.spearman(s["signed_2018-2019"].values, e12.loc[s.index].values)
    assert t.set_index("comparison").loc["E12 only, signed", "rho"] == pytest.approx(-raw, abs=1e-12)
