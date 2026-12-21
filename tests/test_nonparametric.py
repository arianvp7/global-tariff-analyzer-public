"""Corrado rank test and generalized sign test, checked on examples worked by hand.

Rank test, two industries, four estimation days and one event day (T = 5):

    A: AR = [0.010, -0.020, 0.000, 0.005 | 0.030]  ranks [4, 1, 2, 3 | 5]
    B: AR = [-0.010, 0.020, 0.015, -0.005 | 0.025] ranks [1, 4, 3, 2 | 5]

    K - (T + 1)/2:  A [1, -2, -1, 0 | 2],  B [-2, 1, 0, -1 | 2]
    Kbar_t = [-0.5, -0.5, -0.5, -0.5 | 2]
    S(K) = sqrt((4 x 0.25 + 4) / 5) = 1
    rank t = Kbar_0 / S(K) = 2.

With U = rank / (T + 1) - 1/2 = (K - 3) / 6 every value is divided by 6, so
the ratio is still 2. Ties share the average rank: [0.01, 0.01, -0.01] ranks
[2.5, 2.5, 1], U = [0.125, 0.125, -0.25].

Two-day window, same industries, last two days as the event window
(A [0.005, 0.030], B [-0.005, 0.025]): Kbar = [-0.5, -0.5, -0.5 | -0.5, 2],
rank t = (-0.5 + 2) / (sqrt(2) x 1) = 1.5 / sqrt(2) = 1.0607.

Generalized sign test, three industries, four estimation days:

    A: + + + -  (3/4)   B: + + - -  (1/2)   C: + + + -  (3/4)
    p_hat = (0.75 + 0.5 + 0.75) / 3 = 2/3
    all three CARs positive: w = 3, N p_hat = 2,
    Z = (3 - 2) / sqrt(3 x 2/3 x 1/3) = 1 / sqrt(2/3) = 1.2247.

In the two-industry rank example p_hat = (2/4 + 2/4) / 2 = 0.5 (a zero AR is
not positive), both CARs are positive, Z = (2 - 1) / sqrt(0.5) = 1.4142.
"""

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from tariffstudy import eventstudy, events, extract, nonparametric, pooled, synthetic, warehouse

A = [0.010, -0.020, 0.000, 0.005, 0.030]
B = [-0.010, 0.020, 0.015, -0.005, 0.025]


def _event(eid, direction="escalation"):
    return events.Event(eid, dt.date(2025, 1, 1), "x", direction, "x", ("1",), "fr_signing_date",
                        "https://x", False, "", False)


def _long(eid: str, cols: dict[str, list[float]], n_event: int = 1) -> pd.DataFrame:
    rows = []
    for ind, ar in cols.items():
        n = len(ar)
        for i, a in enumerate(ar):
            rows.append({"event_id": eid, "industry": ind, "rel_day": i - (n - n_event),
                         "ar": a, "part": "event" if i >= n - n_event else "est"})
    return pd.DataFrame(rows)


def test_standardized_ranks_by_hand_with_a_tie():
    u = nonparametric.standardized_ranks(np.array([[0.01], [0.01], [-0.01]]))
    assert u[:, 0] == pytest.approx([0.125, 0.125, -0.25])
    u = nonparametric.standardized_ranks(np.column_stack([A, B]))
    assert u[:, 0] == pytest.approx((np.array([4, 1, 2, 3, 5]) - 3) / 6)
    assert u[:, 1] == pytest.approx((np.array([1, 4, 3, 2, 5]) - 3) / 6)


def test_rank_test_by_hand():
    a, b = np.array(A), np.array(B)
    r = nonparametric.rank_test(np.column_stack([a[:4], b[:4]]), np.column_stack([a[4:], b[4:]]))
    assert r["s_u"] == pytest.approx(1 / 6)
    assert r["rank_t"] == pytest.approx(2.0)
    assert (r["days"], r["t_days"]) == (1, 5)
    r2 = nonparametric.rank_test(np.column_stack([a[:3], b[:3]]), np.column_stack([a[3:], b[3:]]))
    assert r2["rank_t"] == pytest.approx(1.5 / np.sqrt(2))


def test_sign_test_by_hand():
    est = np.array([[1, 1, 1], [1, 1, 1], [1, -1, 1], [-1, -1, -1]], dtype=float) * 0.01
    g = nonparametric.sign_test(est, [0.02, 0.01, 0.03])
    assert g["p_hat"] == pytest.approx(2 / 3)
    assert g["n_positive"] == 3
    assert g["sign_z"] == pytest.approx(1 / np.sqrt(2 / 3))
    a, b = np.array(A), np.array(B)
    g2 = nonparametric.sign_test(np.column_stack([a[:4], b[:4]]), [a[4], b[4]])
    assert (g2["p_hat"], g2["n_positive"]) == (0.5, 2)
    assert g2["sign_z"] == pytest.approx(np.sqrt(2))
    assert g2["sign_p"] == pytest.approx(0.157299, abs=1e-6)   # 2 x (1 - Phi(1.4142))


def test_event_tests_from_long_abnormal_returns():
    t = nonparametric.event_tests(_long("X", {"A": A, "B": B}))
    assert t["rank_t"] == pytest.approx(2.0)
    assert t["sign_z"] == pytest.approx(np.sqrt(2))
    flipped = nonparametric.event_tests(_long("X", {"A": A, "B": B}), sign=-1.0)
    assert flipped["rank_t"] == pytest.approx(-2.0)   # ranks of -AR are the ranks of AR reversed
    assert flipped["n_positive"] == 0


def test_pooled_rows_flip_de_escalations_and_combine_events():
    """Event Y is X with every AR negated and is a de-escalation, so signed it is X again."""
    x = _long("X", {"A": A, "B": B, "C": [0.002, -0.001, 0.003, -0.004, 0.001]})
    y = x.assign(event_id="Y", ar=-x.ar)
    ar = pd.concat([x, y], ignore_index=True)
    cars = (ar[ar.part == "event"].groupby(["event_id", "industry"]).ar.sum().rename("car").reset_index()
            .assign(se=0.01))
    cars["ci_low"], cars["ci_high"] = cars.car - 0.0196, cars.car + 0.0196
    out = nonparametric.tests_for(cars, ar, [_event("X"), _event("Y", "de-escalation")]).set_index("event_id")
    assert out.loc["Y", "rank_t"] == pytest.approx(-out.loc["X", "rank_t"])
    assert out.loc["pooled", "rank_t"] == pytest.approx(2 * out.loc["X", "rank_t"] / np.sqrt(2))
    assert out.loc["pooled", "n_positive"] == 2 * out.loc["X", "n_positive"]
    assert out.loc["pooled", "n"] == 6
    # the sign Z doubles in N: (2w - 2Np) / sqrt(2 Np(1-p)) = sqrt(2) x Z
    assert out.loc["pooled", "sign_z"] == pytest.approx(np.sqrt(2) * out.loc["X", "sign_z"])
    # the parametric columns are pooled.py's all-industries rows
    resid = ar[ar.part == "est"].rename(columns={"ar": "resid"})
    par = pooled.table(cars, resid, [_event("X"), _event("Y", "de-escalation")]).set_index("event_id")
    assert out.loc["pooled", "t_bmp"] == pytest.approx(par.loc["pooled", "t_bmp"])


def test_bad_inputs_are_refused():
    with pytest.raises(ValueError, match="same industries"):
        nonparametric.rank_test(np.zeros((4, 2)), np.zeros((1, 3)))
    with pytest.raises(ValueError, match="one CAR"):
        nonparametric.sign_test(np.ones((4, 2)), [1.0])
    with pytest.raises(ValueError, match="strictly between"):
        nonparametric.sign_test(np.ones((4, 2)), [1.0, 1.0])


# --- synthetic panels: a shock is found by all three tests, no shock by none ------------------------------------

SYN = [_event("SYN")]


def _tests(panel, model):
    c = eventstudy.run(panel, model=model)
    return nonparametric.tests_for(c, eventstudy.abnormal_returns(panel, model=model), SYN).iloc[0]


@pytest.mark.parametrize("seed", range(4))
def test_synthetic_shock_found_by_all_three_tests(seed):
    """SYNTHETIC: a 1% day-0 shock on 49 industries (residual sd 1%), normal and fat-tailed errors."""
    for df in (None, 3.0):
        t = _tests(synthetic.correlated_panel(shock=0.01, seed=seed, df=df), "market")
        assert max(t.p_bmp, t.rank_p, t.sign_p) < 0.05, (seed, df)
    t = _tests(synthetic.factor_panel(n_industries=49, shock=0.01, seed=seed), "ff3")
    assert max(t.p_bmp, t.rank_p, t.sign_p) < 0.05, seed


@pytest.mark.parametrize("seed", range(3))
def test_synthetic_no_shock_found_by_none(seed):
    t = _tests(synthetic.correlated_panel(shock=0.0, seed=seed), "market")
    assert min(t.p_bmp, t.rank_p, t.sign_p) > 0.05, seed
    t = _tests(synthetic.factor_panel(n_industries=49, shock=0.0, seed=seed), "ff3")
    assert min(t.p_bmp, t.rank_p, t.sign_p) > 0.05, seed


def test_fat_tailed_panel_keeps_its_sd_and_has_fat_tails():
    """SYNTHETIC: residual = ret - 0.0002 - beta_k * mkt with beta_k = 0.6 + 0.8 k / (n - 1)."""
    n = 200
    out = {}
    for df in (None, 3.0):
        p = synthetic.correlated_panel(sigma=0.01, df=df, seed=1, n_industries=n)
        k = p.industry.str[1:].astype(int)
        e = p.ret - 0.0002 - (0.6 + 0.8 * k / (n - 1)) * p.mkt
        out[df] = (e.std(), ((e - e.mean()) ** 4).mean() / e.var() ** 2)
    assert out[None][0] == pytest.approx(0.01, rel=0.02) and out[3.0][0] == pytest.approx(0.01, rel=0.1)
    assert out[None][1] == pytest.approx(3, abs=0.2)   # normal: kurtosis 3
    assert out[3.0][1] > 6                             # Student t with 3 df: far fatter tails
    with pytest.raises(ValueError, match="df"):
        synthetic.correlated_panel(df=2.0)


# --- the committed extract ----------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def real():
    ind, fac, _ = extract.load_returns(prefer_full=False)
    evs = events.load()
    con = warehouse.connect(ind, fac, evs, lo=-250, hi=5)
    panel = eventstudy.add_factors(warehouse.event_panel(con), fac)
    from tariffstudy import robustness
    return panel, evs, nonparametric.table(panel, evs, robustness.windows())


def test_table_covers_every_model_window_and_event(real):
    _, evs, t = real
    assert len(t) == 3 * 4 * (len(evs) + 1) == 156
    assert list(t.columns) == nonparametric.COLUMNS
    assert set(t.model) == set(eventstudy.MODELS)
    assert (t[t.event_id != "pooled"].n == 49).all() and (t[t.event_id == "pooled"].n == 588).all()
    for c in ("p_bmp", "p_kp", "rank_p", "sign_p"):
        assert t[c].between(0, 1).all()
    assert t.p_hat.between(0.4, 0.6).all()


def test_market_rows_repeat_the_pooled_test_table(real):
    panel, evs, t = real
    cars = eventstudy.run(panel)
    pt = pooled.table(cars, pooled.residuals(panel), evs)
    pt = pt[pt.group == "all"].set_index("event_id")
    m = t[(t.model == "market") & (t.window == "[+0,+1]")].set_index("event_id")
    np.testing.assert_allclose(m.t_bmp, pt.t_bmp.loc[m.index], atol=1e-12)
    np.testing.assert_allclose(m.t_kp, pt.t_kp.loc[m.index], atol=1e-12)


def test_sign_count_recounted_from_the_car_table(real):
    panel, _, t = real
    cars = eventstudy.run(panel, model="ff3")
    row = t[(t.model == "ff3") & (t.window == "[+0,+1]") & (t.event_id == "E11")].iloc[0]
    assert row.n_positive == int((cars[cars.event_id == "E11"].car > 0).sum())
