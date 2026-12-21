"""The three normal-return models of eventstudy.run, checked by hand and against statsmodels.

Fama-French three-factor model, five estimation days worked by hand
(factors in decimals, t = -2..2):

    Mkt-RF = 0.01 t        = [-0.02, -0.01,  0.00,  0.01, 0.02]
    SMB    = 0.01 (t^2 - 2) = [ 0.02, -0.01, -0.02, -0.01, 0.02]
    HML    = 0.01 [0, 1, 0, -1, 0]
    RF     = 0.0001 every day

The excess return is built as 0.001 + 1.2 Mkt-RF + 0.5 SMB - 0.3 HML + e with
e = 0.001 x [1, -4, 6, -4, 1]. That e is orthogonal to 1, t, t^2 and
[0, 1, 0, -1, 0] (the fourth difference kills every cubic), so OLS gives back
exactly alpha 0.001, b 1.2, s 0.5, h -0.3, and

    excess = [-0.012, -0.023, -0.003, 0.007, 0.036]
    SSR = 0.001^2 x (1 + 16 + 36 + 16 + 1) = 7e-5,  sigma^2 = 7e-5 / (5 - 4) = 7e-5.

X'X (columns 1, Mkt-RF, SMB, HML): 5 on the intercept, 0.0014 on SMB, and the
Mkt-RF/HML block [[0.001, -0.0002], [-0.0002, 0.0002]] (everything else 0),
whose inverse is [[1250, 1250], [1250, 6250]]. Event day: Mkt-RF = SMB =
HML = 0.01, excess return 0.025. Expected excess 0.001 + 0.012 + 0.005 -
0.003 = 0.015, so AR = 0.010, and

    x*' (X'X)^-1 x* = 1/5 + 0.0001 / 0.0014 + 0.0001 x (1250 + 2 x 1250 + 6250) = 0.2 + 1/14 + 1
    Var(CAR) = 7e-5 x (1 + 1.2714...) = 1.59e-4.

Market-adjusted model: R = [0.01, -0.02, 0.005], Rm = [0.005, -0.01, 0],
so AR = [0.005, -0.01, 0.005], sigma^2 = (25 + 100 + 25)e-6 / 3 = 5e-5 (no
parameters estimated). Event days R = [0.012, 0.0], Rm = [0.002, 0.002]:
AR = [0.01, -0.002], CAR = 0.008, Var = 2 x 5e-5 = 1e-4, se = 0.01, t = 0.8.
"""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from tariffstudy import eventstudy, events, extract, synthetic, warehouse

T = np.arange(-2, 3)
MKT_RF = 0.01 * T
SMB = 0.01 * (T ** 2 - 2)
HML = 0.01 * np.array([0, 1, 0, -1, 0])
RF = 0.0001
EXCESS = np.array([-0.012, -0.023, -0.003, 0.007, 0.036])
SHORT = eventstudy.Windows(est_start=-6, est_end=-2, event_start=0, event_end=0, min_est_obs=5)


def _ff3_panel() -> pd.DataFrame:
    rel = np.array([-6, -5, -4, -3, -2, 0])
    mkt_rf = np.append(MKT_RF, 0.01)
    smb = np.append(SMB, 0.01)
    hml = np.append(HML, 0.01)
    ex = np.append(EXCESS, 0.025)
    return pd.DataFrame({"event_id": "X", "industry": "A", "date": pd.bdate_range("2020-01-01", periods=6),
                         "rel_day": rel, "ret": ex + RF, "mkt": mkt_rf + RF, "rf": RF, "mkt_rf": mkt_rf,
                         "smb": smb, "hml": hml})


def test_ff3_excess_returns_follow_from_the_stated_coefficients():
    e = 0.001 * np.array([1, -4, 6, -4, 1])
    assert EXCESS == pytest.approx(0.001 + 1.2 * MKT_RF + 0.5 * SMB - 0.3 * HML + e)
    x = np.column_stack([np.ones(5), T, T ** 2, HML])
    assert x.T @ e == pytest.approx(np.zeros(4), abs=1e-15)


def test_ff3_alpha_betas_and_variance_by_hand():
    fit = eventstudy.fit_linear(EXCESS, np.column_stack([np.ones(5), MKT_RF, SMB, HML]))
    assert fit.coef == pytest.approx([0.001, 1.2, 0.5, -0.3], abs=1e-12)
    assert fit.sigma2 == pytest.approx(7e-5)
    assert fit.xtx_inv[np.ix_([1, 3], [1, 3])] == pytest.approx(np.array([[1250, 1250], [1250, 6250]]))
    row = eventstudy.run(_ff3_panel(), SHORT, model="ff3").iloc[0]
    assert (row.alpha, row.beta, row.beta_smb, row.beta_hml) == pytest.approx((0.001, 1.2, 0.5, -0.3), abs=1e-12)
    assert row.sigma == pytest.approx(np.sqrt(7e-5))
    assert row.car == pytest.approx(0.010, abs=1e-12)
    assert row.se ** 2 == pytest.approx(7e-5 * (1 + 0.2 + 1 / 14 + 1))
    assert row.se ** 2 == pytest.approx(1.59e-4)
    assert row.n_est == 5


def test_ff3_matches_statsmodels_ols_on_the_hand_example():
    x = sm.add_constant(np.column_stack([MKT_RF, SMB, HML]))
    res = sm.OLS(EXCESS, x).fit()
    row = eventstudy.run(_ff3_panel(), SHORT, model="ff3").iloc[0]
    assert (row.alpha, row.beta, row.beta_smb, row.beta_hml) == pytest.approx(tuple(res.params), abs=1e-12)
    assert row.sigma ** 2 == pytest.approx(res.scale)
    pred = res.get_prediction(np.array([[1, 0.01, 0.01, 0.01]]))
    # a one-day CAR's variance is the prediction variance of a new observation
    assert row.se == pytest.approx(float(pred.se_obs[0]))


def test_ff3_matches_statsmodels_on_a_synthetic_panel_and_recovers_the_loadings():
    p = synthetic.factor_panel(n_industries=3, sigma=0.002, seed=4)
    w = eventstudy.Windows()
    got = eventstudy.run(p, w, model="ff3").set_index("industry")
    for k, (ind, g) in enumerate(p.groupby("industry")):
        est = g[(g.rel_day >= w.est_start) & (g.rel_day <= w.est_end)]
        res = sm.OLS((est.ret - est.rf).to_numpy(),
                     sm.add_constant(est[["mkt_rf", "smb", "hml"]].to_numpy())).fit()
        r = got.loc[ind]
        np.testing.assert_allclose([r.alpha, r.beta, r.beta_smb, r.beta_hml], res.params, atol=1e-12)
        assert r.sigma ** 2 == pytest.approx(res.scale, rel=1e-10)
        a, b, s, h = synthetic.FF3_LOADINGS
        np.testing.assert_allclose([r.beta, r.beta_smb, r.beta_hml], [b + 0.1 * k, s + 0.1 * k, h + 0.1 * k],
                                   atol=0.05)


def test_market_adjusted_by_hand():
    p = pd.DataFrame({"event_id": "X", "industry": "A", "rel_day": [-5, -4, -3, 0, 1],
                      "ret": [0.01, -0.02, 0.005, 0.012, 0.0], "mkt": [0.005, -0.01, 0.0, 0.002, 0.002]})
    w = eventstudy.Windows(est_start=-5, est_end=-3, event_start=0, event_end=1, min_est_obs=3)
    row = eventstudy.run(p, w, model="market_adjusted").iloc[0]
    assert (row.alpha, row.beta) == (0.0, 1.0)
    assert row.sigma ** 2 == pytest.approx(5e-5)
    assert row.car == pytest.approx(0.008)
    assert row.se == pytest.approx(0.01)
    assert row.t == pytest.approx(0.8)
    ar = eventstudy.abnormal_returns(p, w, "market_adjusted")
    assert list(ar.part) == ["est"] * 3 + ["event"] * 2
    assert ar.ar.to_numpy() == pytest.approx([0.005, -0.01, 0.005, 0.01, -0.002])


def test_general_fit_reproduces_the_market_model():
    rm, ri = [-1, 0, 1, 2, 3], [-1, 1, 2, 4, 4]
    old = eventstudy.fit_market_model(ri, rm)
    new = eventstudy.fit_linear(np.array(ri, float), np.column_stack([np.ones(5), rm]))
    assert new.coef == pytest.approx([old.alpha, old.beta])
    assert new.sigma2 == pytest.approx(old.sigma2)


def test_unknown_model_and_missing_factors_are_refused():
    p = synthetic.panel(n_industries=1)
    with pytest.raises(ValueError, match="unknown model"):
        eventstudy.run(p, model="capm2")
    with pytest.raises(ValueError, match="add_factors"):
        eventstudy.run(p, model="ff3")


@pytest.fixture(scope="module")
def real_panel():
    ind, fac, _ = extract.load_returns(prefer_full=False)
    con = warehouse.connect(ind, fac, events.load(), lo=-250, hi=1)
    return eventstudy.add_factors(warehouse.event_panel(con), fac), fac


def test_add_factors_joins_the_french_factor_columns_by_date(real_panel):
    panel, fac = real_panel
    row = panel.iloc[1234]
    f = fac.loc[row.date]
    assert (row.rf, row.mkt_rf, row.smb, row.hml) == (f["RF"], f["Mkt-RF"], f["SMB"], f["HML"])
    assert row.mkt == pytest.approx(f["Mkt-RF"] + f["RF"])


def test_ff3_on_the_committed_extract_matches_statsmodels(real_panel):
    panel, _ = real_panel
    w = eventstudy.Windows()
    got = eventstudy.run(panel, w, model="ff3").set_index(["event_id", "industry"])
    assert len(got) == 588
    for key in [("E01", "Agric"), ("E11", "Clths"), ("E12", "Autos")]:
        g = panel[(panel.event_id == key[0]) & (panel.industry == key[1])]
        est = g[(g.rel_day >= w.est_start) & (g.rel_day <= w.est_end)]
        win = g[(g.rel_day >= w.event_start) & (g.rel_day <= w.event_end)]
        x = sm.add_constant(est[["mkt_rf", "smb", "hml"]].to_numpy())
        res = sm.OLS((est.ret - est.rf).to_numpy(), x).fit()
        r = got.loc[key]
        np.testing.assert_allclose([r.alpha, r.beta, r.beta_smb, r.beta_hml], res.params, atol=1e-12)
        xs = sm.add_constant(win[["mkt_rf", "smb", "hml"]].to_numpy(), has_constant="add")
        car = float(((win.ret - win.rf).to_numpy() - xs @ res.params).sum())
        ones = np.ones(len(win))
        var = res.scale * len(win) + ones @ xs @ res.cov_params() @ xs.T @ ones
        assert r.car == pytest.approx(car, abs=1e-12)
        assert r.se == pytest.approx(np.sqrt(var), rel=1e-10)


def test_three_models_differ_but_cover_the_same_pairs(real_panel):
    panel, _ = real_panel
    runs = {m: eventstudy.run(panel, model=m).set_index(["event_id", "industry"]) for m in eventstudy.MODELS}
    assert all(list(r.index) == list(runs["market"].index) for r in runs.values())
    adj = runs["market_adjusted"]
    win = panel[panel.rel_day.between(0, 1)]
    by_hand = (win.ret - win.mkt).groupby([win.event_id, win.industry]).sum()
    np.testing.assert_allclose(adj.car, by_hand.loc[adj.index], atol=1e-15)
    assert (runs["market"].car - runs["ff3"].car).abs().max() > 1e-4
    assert (runs["market"].car - adj.car).abs().max() > 1e-4
