"""Market-model numbers checked against a hand calculation.

Estimation window (5 days):
    R_m = [-1, 0, 1, 2, 3]   R_i = [-1, 1, 2, 4, 4]
    mean R_m = 1, mean R_i = 2
    Sxx = 4+1+0+1+4 = 10, Sxy = 6+1+0+2+4 = 13
    beta = 13/10 = 1.3, alpha = 2 - 1.3*1 = 0.7
    fitted = [-0.6, 0.7, 2.0, 3.3, 4.6]
    residuals = [-0.4, 0.3, 0.0, 0.7, -0.6], SSR = 1.10
    sigma^2 = 1.10 / (5-2) = 0.3666...

Event window (2 days): R_m = [2, -1], R_i = [5, -2]
    AR_1 = 5 - (0.7 + 2.6) = 1.7
    AR_2 = -2 - (0.7 - 1.3) = -1.4
    CAR = 0.3
    h_ts = 1/T + (m_t - 1)(m_s - 1)/Sxx  ->  h11 = 0.3, h22 = 0.6, h12 = 0
    Var(CAR) = sigma^2 * (2 + 0.3 + 0.6 + 0 + 0) = 0.3666.. * 2.9 = 1.06333..
    Var(AR_1) alone = sigma^2 * (1 + 0.3) = 0.47666..
"""

import numpy as np
import pandas as pd
import pytest

from tariffstudy import eventstudy

RM_EST = [-1, 0, 1, 2, 3]
RI_EST = [-1, 1, 2, 4, 4]


def test_alpha_beta_sigma_by_hand():
    m = eventstudy.fit_market_model(RI_EST, RM_EST)
    assert m.alpha == pytest.approx(0.7)
    assert m.beta == pytest.approx(1.3)
    assert m.sigma2 == pytest.approx(1.10 / 3)
    assert m.n == 5


def test_two_day_car_and_variance_by_hand():
    m = eventstudy.fit_market_model(RI_EST, RM_EST)
    ar, car, var = eventstudy.abnormal(m, [5, -2], [2, -1])
    assert ar == pytest.approx([1.7, -1.4])
    assert car == pytest.approx(0.3)
    assert var == pytest.approx(1.10 / 3 * 2.9)


def test_one_day_variance_by_hand():
    m = eventstudy.fit_market_model(RI_EST, RM_EST)
    _, car, var = eventstudy.abnormal(m, [5], [2])
    assert car == pytest.approx(1.7)
    assert var == pytest.approx(1.10 / 3 * 1.3)


def test_windows_must_not_overlap():
    with pytest.raises(ValueError):
        eventstudy.Windows(est_start=-250, est_end=0, event_start=0, event_end=1)
    with pytest.raises(ValueError):
        eventstudy.Windows(est_start=-10, est_end=-30)
    assert eventstudy.Windows().label == "[+0,+1]"


def _panel(est_ri, est_rm, win_ri, win_rm, est_start):
    rel = list(range(est_start, est_start + len(est_ri))) + list(range(0, len(win_ri)))
    return pd.DataFrame(
        {
            "event_id": "E",
            "industry": "X",
            "rel_day": rel,
            "ret": list(est_ri) + list(win_ri),
            "mkt": list(est_rm) + list(win_rm),
        }
    )


def test_run_uses_only_the_estimation_window_for_the_fit():
    w = eventstudy.Windows(est_start=-10, est_end=-6, event_start=0, event_end=1, min_est_obs=5)
    panel = _panel(RI_EST, RM_EST, [5, -2], [2, -1], est_start=-10)
    # A huge return on day -3 sits between the windows and must be ignored.
    panel = pd.concat([panel, pd.DataFrame([{"event_id": "E", "industry": "X", "rel_day": -3,
                                             "ret": 99.0, "mkt": 0.0}])])
    out = eventstudy.run(panel, w)
    row = out.iloc[0]
    assert row.alpha == pytest.approx(0.7) and row.beta == pytest.approx(1.3)
    assert row.car == pytest.approx(0.3)
    assert row.se == pytest.approx(np.sqrt(1.10 / 3 * 2.9))
    assert row.ci_low == pytest.approx(0.3 - 1.959964 * row.se, abs=1e-6)
    assert row.raw_return == pytest.approx(6 * -1 - 1)  # (1+5)(1-2) - 1


def test_run_skips_short_estimation_windows():
    w = eventstudy.Windows(est_start=-10, est_end=-6, min_est_obs=6)
    panel = _panel(RI_EST, RM_EST, [5, -2], [2, -1], est_start=-10)
    assert eventstudy.run(panel, w).empty
