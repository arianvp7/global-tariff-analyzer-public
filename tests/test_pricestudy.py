"""Price event study (public BLS data): checked against hand calculations on synthetic indexes."""
import math

import pandas as pd
import pytest
from scipy import stats

from tariffstudy import pricestudy as ps


def _index(changes, start="2016-01", base=100.0):
    """Index whose monthly log changes are `changes` (first value is the base month)."""
    lv = [math.log(base)]
    for c in changes:
        lv.append(lv[-1] + c)
    per = pd.period_range(start, periods=len(lv), freq="M")
    return pd.Series([math.exp(v) for v in lv], index=per)


def test_constant_drift_has_zero_abnormal_change_and_zero_se():
    idx = _index([0.01] * 40)
    e = ps.effect(idx, pd.Period("2018-06", "M"), k=3, n=24)
    assert e.actual == pytest.approx(0.03)
    assert e.expected == pytest.approx(0.03)
    assert e.abnormal == pytest.approx(0.0, abs=1e-12)
    assert e.se == pytest.approx(0.0, abs=1e-12)


def test_jump_after_the_event_by_hand():
    est = [0.01, -0.01] * 12                      # mean 0, sd = sqrt(24/23) * 0.01
    idx = _index([0.0] + est + [0.05, 0.0, 0.0, 0.0])
    month = idx.index[0] + 26                     # first month after the 24 estimation changes and one lead change
    e = ps.effect(idx, month, k=3, n=24)
    sd = 0.01 * math.sqrt(24 / 23)
    se = sd * math.sqrt(3 + 9 / 24)
    assert e.expected == pytest.approx(0.0, abs=1e-12)
    assert e.actual == pytest.approx(0.05)
    assert e.se == pytest.approx(se)
    assert e.t == pytest.approx(0.05 / se)
    q = stats.t.ppf(0.975, 23)
    assert (e.ci_low, e.ci_high) == pytest.approx((0.05 - q * se, 0.05 + q * se))


def test_missing_months_give_none_not_a_guess():
    idx = _index([0.01] * 40).drop(pd.Period("2017-03", "M"))
    assert ps.effect(idx, pd.Period("2018-01", "M")) is None
    assert ps.effect(_index([0.01] * 10), pd.Period("2016-08", "M")) is None


def test_monthly_parses_and_refuses_duplicates():
    df = pd.DataFrame({"year": [2016, 2016], "month": [2, 1], "value": [101.0, 100.0]})
    s = ps.monthly(df)
    assert list(s.index.astype(str)) == ["2016-01", "2016-02"]
    with pytest.raises(ValueError):
        ps.monthly(pd.DataFrame({"year": [2016, 2016], "month": [1, 1], "value": [1.0, 2.0]}))


def test_sensitivity_and_projection_by_hand():
    s = ps.sensitivities({"E1": 0.02, "E2": 0.01, "E3": 0.03, "E9": 0.5}, {"E1": 10, "E2": 10, "E3": 10})
    v = pd.Series([0.002, 0.001, 0.003])
    assert s.n == 3 and s.mean == pytest.approx(v.mean()) and s.sd == pytest.approx(v.std(ddof=1))
    assert s.multiplier == pytest.approx(stats.t.ppf(0.975, 2) * math.sqrt(1 + 1 / 3))
    lo, c, hi = ps.project(s, 20)
    assert c == pytest.approx(20 * v.mean())
    assert hi - c == pytest.approx(c - lo) == pytest.approx(20 * s.multiplier * s.sd)
    assert ps.sensitivities({"E1": 0.01}, {"E1": 10}) is None
