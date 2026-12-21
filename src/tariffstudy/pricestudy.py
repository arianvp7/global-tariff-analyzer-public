"""Price event study on public-domain BLS monthly price indexes (Producer Price Indexes by industry and Import
Price Indexes by country of origin).

Written for the public build as a replacement for the stock-return event study, whose input (Ken French returns)
may not be redistributed. It answers a different, narrower question: did an industry's prices (or the prices of
imports from a partner) move unusually in the months after a tariff announcement, compared with their own recent
trend?

Method, for an index P and an announcement in calendar month m (window of k months, estimation window of n months):

    x_t      = ln(P_t / P_{t-1})                        monthly log change
    est      = x_{m-n} .. x_{m-1}                       the n changes before the announcement month
    actual   = ln(P_{m+k-1} / P_{m-1})                   change from the month before to the end of the window
    expected = k * mean(est)                            the index's own recent drift
    abnormal = actual - expected
    se       = sd(est) * sqrt(k + k**2 / n)             variance of a sum of k new changes plus the error of the mean
    t        = abnormal / se;  95% interval = abnormal +/- t_{0.975, n-1} * se

The se assumes monthly changes are independent with constant variance over the estimation and event windows.
Indexes are not seasonally adjusted, windows of different events can overlap, and an index covers many products,
most not named in a tariff action. Results are historical estimates, not forecasts.

What-if (`sensitivities`, `project`): for each event with a quoted added rate r_e (percentage points), the
abnormal change per tariff point is s_e = abnormal_e / r_e. Over the n_s rated events, a new action of R points
gives the central value R * mean(s) and the 95% prediction range R * (mean(s) +/- t_{0.975, n_s-1} * sd(s) *
sqrt(1 + 1/n_s)). It assumes the next action resembles the past ones and is linear in the rate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd
from scipy import stats


def monthly(df: pd.DataFrame) -> pd.Series:
    """`df` with columns year, month, value -> Series indexed by month Period, sorted, duplicates refused."""
    s = pd.Series(df["value"].astype(float).values,
                  index=pd.PeriodIndex([pd.Period(year=int(y), month=int(m), freq="M")
                                        for y, m in zip(df["year"], df["month"])]))
    if s.index.has_duplicates:
        raise ValueError("duplicate months in price index")
    return s.sort_index()


@dataclass(frozen=True)
class Effect:
    abnormal: float
    actual: float
    expected: float
    se: float
    t: float
    ci_low: float
    ci_high: float
    n_est: int


def effect(index: pd.Series, month: pd.Period, k: int = 3, n: int = 24) -> Effect | None:
    """Abnormal log change of `index` over months `month`..`month`+k-1 (None when data are missing)."""
    if k < 1 or n < 3:
        raise ValueError("need k >= 1 and n >= 3")
    need = pd.period_range(month - n - 1, month + k - 1, freq="M")
    if not set(need) <= set(index.index):
        return None
    lv = index.loc[need].map(math.log)
    x = lv.diff().dropna()
    est = x.loc[month - n:month - 1]
    if len(est) != n:
        return None
    actual = float(lv.loc[month + k - 1] - lv.loc[month - 1])
    mu, sd = float(est.mean()), float(est.std(ddof=1))
    expected = k * mu
    se = sd * math.sqrt(k + k * k / n)
    ab = actual - expected
    q = float(stats.t.ppf(0.975, n - 1))
    return Effect(ab, actual, expected, se, ab / se if se > 0 else float("nan"), ab - q * se, ab + q * se, n)


@dataclass(frozen=True)
class Sensitivity:
    n: int
    mean: float
    sd: float
    multiplier: float      # t_{0.975, n-1} * sqrt(1 + 1/n)
    per_event: tuple[tuple[str, float], ...]


def sensitivities(effects: dict[str, float], rates: dict[str, float]) -> Sensitivity | None:
    """Abnormal change per tariff point over the events present in both mappings (None below 3 events)."""
    pairs = [(e, effects[e] / rates[e]) for e in sorted(rates) if e in effects and rates[e] and
             not math.isnan(effects[e])]
    if len(pairs) < 3:
        return None
    v = pd.Series([p[1] for p in pairs])
    n = len(v)
    mult = float(stats.t.ppf(0.975, n - 1)) * math.sqrt(1 + 1 / n)
    return Sensitivity(n, float(v.mean()), float(v.std(ddof=1)), mult, tuple(pairs))


def project(s: Sensitivity, rate_pp: float) -> tuple[float, float, float]:
    """(low, central, high) abnormal log change for a hypothetical action of `rate_pp` points."""
    c = rate_pp * s.mean
    half = abs(rate_pp) * s.multiplier * s.sd
    return c - half, c, c + half
