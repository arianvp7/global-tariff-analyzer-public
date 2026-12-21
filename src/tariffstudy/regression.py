"""Cross-sectional regression of industry CAR on trade exposure.

The tercile spread (spread.py) throws away the middle third and the ordering
inside each third. A regression uses every industry with a score and gives a
slope with a standard error:

* Per event:  CAR_i = a + b * exposure_i + e_i over the industries with a
  score (29 for most events). Standard errors are HC1: White's
  heteroskedasticity-robust errors scaled by n / (n - 2), because a volatile
  industry such as Steel has a noisier CAR than a quiet one such as Food.
* Pooled:     CAR_ie = a_e + b * exposure_ie + e_ie over all events, with one
  intercept a_e per event (event fixed effects), so b only compares
  industries on the same day and an event where the whole market moved does
  not drive the slope. The headline errors are clustered by day-0 date: all
  industries on one date share the same news, so their errors are not
  independent. HC1 errors, which ignore that, are reported next to them.
  With 12 dates the cluster-robust error rests on 12 groups; inference uses a
  t distribution with (dates - 1) degrees of freedom.

Exposure is a share between 0 and 1 and CAR a decimal return, so b is the
change in CAR for exposure going from 0% to 100%. The report shows b / 10,
the change in CAR per 10 percentage points of exposure. Every slope is an
estimate. Industries without trade data have no score and are left out.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

from .spread import DEFAULT_MEASURE

PER_POINTS = 0.10  # report the slope per 10 percentage points of exposure


def _merge(cars: pd.DataFrame, scores: pd.DataFrame, measure: str) -> pd.DataFrame:
    s = scores[["event_id", "industry", measure]].dropna(subset=[measure])
    m = cars[["event_id", "industry", "car"]].merge(s, on=["event_id", "industry"], how="inner")
    return m.rename(columns={measure: "exposure"}).sort_values(["event_id", "industry"],
                                                              ignore_index=True)


def _row(event_id: str, fit, n: int, se_hc1: float, extra: dict | None = None) -> dict:
    lo, hi = fit.conf_int(alpha=0.05)[1]
    r = {
        "event_id": event_id,
        "n_obs": n,
        "slope": float(fit.params[1]),
        "se": float(fit.bse[1]),
        "t": float(fit.tvalues[1]),
        "p": float(fit.pvalues[1]),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "se_hc1": float(se_hc1),
        "r2": float(fit.rsquared),
    }
    r.update(extra or {})
    return r


def fit_event(car: np.ndarray, exposure: np.ndarray):
    """OLS of CAR on a constant and exposure with HC1 errors and t inference."""
    X = sm.add_constant(np.asarray(exposure, dtype=float), has_constant="add")
    return sm.OLS(np.asarray(car, dtype=float), X).fit(cov_type="HC1", use_t=True)


def per_event(cars: pd.DataFrame, scores: pd.DataFrame,
              measure: str = DEFAULT_MEASURE) -> pd.DataFrame:
    """One row per event: slope of CAR on exposure, HC1 standard error, t, p, 95% interval."""
    m = _merge(cars, scores, measure)
    rows = []
    for event_id, g in m.groupby("event_id", sort=True):
        if len(g) < 3:
            raise ValueError(f"{event_id}: need at least 3 scored industries, have {len(g)}")
        fit = fit_event(g.car.to_numpy(), g.exposure.to_numpy())
        rows.append(_row(event_id, fit, len(g), fit.bse[1], {"se_type": "HC1"}))
    return pd.DataFrame(rows)


def fit_pooled(m: pd.DataFrame, clusters: np.ndarray):
    """OLS of CAR on exposure and one dummy per event, clustered by `clusters`.

    Returns (cluster-robust fit, HC1 fit). Column 1 of the design is exposure.
    """
    dummies = pd.get_dummies(m.event_id, dtype=float)
    X = np.column_stack([np.ones(len(m)),  # constant = first event's level
                         m.exposure.to_numpy(dtype=float),
                         dummies.iloc[:, 1:].to_numpy()])
    model = sm.OLS(m.car.to_numpy(dtype=float), X)
    _, groups = np.unique(np.asarray(clusters).astype(str), return_inverse=True)
    clustered = model.fit(cov_type="cluster", cov_kwds={"groups": groups}, use_t=True)
    hc1 = model.fit(cov_type="HC1", use_t=True)
    return clustered, hc1


def pooled(cars: pd.DataFrame, scores: pd.DataFrame, measure: str = DEFAULT_MEASURE,
           dates: dict | pd.Series | None = None) -> dict:
    """Pooled slope with event fixed effects, errors clustered by day-0 date.

    `dates` maps event_id to its day-0 date. Without it each event is its own
    cluster (the same thing when no two events share a day 0).
    """
    m = _merge(cars, scores, measure)
    if m.event_id.nunique() < 2:
        raise ValueError("need at least 2 events to pool")
    ids = m.event_id
    clusters = ids.map(dict(dates)) if dates is not None else ids
    if clusters.isna().any():
        raise ValueError("no day-0 date for some events")
    clustered, hc1 = fit_pooled(m, clusters.to_numpy())
    n_clusters = int(pd.Series(clusters).nunique())
    return _row("pooled", clustered, len(m), hc1.bse[1],
                {"se_type": f"clustered by date ({n_clusters})", "n_events": int(ids.nunique()),
                 "n_clusters": n_clusters, "t_hc1": float(hc1.tvalues[1])})


def table(cars: pd.DataFrame, scores: pd.DataFrame, measure: str = DEFAULT_MEASURE,
          dates: dict | pd.Series | None = None) -> pd.DataFrame:
    """Per-event rows plus a pooled row for one exposure measure."""
    ev = per_event(cars, scores, measure)
    out = pd.concat([ev, pd.DataFrame([pooled(cars, scores, measure, dates)])], ignore_index=True)
    out.insert(1, "measure", measure)
    for c in ("n_obs", "n_events", "n_clusters"):
        out[c] = out[c].astype("Int64")
    return out


def fmt_p(p: float) -> str:
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def summary_line(row: pd.Series | dict, window: str) -> str:
    """One plain sentence about a slope per 10 points of exposure and its interval."""
    r = dict(row)
    k = PER_POINTS * 100
    sig = r["ci_low"] > 0 or r["ci_high"] < 0
    who = ("pooled over all events with event fixed effects, errors clustered by date"
           if r["event_id"] == "pooled" else f"for {r['event_id']}, HC1 errors")
    return (f"Slope of CAR over days {window} on exposure, {who}: "
            f"{r['slope'] * PER_POINTS * 100:+.2f}% per {k:.0f} points of exposure "
            f"(95% interval {r['ci_low'] * PER_POINTS * 100:+.2f}% to "
            f"{r['ci_high'] * PER_POINTS * 100:+.2f}%, {fmt_p(r['p'])}); "
            + ("the interval excludes zero." if sig else "the interval includes zero, so no clear slope."))
