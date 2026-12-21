"""Pooled significance test that allows for correlation between industries.

The report used to count industries whose own 95% interval excludes zero
(for example 56 of 588 industry-events) and compare that with the 5% you
would expect by chance. That comparison treats the 49 industries on one day
as 49 independent draws. They are not: industries share sector and
market-wide news the market model does not remove, so on a given day their
abnormal returns move together, and both the count and a plain average of
CARs look more significant than they are.

This module tests the average abnormal return of a group of industries with
two standard tools:

1. Standardized CARs. Each industry's CAR is divided by its own standard
   error (the one from eventstudy, which includes the error in alpha and
   beta): SCAR_i = CAR_i / se_i. A volatile industry then counts as much as
   a quiet one.

2. Boehmer, Musumeci and Poulsen (1991), BMP. With n standardized CARs,

       t_BMP = mean(SCAR) / (sd(SCAR) / sqrt(n)),   sd with n - 1 in the denominator.

   Using the cross-sectional spread of the SCARs on the event day, not the
   estimation-window variance, keeps the test honest if news makes returns
   more volatile on the event day (event-induced variance).

3. Kolari and Pynnonen (2010), KP. If every pair of industries has
   correlation r in their abnormal returns, the variance of the average
   SCAR is (1 + (n - 1) r) / n times the single-industry variance instead of
   1 / n, and the cross-sectional variance is pulled down by (1 - r). The
   adjusted statistic is

       t_KP = t_BMP * sqrt((1 - r) / (1 + (n - 1) r)).

   r is the average pairwise correlation of the market-model residuals over
   the estimation window (days -250 to -30), taken over the industries in the
   test. On the committed extract it is about 0.02 to 0.04 for the 2018-2019
   events and about 0.13 for the 2025 events; with 49 industries and r = 0.13
   the factor is about 0.35, so a t of 3 shrinks to about 1.

Pooled over events, the SCARs of all industry-events are put in one list.
De-escalations (E07, E12) are multiplied by -1 first, so the pooled average
reads as "reaction to more tariffs". Industries on different dates are
treated as uncorrelated and industries on the same date as correlated with
that event's r, so the average correlation over all N (N - 1) pairs is

    r_pooled = sum_e n_e (n_e - 1) r_e / (N (N - 1)),

and the same KP formula applies with N and r_pooled.

p-values are two-sided from a t distribution with n - 1 degrees of freedom.
Each row also has a 95% interval for the average standardized CAR that uses
the same adjusted standard error, so it excludes zero exactly when the KP
test rejects at 5%:

    se_KP = sd(SCAR) / sqrt(n) / sqrt((1 - r) / (1 + (n - 1) r))
    interval = mean(SCAR) -/+ t(0.975, n - 1) * se_KP

It is in standard errors, not percent: +1 means the average industry moved
by one of its own standard errors.
The naive count test, kept for comparison, is the chance of at least k
significant industries out of n if each were an independent 5% coin flip
(binomial). Every value here is an estimate.

References: Boehmer, E., Musumeci, J. and Poulsen, A. (1991), Journal of
Financial Economics 30, 253-272. Kolari, J. and Pynnonen, S. (2010), Review of
Financial Studies 23, 3996-4025.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import eventstudy
from .events import Event

ALPHA = 0.05
GROUPS = ("all", "high", "low")


def bmp(scar: np.ndarray) -> dict:
    """Boehmer-Musumeci-Poulsen test on standardized CARs: n, mean, sd, t, p."""
    s = np.asarray(scar, dtype=float)
    n = len(s)
    if n < 2:
        raise ValueError("need at least 2 standardized CARs")
    mean = float(s.mean())
    sd = float(s.std(ddof=1))
    if sd == 0:
        raise ValueError("standardized CARs are all equal")
    t = mean / (sd / np.sqrt(n))
    return {"n": n, "mean_scar": mean, "sd_scar": sd, "t_bmp": float(t), "p_bmp": two_sided_p(t, n - 1)}


def kp_factor(n: int, rbar: float) -> float:
    """Kolari-Pynnonen factor sqrt((1 - r) / (1 + (n - 1) r)) for n tests with average correlation r."""
    den = 1 + (n - 1) * rbar
    if den <= 0 or rbar >= 1:
        raise ValueError(f"average correlation {rbar} is outside the range possible for {n} series")
    return float(np.sqrt((1 - rbar) / den))


def kp_interval(mean_scar: float, sd_scar: float, n: int, factor: float,
                level: float = 1 - ALPHA) -> tuple[float, float]:
    """Interval for the average standardized CAR with the KP-adjusted standard error."""
    se = sd_scar / np.sqrt(n) / factor
    half = float(stats.t.ppf(0.5 + level / 2, n - 1)) * se
    return mean_scar - half, mean_scar + half


def two_sided_p(t: float, df: int) -> float:
    return float(2 * stats.t.sf(abs(t), df))


def mean_correlation(resid: np.ndarray) -> float:
    """Average off-diagonal correlation of the columns of a days x industries residual matrix."""
    e = np.asarray(resid, dtype=float)
    n = e.shape[1]
    if n < 2:
        raise ValueError("need at least 2 industries")
    c = np.corrcoef(e, rowvar=False)
    return float((c.sum() - np.trace(c)) / (n * (n - 1)))


def block_correlation(sizes: list[int], rbars: list[float]) -> float:
    """Average correlation over all pairs when only pairs inside the same block (event) are correlated."""
    sizes = np.asarray(sizes, dtype=float)
    rbars = np.asarray(rbars, dtype=float)
    big = sizes.sum()
    return float((sizes * (sizes - 1) * rbars).sum() / (big * (big - 1)))


def count_p(k: int, n: int, alpha: float = ALPHA) -> float:
    """P(at least k of n independent 5% tests reject): the naive count test."""
    return float(stats.binom.sf(k - 1, n, alpha))


def residuals(panel: pd.DataFrame, windows: eventstudy.Windows = eventstudy.Windows(),
              model: str = "market") -> pd.DataFrame:
    """Normal-return-model residuals over the estimation window: event_id, industry, rel_day, resid.

    Same model and skip rules as eventstudy.run, so the industries match its CAR table.
    """
    ar = eventstudy.abnormal_returns(panel, windows, model)
    est = ar[ar.part == "est"]
    return est[["event_id", "industry", "rel_day"]].assign(resid=est.ar.to_numpy()).reset_index(drop=True)


def wide_cars(ret_est: np.ndarray, mkt_est: np.ndarray, ret_win: np.ndarray,
              mkt_win: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(CAR, standard error, estimation residuals) for every column of a days x industries matrix.

    The same market model and variance formula as eventstudy, solved for all
    industries at once (they share one market series). Used by the benchmark.
    """
    x = np.column_stack([np.ones(len(mkt_est)), mkt_est])
    xtx_inv = np.linalg.inv(x.T @ x)
    coef = xtx_inv @ x.T @ ret_est
    resid = ret_est - x @ coef
    sigma2 = (resid ** 2).sum(axis=0) / (len(mkt_est) - 2)
    xs = np.column_stack([np.ones(len(mkt_win)), mkt_win])
    ones = np.ones(len(mkt_win))
    var = sigma2 * (len(mkt_win) + ones @ xs @ xtx_inv @ xs.T @ ones)
    car = (ret_win - xs @ coef).sum(axis=0)
    return car, np.sqrt(var), resid


def event_correlation(resid: pd.DataFrame, event_id: str, industries: list[str]) -> float:
    """Average pairwise residual correlation among `industries` for one event (common days only)."""
    r = resid[(resid.event_id == event_id) & resid.industry.isin(industries)]
    wide = r.pivot(index="rel_day", columns="industry", values="resid").dropna()
    return mean_correlation(wide.to_numpy())


def _row(event_id: str, group: str, signed: bool, scar: np.ndarray, car: np.ndarray,
         n_sig: int, rbar: float) -> dict:
    b = bmp(scar)
    f = kp_factor(b["n"], rbar)
    t_kp = b["t_bmp"] * f
    lo, hi = kp_interval(b["mean_scar"], b["sd_scar"], b["n"], f)
    return {"event_id": event_id, "group": group, "signed": signed, "n": b["n"],
            "mean_car": float(np.mean(car)), "mean_scar": b["mean_scar"], "sd_scar": b["sd_scar"],
            "t_bmp": b["t_bmp"], "p_bmp": b["p_bmp"], "rbar": rbar, "kp_factor": f,
            "t_kp": t_kp, "p_kp": two_sided_p(t_kp, b["n"] - 1), "scar_ci_low": lo, "scar_ci_high": hi,
            "n_sig": n_sig, "count_p": count_p(n_sig, b["n"])}


def table(cars: pd.DataFrame, resid: pd.DataFrame, evs: list[Event],
          groups: pd.DataFrame | None = None) -> pd.DataFrame:
    """BMP and KP-adjusted tests per event and pooled, for all industries and the exposure thirds.

    `cars` is eventstudy.run output (car, se, ci_low, ci_high), `resid` comes
    from `residuals`, `groups` from spread.terciles (optional: without it only
    the all-industries rows are built). Per-event rows are unsigned; pooled
    rows flip de-escalations so a negative value means "fell on more tariffs".
    """
    sign = {e.event_id: (-1.0 if e.direction == "de-escalation" else 1.0) for e in evs}
    c = cars[cars.event_id.isin(sign)].copy()
    c["scar"] = c.car / c.se
    c["sig"] = (c.ci_low > 0) | (c.ci_high < 0)
    sets = {"all": c}
    if groups is not None:
        for g in ("high", "low"):
            keep = groups[groups.group == g][["event_id", "industry"]]
            sets[g] = c.merge(keep, on=["event_id", "industry"], how="inner")
    rows = []
    for gname in [g for g in GROUPS if g in sets]:
        d = sets[gname]
        sizes, rbars, scars, carv, nsig = [], [], [], [], 0
        for eid, g in d.groupby("event_id", sort=True):
            if len(g) < 3:
                continue
            r = event_correlation(resid, eid, list(g.industry))
            rows.append(_row(eid, gname, False, g.scar.to_numpy(), g.car.to_numpy(),
                             int(g.sig.sum()), r))
            sizes.append(len(g))
            rbars.append(r)
            scars.append(g.scar.to_numpy() * sign[eid])
            carv.append(g.car.to_numpy() * sign[eid])
            nsig += int(g.sig.sum())
        if sizes:
            rows.append(_row("pooled", gname, True, np.concatenate(scars), np.concatenate(carv), nsig,
                             block_correlation(sizes, rbars)))
    return pd.DataFrame(rows)


def summary_line(row: pd.Series | dict, window: str) -> str:
    r = dict(row)
    who = ("pooled over all events, de-escalations flipped" if r["event_id"] == "pooled"
           else f"for {r['event_id']}")
    what = {"all": "all industries", "high": "the most exposed third",
            "low": "the least exposed third"}[r["group"]]

    def p(x: float) -> str:
        return "< 0.001" if x < 0.001 else f"{x:.3f}"

    unit = "industry-events" if r["event_id"] == "pooled" else "industries"
    return (f"Average CAR of {what} over days {window} {who}: {r['mean_car'] * 100:+.2f}% "
            f"({int(r['n'])} {unit}); BMP t {r['t_bmp']:+.2f} (p {p(r['p_bmp'])}); "
            f"average residual correlation {r['rbar']:.3f}, so the Kolari-Pynnonen t is "
            f"{r['t_kp']:+.2f} (p {p(r['p_kp'])}); {int(r['n_sig'])} individually significant, "
            f"which the independent count test would put at p {p(r['count_p'])}.")
