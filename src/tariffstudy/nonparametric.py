"""Nonparametric tests per event and window: the Corrado rank test and the generalized sign test.

The parametric tests (eventstudy's t per industry, pooled.py's BMP and
Kolari-Pynnonen t across industries) compare a CAR with a standard error and
read the result off a normal or t distribution. Daily returns are fat-tailed:
a few very large days make the standard error and the normal tail
probabilities unreliable. These two tests use only the order and the sign of
the abnormal returns, measured against each industry's own estimation window,
so they need no assumption about the shape of the distribution.

1. Corrado (1989) rank test, with the multi-day window form of Cowan (1992)
   and the standardized ranks of Corrado and Zivney (1992). For each industry
   i, the T_i abnormal returns of the estimation window (days -250 to -30)
   and the event window together are ranked from 1 (lowest) to T_i, ties
   sharing the average rank, and scaled to

       U_it = rank_it / (T_i + 1) - 1/2,

   which has mean zero if no day is special. Ubar_t is the average of U_it
   over the industries on day t, and

       S_U = sqrt( (1/T) sum over all T days of Ubar_t^2 )
       rank t = sum over the L event days of Ubar_t / (sqrt(L) * S_U).

   Because S_U is taken from the day-by-day average across industries, it
   already includes the correlation between industries on the same day.
   Under no effect rank t is approximately standard normal. With every T_i
   equal this is Corrado's K_it - (T + 1)/2 divided by T + 1, and the factor
   cancels.

2. Cowan (1992) generalized sign test. p_hat is the share of positive
   abnormal returns in the estimation window, averaged over industries,

       p_hat = (1/N) sum_i (1/T_i) sum_t [AR_it > 0],

   so an industry whose residuals are skewed does not bias the test the way a
   fixed 50% would. With w of the N industries having a positive CAR over the
   event window,

       Z = (w - N p_hat) / sqrt(N p_hat (1 - p_hat)),

   approximately standard normal under no effect.

Pooled over events, de-escalations (E07, E12) are multiplied by -1 first, as
in pooled.py, so a negative value reads as "fell on more tariffs". The rank
t's of the events are combined as sum of signed t_e / sqrt(E) (the events'
windows are months apart, so their rank t's are treated as independent), and
the sign test adds w, N p_hat and N p_hat (1 - p_hat) over events.

`table` puts the parametric BMP and Kolari-Pynnonen t (pooled.py) next to the
rank and sign statistics, per event and pooled, for every normal-return model
(eventstudy.MODELS) and every robustness window. p-values are two-sided from
the standard normal. Every value is an estimate.

References: Corrado, C. (1989), Journal of Financial Economics 23, 385-395.
Cowan, A. (1992), Review of Quantitative Finance and Accounting 2, 343-358.
Corrado, C. and Zivney, T. (1992), Journal of Financial and Quantitative
Analysis 27, 465-478.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import eventstudy, pooled
from .events import Event


def normal_p(z: float) -> float:
    return float(2 * stats.norm.sf(abs(z)))


def standardized_ranks(ar: np.ndarray) -> np.ndarray:
    """U = rank / (T_i + 1) - 1/2 down each column of a days x industries matrix (NaN stays NaN)."""
    a = np.asarray(ar, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    u = np.full(a.shape, np.nan)
    for j in range(a.shape[1]):
        ok = ~np.isnan(a[:, j])
        u[ok, j] = stats.rankdata(a[ok, j]) / (ok.sum() + 1) - 0.5
    return u


def rank_test(ar_est: np.ndarray, ar_event: np.ndarray) -> dict:
    """Corrado rank test for one event: estimation-window and event-window ARs, days x industries."""
    est = np.asarray(ar_est, dtype=float).reshape(len(ar_est), -1)
    win = np.asarray(ar_event, dtype=float).reshape(len(ar_event), -1)
    if est.shape[1] != win.shape[1]:
        raise ValueError("estimation and event ARs must have the same industries")
    u = standardized_ranks(np.vstack([est, win]))
    ubar = np.nanmean(u, axis=1)
    s_u = float(np.sqrt(np.mean(ubar ** 2)))
    if s_u == 0:
        raise ValueError("rank series has no variation")
    days = len(win)
    t = float(ubar[-days:].sum() / (np.sqrt(days) * s_u))
    return {"rank_t": t, "rank_p": normal_p(t), "s_u": s_u, "days": days, "t_days": len(ubar)}


def sign_test(ar_est: np.ndarray, car: np.ndarray) -> dict:
    """Generalized sign test: estimation ARs (days x industries) and each industry's event CAR."""
    est = np.asarray(ar_est, dtype=float).reshape(len(ar_est), -1)
    car = np.asarray(car, dtype=float).ravel()
    if est.shape[1] != len(car):
        raise ValueError("one CAR per industry")
    ok = ~np.isnan(est)
    p_hat = float(np.mean((np.where(ok, est, 0) > 0).sum(axis=0) / ok.sum(axis=0)))
    n = len(car)
    w = int((car > 0).sum())
    if not 0 < p_hat < 1:
        raise ValueError("estimation-window share of positive ARs must be strictly between 0 and 1")
    z = float((w - n * p_hat) / np.sqrt(n * p_hat * (1 - p_hat)))
    return {"n": n, "n_positive": w, "p_hat": p_hat, "sign_z": z, "sign_p": normal_p(z)}


def _wide(ar: pd.DataFrame, part: str) -> pd.DataFrame:
    return ar[ar.part == part].pivot(index="rel_day", columns="industry", values="ar")


def event_tests(ar: pd.DataFrame, sign: float = 1.0) -> dict:
    """Rank and sign tests for one event's abnormal returns (eventstudy.abnormal_returns rows).

    sign = -1 flips every AR first (de-escalations in the pooled rows).
    """
    est, win = _wide(ar, "est") * sign, _wide(ar, "event") * sign
    win = win[est.columns]
    r = rank_test(est.to_numpy(), win.to_numpy())
    g = sign_test(est.to_numpy(), win.sum(axis=0).to_numpy())
    return {**g, "rank_t": r["rank_t"], "rank_p": r["rank_p"]}


def tests_for(cars: pd.DataFrame, ar: pd.DataFrame, evs: list[Event]) -> pd.DataFrame:
    """Per event and pooled: parametric BMP and KP t (pooled.table, all industries) beside rank and sign."""
    resid = ar[ar.part == "est"].rename(columns={"ar": "resid"})
    par = pooled.table(cars, resid, evs)
    par = par[par.group == "all"].set_index("event_id")
    flip = {e.event_id: (-1.0 if e.direction == "de-escalation" else 1.0) for e in evs}
    rows, ranks, w, mean_w, var_w, n_all = [], [], 0, 0.0, 0.0, 0
    for eid, g in ar[ar.event_id.isin(flip)].groupby("event_id", sort=True):
        if eid not in par.index:
            continue
        rows.append({"event_id": eid, "signed": False, **event_tests(g)})
        s = event_tests(g, flip[eid])
        ranks.append(s["rank_t"])
        w += s["n_positive"]
        mean_w += s["n"] * s["p_hat"]
        var_w += s["n"] * s["p_hat"] * (1 - s["p_hat"])
        n_all += s["n"]
    if rows:
        z_rank = float(np.sum(ranks) / np.sqrt(len(ranks)))
        z_sign = float((w - mean_w) / np.sqrt(var_w))
        rows.append({"event_id": "pooled", "signed": True, "n": n_all, "n_positive": w, "p_hat": mean_w / n_all,
                     "sign_z": z_sign, "sign_p": normal_p(z_sign), "rank_t": z_rank, "rank_p": normal_p(z_rank)})
    out = pd.DataFrame(rows).set_index("event_id")
    for c in ("mean_car", "t_bmp", "p_bmp", "t_kp", "p_kp"):
        out[c] = par.loc[out.index, c]
    return out.reset_index()


COLUMNS = ["model", "window", "event_id", "signed", "n", "mean_car", "t_bmp", "p_bmp", "t_kp", "p_kp",
           "rank_t", "rank_p", "n_positive", "p_hat", "sign_z", "sign_p"]


def table(panel: pd.DataFrame, evs: list[Event], windows: list[eventstudy.Windows],
          models: tuple[str, ...] = eventstudy.MODELS,
          cars: dict[tuple[str, str], pd.DataFrame] | None = None) -> pd.DataFrame:
    """One row per model, window and event, plus a pooled row per model and window.

    `panel` needs the factor columns for ff3 (eventstudy.add_factors).
    `cars` may hold eventstudy.run output already computed, keyed by (model, window label).
    """
    parts = []
    for model in models:
        for w in windows:
            c = (cars or {}).get((model, w.label))
            if c is None:
                c = eventstudy.run(panel, w, model)
            t = tests_for(c, eventstudy.abnormal_returns(panel, w, model), evs)
            parts.append(t.assign(model=model, window=w.label))
    return pd.concat(parts, ignore_index=True)[COLUMNS]


def summary_line(row: pd.Series | dict) -> str:
    r = dict(row)

    def p(x: float) -> str:
        return "< 0.001" if x < 0.001 else f"{x:.3f}"

    who = ("pooled over all events, de-escalations flipped" if r["event_id"] == "pooled"
           else f"for {r['event_id']}")
    return (f"{eventstudy.MODEL_LABELS[r['model']].capitalize()}, days {r['window']}, {who}: parametric BMP t "
            f"{r['t_bmp']:+.2f} (p {p(r['p_bmp'])}), Kolari-Pynnonen t {r['t_kp']:+.2f} (p {p(r['p_kp'])}); "
            f"Corrado rank t {r['rank_t']:+.2f} (p {p(r['rank_p'])}); generalized sign Z {r['sign_z']:+.2f} "
            f"(p {p(r['sign_p'])}), {int(r['n_positive'])} of {int(r['n'])} CARs positive against "
            f"{r['p_hat'] * 100:.1f}% positive ARs in the estimation window.")
