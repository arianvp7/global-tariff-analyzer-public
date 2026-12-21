"""Robustness: alternative event windows, normal-return models, dropping flagged events, leave-one-event-out.

The headline numbers use days 0 to +1 and all 12 events. Two choices behind
that could drive the answer: the window, and which events are in the sample.
This module reruns the two pooled exposure results, the high-minus-low CAR
spread (spread.py) and the CAR-on-exposure slope with event fixed effects and
errors clustered by date (regression.py), under each alternative:

* window   - all events, CAR over [-1,+1], [0,+1] (the baseline), [0,+2]
             and [0,+5]. [-1,+1] adds the day before in case news leaked;
             [0,+2] and [0,+5] give the market more time, but take in more
             unrelated news (E11's window then includes China's retaliation
             on 2025-04-04).
* model    - all events, days 0 to +1, with the abnormal return measured
             against the market-adjusted return (AR = R - Rm) and the
             Fama-French three-factor model (Mkt-RF, SMB, HML) instead of
             the market model (eventstudy.MODELS). If exposed industries
             are, say, small or value firms, the three-factor model takes
             that common movement out before the spread is measured.
* sample   - days 0 to +1, dropping the events flagged in data/events.csv as
             anticipated, as confounded, or both.
* leave one out - days 0 to +1, dropping each event in turn.

The market model (except in the model rows), estimation window (-250 to
-30), exposure measure and terciles stay the same, so only one thing changes
per row; the model column names the normal-return model of each row. Every value is
an estimate. Because the pooled spread is the plain average of per-event
spreads, the leave-one-out spread without event k is
(12 x pooled - spread_k) / 11, which the tests check.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from . import eventstudy, regression, spread
from .events import Event

BASE = eventstudy.Windows()
ALT_WINDOWS = ((-1, 1), (0, 1), (0, 2), (0, 5))
ALT_MODELS = tuple(m for m in eventstudy.MODELS if m != "market")


def windows(base: eventstudy.Windows = BASE) -> list[eventstudy.Windows]:
    """The four event windows, sharing the baseline estimation window."""
    return [replace(base, event_start=a, event_end=b) for a, b in ALT_WINDOWS]


def samples(evs: list[Event]) -> list[tuple[str, set[str]]]:
    """(sample name, event ids dropped) for the flagged-event checks."""
    ant = {e.event_id for e in evs if e.anticipated}
    con = {e.event_id for e in evs if e.confounded}
    return [("drop anticipated", ant), ("drop confounded", con),
            ("drop anticipated and confounded", ant | con)]


def spec(cars: pd.DataFrame, scores: pd.DataFrame, keep: set[str], dates: dict,
         measure: str = spread.DEFAULT_MEASURE, lead: str | None = None) -> dict:
    """Pooled spread and pooled slope on the events in `keep` for one window's CARs."""
    c = cars[cars.event_id.isin(keep)]
    s = scores[scores.event_id.isin(keep)]
    sp, _ = spread.table(c, s, measure)
    sl = regression.table(c, s, measure, dates={k: dates[k] for k in keep})
    sp_pool = sp.set_index("event_id").loc["pooled"]
    sl_pool = sl.set_index("event_id").loc["pooled"]
    sp_ev = sp.set_index("event_id")
    return {
        "n_events": int(sp_pool.n_events),
        "spread": float(sp_pool.spread),
        "spread_ci_low": float(sp_pool.ci_low),
        "spread_ci_high": float(sp_pool.ci_high),
        "n_negative": int(sp_pool.n_negative),
        "slope": float(sl_pool.slope),
        "slope_ci_low": float(sl_pool.ci_low),
        "slope_ci_high": float(sl_pool.ci_high),
        "slope_p": float(sl_pool.p),
        "n_clusters": int(sl_pool.n_clusters),
        "n_sig": int(((c.ci_low > 0) | (c.ci_high < 0)).sum()),
        "n_industry_events": int(len(c)),
        "lead_spread": float(sp_ev.loc[lead, "spread"]) if lead in sp_ev.index else np.nan,
    }


def table(panel: pd.DataFrame, scores: pd.DataFrame, evs: list[Event], dates: dict,
          measure: str = spread.DEFAULT_MEASURE, base: eventstudy.Windows = BASE,
          lead: str | None = None, base_cars: pd.DataFrame | None = None,
          models: tuple[str, ...] = ALT_MODELS,
          model_cars: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """One row per check: 4 windows + one per other model + 3 flagged-event samples + one per event left out.

    `panel` must cover the longest window (day +5), and carry the factor
    columns when `models` includes ff3 (eventstudy.add_factors). `dates` maps
    event_id to its day-0 date (clusters for the pooled slope). `base_cars`
    reuses the baseline eventstudy.run output, and `model_cars` the base-window
    CARs of other models, when the caller already has them.
    """
    ids = [e.event_id for e in evs]
    all_ids = set(ids)
    cars = {}
    for w in windows(base):
        same = (w.event_start, w.event_end) == (base.event_start, base.event_end)
        cars[w.label] = base_cars if (same and base_cars is not None) else eventstudy.run(panel, w)
    for label, c in cars.items():
        missing = all_ids - set(c.get("event_id", []))
        if missing:
            raise ValueError(f"window {label}: no CARs for {sorted(missing)}; does the panel reach that day?")
    by_model = {}
    for m in models:
        by_model[m] = (model_cars or {}).get(m)
        if by_model[m] is None:
            by_model[m] = eventstudy.run(panel, base, m)
    rows = []

    def add(check: str, window: str, sample: str, dropped: set[str], model: str = "market") -> None:
        r = {"check": check, "window": window, "sample": sample,
             "dropped": " ".join(sorted(dropped)), "model": model}
        c = cars[window] if model == "market" else by_model[model]
        r.update(spec(c, scores, all_ids - dropped, dates, measure, lead))
        rows.append(r)

    for w in windows(base):
        add("window", w.label, "all events", set())
    for m in models:
        add("model", base.label, f"{eventstudy.MODEL_LABELS[m]} model", set(), m)
    for name, dropped in samples(evs):
        add("sample", base.label, name, dropped)
    for k in ids:
        add("leave one out", base.label, f"without {k}", {k})
    out = pd.DataFrame(rows)
    out.insert(3, "measure", measure)
    return out


def baseline(rob: pd.DataFrame, base: eventstudy.Windows = BASE) -> pd.Series:
    """The [0,+1], all-events row: the headline numbers."""
    hit = rob[(rob.check == "window") & (rob.window == base.label)]
    return hit.iloc[0]


def summary_lines(rob: pd.DataFrame, base: eventstudy.Windows = BASE) -> list[str]:
    """Plain sentences: does the sign or the significance of the pooled results move?"""
    b = baseline(rob, base)
    k = regression.PER_POINTS * 100
    lines = []
    sp = rob.spread * 100
    sl = rob.slope * regression.PER_POINTS * 100
    same_sign = (np.sign(rob.spread) == np.sign(b.spread)).sum()
    lines.append(f"Pooled high-minus-low spread: baseline {b.spread * 100:+.2f}% (days {b.window}); "
                 f"across all {len(rob)} checks it ranges from {sp.min():+.2f}% to {sp.max():+.2f}% "
                 f"and keeps its sign in {same_sign} of {len(rob)}; the 95% interval excludes zero in "
                 f"{int(((rob.spread_ci_low > 0) | (rob.spread_ci_high < 0)).sum())} of {len(rob)}.")
    same_sign = (np.sign(rob.slope) == np.sign(b.slope)).sum()
    lines.append(f"Pooled slope per {k:.0f} points of exposure: baseline {b.slope * k:+.2f}%; "
                 f"across all checks it ranges from {sl.min():+.2f}% to {sl.max():+.2f}% and keeps its "
                 f"sign in {same_sign} of {len(rob)}; p < 0.05 in {int((rob.slope_p < 0.05).sum())} "
                 f"of {len(rob)}.")
    mod = rob[rob.check == "model"]
    if len(mod):
        parts = [f"{eventstudy.MODEL_LABELS[r.model]} {r.spread * 100:+.2f}% (interval {r.spread_ci_low * 100:+.2f}% to "
                 f"{r.spread_ci_high * 100:+.2f}%), slope {r.slope * k:+.2f}% (p {r.slope_p:.3f})"
                 for r in mod.itertuples()]
        lines.append("Other normal-return models, days " + b.window + ": " + "; ".join(parts) + ".")
    loo = rob[rob.check == "leave one out"]
    hi = loo.loc[loo.spread.idxmax()]
    lo = loo.loc[loo.spread.idxmin()]
    lines.append(f"Leaving one event out moves the pooled spread between {lo.spread * 100:+.2f}% "
                 f"({lo['sample']}) and {hi.spread * 100:+.2f}% ({hi['sample']}).")
    return lines
