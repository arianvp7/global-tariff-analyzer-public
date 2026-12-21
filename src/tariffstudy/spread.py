"""High-minus-low exposure spread in cumulative abnormal returns.

For each event the industries that have an exposure score are sorted by it
and split into terciles. With n scored industries the bottom n // 3 form the
low group and the top n // 3 the high group; the middle industries are left
out (29 industries with trade gives 9 low, 11 middle, 9 high). Ties are
broken by industry code so the split is reproducible.

* Per event: spread = mean CAR of the high group - mean CAR of the low group,
  each industry weighted equally. The 95% interval is a percentile bootstrap
  that redraws industries with replacement inside each group.
* Pooled: the average of the per-event spreads, each event weighted equally.
  Its 95% interval redraws whole events with replacement. All industries on
  one day share the same news, so treating events (not industry-events) as
  the independent unit is the honest choice; with 12 events the interval is
  wide.

Every spread is an estimate. Industries without trade (services, finance)
have no exposure score and are not in either group.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_MEASURE = "china_trade_share"
N_BOOT = 2000
SEED = 20180403  # fixed so every build prints the same intervals


def terciles(scores: pd.DataFrame, measure: str = DEFAULT_MEASURE) -> pd.DataFrame:
    """Label each (event, industry) as 'low', 'mid' or 'high' exposure.

    `scores` has columns event_id, industry and `measure`. Rows with a missing
    score are dropped. Returns event_id, industry, exposure, group.
    """
    s = scores[["event_id", "industry", measure]].dropna(subset=[measure])
    s = s.rename(columns={measure: "exposure"})
    parts = []
    for event_id, g in s.groupby("event_id", sort=True):
        g = g.sort_values(["exposure", "industry"]).reset_index(drop=True)
        k = len(g) // 3
        if k == 0:
            raise ValueError(f"{event_id}: need at least 3 scored industries, have {len(g)}")
        group = np.full(len(g), "mid", dtype=object)
        group[:k] = "low"
        group[len(g) - k:] = "high"
        parts.append(g.assign(group=group))
    return pd.concat(parts, ignore_index=True)


def _boot_diff(high: np.ndarray, low: np.ndarray, rng: np.random.Generator, n_boot: int) -> np.ndarray:
    hi = rng.choice(high, size=(n_boot, len(high)), replace=True).mean(axis=1)
    lo = rng.choice(low, size=(n_boot, len(low)), replace=True).mean(axis=1)
    return hi - lo


def per_event(cars: pd.DataFrame, groups: pd.DataFrame, n_boot: int = N_BOOT,
              seed: int = SEED) -> pd.DataFrame:
    """One row per event: mean CAR of high and low groups, spread and bootstrap 95% interval.

    `cars` has event_id, industry, car (eventstudy.run output); `groups` comes
    from `terciles`.
    """
    rng = np.random.default_rng(seed)
    m = cars[["event_id", "industry", "car"]].merge(groups, on=["event_id", "industry"], how="inner")
    rows = []
    for event_id, g in m.groupby("event_id", sort=True):
        high = g.loc[g.group == "high", "car"].to_numpy()
        low = g.loc[g.group == "low", "car"].to_numpy()
        if len(high) == 0 or len(low) == 0:
            continue
        boot = _boot_diff(high, low, rng, n_boot)
        rows.append({
            "event_id": event_id,
            "n_high": len(high),
            "n_low": len(low),
            "car_high": float(high.mean()),
            "car_low": float(low.mean()),
            "spread": float(high.mean() - low.mean()),
            "ci_low": float(np.percentile(boot, 2.5)),
            "ci_high": float(np.percentile(boot, 97.5)),
        })
    return pd.DataFrame(rows)


def pooled(events: pd.DataFrame, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Equal-weighted mean of per-event spreads, with an event-level bootstrap 95% interval."""
    x = events["spread"].to_numpy(dtype=float)
    if len(x) == 0:
        raise ValueError("no events to pool")
    rng = np.random.default_rng(seed)
    boot = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return {
        "event_id": "pooled",
        "n_events": int(len(x)),
        "car_high": float(events["car_high"].mean()),
        "car_low": float(events["car_low"].mean()),
        "spread": float(x.mean()),
        "ci_low": float(np.percentile(boot, 2.5)),
        "ci_high": float(np.percentile(boot, 97.5)),
        "n_negative": int((x < 0).sum()),
    }


def group_paths(paths: pd.DataFrame, groups: pd.DataFrame) -> pd.DataFrame:
    """Mean CAR path of the high and low groups per event and day, and their difference.

    `paths` comes from eventstudy.car_paths. Returns event_id, rel_day, high,
    low, spread.
    """
    m = paths.merge(groups[groups.group != "mid"], on=["event_id", "industry"], how="inner")
    wide = (m.groupby(["event_id", "rel_day", "group"])["car_path"].mean()
            .unstack("group").reset_index())
    wide.columns.name = None
    wide["spread"] = wide["high"] - wide["low"]
    return wide[["event_id", "rel_day", "high", "low", "spread"]]


def table(cars: pd.DataFrame, scores: pd.DataFrame, measure: str = DEFAULT_MEASURE,
          n_boot: int = N_BOOT, seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per-event rows plus a pooled row, tercile membership) for one exposure measure."""
    groups = terciles(scores, measure)
    ev = per_event(cars, groups, n_boot=n_boot, seed=seed)
    pool = pooled(ev, n_boot=n_boot, seed=seed)
    out = pd.concat([ev, pd.DataFrame([pool])], ignore_index=True)
    out.insert(1, "measure", measure)
    for c in ("n_high", "n_low", "n_events", "n_negative"):
        out[c] = out[c].astype("Int64")
    return out, groups


def summary_line(row: pd.Series | dict, window: str) -> str:
    """One plain sentence about a spread and whether its interval excludes zero."""
    r = dict(row)
    sig = r["ci_low"] > 0 or r["ci_high"] < 0
    who = "pooled over all events" if r["event_id"] == "pooled" else f"for {r['event_id']}"
    return (f"High-minus-low exposure CAR over days {window} {who}: "
            f"{r['spread'] * 100:+.2f}% (95% bootstrap interval {r['ci_low'] * 100:+.2f}% to "
            f"{r['ci_high'] * 100:+.2f}%); "
            + ("the interval excludes zero." if sig else "the interval includes zero, so no clear difference."))
