"""Out-of-sample check: do 2018-2019 industry reactions rank the 2025 reactions?

If past tariff reactions are useful for looking ahead, the industries that
fell most on 2018-2019 tariff news should also be the ones that fell most in
2025. This module tests that with a rank correlation, using nothing from
2025 to build the 2018-2019 side.

Steps:

1. Sensitivity. For each of the 49 industries, average its CAR over days
   0 to +1 across the 2018-2019 events (E01-E07). An event whose direction is
   de-escalation (E07, a delay) is sign-flipped first, so every CAR reads as
   "reaction to more tariffs" (signed = CAR x -1 for de-escalation). The raw,
   unflipped average is kept as a check.
2. 2025 reaction. The same signed average over the 2025 events (E08-E12),
   and each 2025 event on its own.
3. Spearman rank correlation. Rank both lists (1 = lowest; ties get the
   average of the ranks they span) and take the ordinary correlation of the
   ranks. With no ties this equals 1 - 6 * sum(d^2) / (n * (n^2 - 1)), where
   d is the difference in an industry's two ranks.
4. Permutation p-value. If the 2018-2019 ranking says nothing about 2025,
   any pairing of the 2025 values with industries is equally likely. Shuffle
   the 2025 values N_PERM times (fixed seed), recompute rho each time, and
   report p = (1 + number of shuffles with |rho| >= |real rho|) / (1 + N_PERM),
   two-sided. For n <= EXACT_MAX every permutation is enumerated instead.
5. Bootstrap interval. Draw n industries with replacement N_BOOT times
   (fixed seed), keeping each industry's two values together, recompute rho
   on each draw, and report the 2.5th and 97.5th percentiles. The
   permutation p asks whether rho could be zero; the interval says which
   values of rho the 49 industries are consistent with. A draw in which one
   side has a single repeated value has no rank correlation and is dropped.

The permutation treats industries as exchangeable. Industries that share
news on the same day are not independent in their CAR levels, but shuffling
keeps each year's set of values intact and only breaks the link between the
two years, which is the hypothesis being tested. A persistent ranking can
still come from something other than tariffs: an industry whose market-model
beta is mis-estimated will look sensitive on any big market day, and most
tariff days were big market days. Every value is an estimate.
"""

from __future__ import annotations

from itertools import permutations

import numpy as np
import pandas as pd
from scipy import stats

from .events import Event

N_PERM = 10_000
N_BOOT = 2_000
SEED = 20250402
EXACT_MAX = 8
TOP = 10              # size of the "most hurt" group compared across periods
PERIODS = {"2018-2019": (2018, 2019), "2025": (2025, 2025)}


def ranks(x: np.ndarray) -> np.ndarray:
    """Ranks 1..n, lowest value first; tied values share the average of their ranks."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1  # positions i..j hold ranks i+1..j+1
        i = j + 1
    return r


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation: the Pearson correlation of the two rank vectors."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) != len(y) or len(x) < 3:
        raise ValueError("need two lists of the same length, at least 3")
    if np.isnan(x).any() or np.isnan(y).any():
        raise ValueError("missing values")
    rx, ry = ranks(x) - (len(x) + 1) / 2, ranks(y) - (len(y) + 1) / 2
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    if den == 0:
        raise ValueError("one list is constant")
    return float((rx * ry).sum() / den)


def permutation_p(x: np.ndarray, y: np.ndarray, n_perm: int = N_PERM, seed: int = SEED,
                  exact_max: int = EXACT_MAX) -> tuple[float, int, bool]:
    """Two-sided permutation p-value for Spearman's rho: (p, permutations used, exact?).

    Exact (all n! orderings, p = share with |rho| >= |real|) when n <= exact_max;
    otherwise Monte Carlo with the +1 correction so p is never zero.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    real = abs(spearman(x, y))
    rx = ranks(x) - (len(x) + 1) / 2
    ry = ranks(y) - (len(y) + 1) / 2
    den = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    tol = 1e-12
    if len(x) <= exact_max:
        hits = total = 0
        for perm in permutations(range(len(y))):
            hits += abs((rx * ry[list(perm)]).sum() / den) >= real - tol
            total += 1
        return hits / total, total, True
    rng = np.random.default_rng(seed)
    shuffled = np.array([rng.permutation(ry) for _ in range(n_perm)])
    rho = np.abs(shuffled @ rx / den)
    hits = int((rho >= real - tol).sum())
    return (1 + hits) / (1 + n_perm), n_perm, False


def bootstrap_interval(x: np.ndarray, y: np.ndarray, n_boot: int = N_BOOT, seed: int = SEED,
                       level: float = 0.95) -> tuple[float, float]:
    """Percentile bootstrap interval for Spearman's rho, resampling (x, y) pairs with replacement."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(x)
    if n < 3:
        raise ValueError("need at least 3 pairs")
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    rx = stats.rankdata(x[idx], axis=1)   # average ranks for ties, as in ranks()
    ry = stats.rankdata(y[idx], axis=1)
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(axis=1) * (ry ** 2).sum(axis=1))
    ok = den > 0
    rho = (rx * ry).sum(axis=1)[ok] / den[ok]
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(rho, [tail, 100 - tail])
    return float(lo), float(hi)


def period_of(e: Event) -> str:
    for name, (a, b) in PERIODS.items():
        if a <= e.announce_date.year <= b:
            return name
    raise ValueError(f"{e.event_id}: no period for {e.announce_date}")


def signed_cars(cars: pd.DataFrame, evs: list[Event]) -> pd.DataFrame:
    """CARs with period and sign (+1 escalation, -1 de-escalation) attached."""
    meta = pd.DataFrame({"event_id": [e.event_id for e in evs],
                         "period": [period_of(e) for e in evs],
                         "sign": [-1.0 if e.direction == "de-escalation" else 1.0 for e in evs]})
    m = cars[["event_id", "industry", "car"]].merge(meta, on="event_id", how="inner")
    m["signed_car"] = m.car * m.sign
    return m


def sensitivities(cars: pd.DataFrame, evs: list[Event]) -> pd.DataFrame:
    """Per industry: mean signed and raw CAR in each period, and the number of events."""
    m = signed_cars(cars, evs)
    g = m.groupby(["industry", "period"]).agg(signed=("signed_car", "mean"), raw=("car", "mean"),
                                              n_events=("event_id", "nunique"))
    out = g.unstack("period")
    out.columns = [f"{a}_{b}" for a, b in out.columns]
    return out.reset_index()


def table(cars: pd.DataFrame, evs: list[Event], n_perm: int = N_PERM, seed: int = SEED) -> pd.DataFrame:
    """One row per comparison of 2018-2019 sensitivity against a 2025 reaction.

    Rows: the signed 2025 average (the headline), the raw unflipped averages,
    both averages without the events flagged confounded, and each 2025 event
    on its own (signed). Only industries with a CAR on every event of both
    periods are used.
    """
    m = signed_cars(cars, evs)
    full = m.groupby("industry").event_id.nunique() == m.event_id.nunique()
    m = m[m.industry.isin(full[full].index)]
    con = {e.event_id for e in evs if e.confounded}
    early, late = m[m.period == "2018-2019"], m[m.period == "2025"]
    early_nc, late_nc = early[~early.event_id.isin(con)], late[~late.event_id.isin(con)]

    def mean(d: pd.DataFrame, col: str = "signed_car") -> pd.Series:
        return d.groupby("industry")[col].mean()

    # (name, sign, 2018-2019 frame, 2025 frame, column)
    specs = [("2025 average, signed", "signed", early, late, "signed_car"),
             ("2025 average, raw", "raw", early, late, "car"),
             ("2025 average, signed, without confounded", "signed", early_nc, late_nc, "signed_car")]
    for eid in sorted(late.event_id.unique()):
        specs.append((f"{eid} only, signed", "signed", early, late[late.event_id == eid], "signed_car"))
    rows = []
    for name, sign, a, b, col in specs:
        x, y = mean(a, col).align(mean(b, col), join="inner")
        p, n_used, exact = permutation_p(x.values, y.values, n_perm, seed)
        lo, hi = bootstrap_interval(x.values, y.values)
        k = min(TOP, len(x))
        top = set(x.nsmallest(k).index)  # most negative = most hurt in 2018-2019
        rows.append({"comparison": name, "sign": sign,
                     "events_2018_2019": " ".join(sorted(a.event_id.unique())),
                     "events_2025": " ".join(sorted(b.event_id.unique())),
                     "n_industries": int(len(x)), "rho": spearman(x.values, y.values),
                     "rho_ci_low": lo, "rho_ci_high": hi, "n_boot": N_BOOT,
                     "p_perm": p, "n_perm": n_used, "exact": exact,
                     "pearson": float(np.corrcoef(x.values, y.values)[0, 1]),
                     "top_n": k, "bottom_overlap": len(top & set(y.nsmallest(k).index)),
                     "bottom_overlap_chance": k * k / len(x)})
    return pd.DataFrame(rows)


def summary_line(row: pd.Series | dict) -> str:
    p = "< 0.001" if row["p_perm"] < 0.001 else f"{row['p_perm']:.3f}"
    return (f"{row['comparison']}: Spearman rho {row['rho']:+.3f} over {int(row['n_industries'])} industries, "
            f"permutation p {p} ({int(row['n_perm']):,} shuffles); "
            f"{int(row['bottom_overlap'])} of the {int(row['top_n'])} most hurt in 2018-2019 are in the "
            f"2025 bottom {int(row['top_n'])} "
            f"(chance: {row['bottom_overlap_chance']:.1f}).")
