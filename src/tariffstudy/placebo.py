"""Placebo dates: the same statistics on random days with no tariff news.

Industries on one day share market-wide and sector-wide news that the market
model does not remove, so per-industry 95% intervals overstate how often a
day "looks significant", and the per-event spread bootstrap treats industries
as independent. A placebo benchmark avoids both problems: run exactly the same
calculation on many ordinary trading days and see where the real value falls
among them.

Rules:

* Candidate days are trading days in the same calendar years as the events
  (2018, 2019 and 2025), so each placebo day uses the same exposure scores as
  the real events of its period (2017 trade for 2018-2019, 2024 trade for
  2025) and faces a similar market.
* A candidate is dropped if it is within EXCLUDE = 10 trading days of any
  event's day 0. The real and placebo windows used for the chart (days -5 to
  +5) then never share a day, and no placebo day 0 or day +1 is inside any
  event's [0,+1] window.
* The candidate needs the full estimation window (days -250 to -30) and the
  path days (-5 to +5) without a break in the data. The committed extract
  jumps from 2019-12-31 to 2024-01-02, so a run of trading days that crosses
  a gap of more than GAP_DAYS calendar days is not allowed.
* Up to N_PER_PERIOD days are drawn at random, without replacement and with
  a fixed seed, from each period's candidates; if a period has fewer, all of
  them are used.

On each placebo day the market model, CAR, 95% interval and tercile spread
are computed exactly as for the events (the test suite checks that this code
reproduces eventstudy.run on a real event date). Two statistics are kept:
the high-minus-low CAR spread and the number of industries whose interval
excludes zero.

Where the real value falls:

* percentile = share of placebo values at or below the real value, x 100;
* for a spread, share_as_extreme = share of placebo spreads at least as far
  from zero as the real one (a two-sided placebo p-value);
* for a count, share_at_least = share of placebo days with as many or more
  significant industries.

Pooled over events: a draw picks one placebo day per event from that event's
period (distinct days within a period) and averages the 12 spreads, and adds
up the 12 counts. N_POOLED_DRAWS draws give the distribution for the pooled
spread and for the total count of significant industry-events.

Every placebo number is an estimate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import events as events_mod, eventstudy, exposure, spread

EXCLUDE = 10          # trading days on either side of every event day 0
GAP_DAYS = 10         # calendar days between two trading days that count as a break in the data
N_PER_PERIOD = 250
N_POOLED_DRAWS = 2000
SEED = 20250402


@dataclass(frozen=True)
class Calendar:
    """Trading days with returns, and every industry's returns aligned to them."""
    dates: pd.DatetimeIndex
    returns: np.ndarray       # trading days x industries
    market: np.ndarray        # trading days
    industries: list[str]


def calendar(industry: pd.DataFrame, factors: pd.DataFrame) -> Calendar:
    """Same calendar as the warehouse: every date with a market return."""
    mkt = factors["MKT"].dropna().sort_index()
    dates = pd.DatetimeIndex(mkt.index)
    ind = industry.reindex(dates)
    return Calendar(dates, ind.to_numpy(dtype=float), mkt.to_numpy(dtype=float), list(ind.columns))


def event_positions(cal: Calendar, evs: list[events_mod.Event]) -> dict[str, int]:
    """Position of each event's day 0 in the calendar (first trading day on or after the date)."""
    out = {}
    for e in evs:
        d0 = events_mod.to_trading_day(e.announce_date, cal.dates)
        out[e.event_id] = int(cal.dates.get_loc(d0))
    return out


def candidates(cal: Calendar, event_pos: dict[str, int], years: set[int],
               windows: eventstudy.Windows = eventstudy.Windows(),
               days: tuple[int, int] = eventstudy.PATH_DAYS,
               exclude: int = EXCLUDE, gap_days: int = GAP_DAYS) -> np.ndarray:
    """Calendar positions that may serve as a placebo day 0 (see module docstring)."""
    n = len(cal.dates)
    first = min(windows.est_start, days[0])
    last = max(windows.event_end, days[1])
    gaps = np.diff(cal.dates.values).astype("timedelta64[D]").astype(int) > gap_days
    breaks = np.concatenate([[0], np.cumsum(gaps)])   # data segment number of each day
    pos = np.arange(n)
    ok = (pos + first >= 0) & (pos + last < n)
    ok &= np.isin(cal.dates.year, sorted(years))
    idx = np.where(ok)[0]
    idx = idx[breaks[idx + first] == breaks[idx + last]]
    ev = np.array(sorted(event_pos.values()))
    if len(ev):
        dist = np.abs(idx[:, None] - ev[None, :]).min(axis=1)
        idx = idx[dist > exclude]
    return idx


def draw(cand: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    if len(cand) <= n:
        return np.sort(cand)
    return np.sort(rng.choice(cand, size=n, replace=False))


def cars_on(cal: Calendar, p: int, windows: eventstudy.Windows = eventstudy.Windows(),
            days: tuple[int, int] = eventstudy.PATH_DAYS) -> pd.DataFrame:
    """Market-model CAR, its standard error and the CAR path for every industry, day 0 at position p.

    The formulas are those of eventstudy (one regression per industry, all
    sharing the same market series, so they are solved together). Industries
    with a missing return anywhere in the windows are skipped.
    """
    est = slice(p + windows.est_start, p + windows.est_end + 1)
    win = slice(p + windows.event_start, p + windows.event_end + 1)
    span = slice(p + days[0], p + days[1] + 1)
    r_est, m_est = cal.returns[est], cal.market[est]
    keep = ~(np.isnan(r_est).any(axis=0) | np.isnan(cal.returns[win]).any(axis=0)
             | np.isnan(cal.returns[span]).any(axis=0))
    r_est = r_est[:, keep]
    x = np.column_stack([np.ones(len(m_est)), m_est])
    xtx_inv = np.linalg.inv(x.T @ x)
    coef = xtx_inv @ x.T @ r_est                       # 2 x industries
    resid = r_est - x @ coef
    sigma2 = (resid ** 2).sum(axis=0) / (len(m_est) - 2)
    m_win = cal.market[win]
    xs = np.column_stack([np.ones(len(m_win)), m_win])
    ones = np.ones(len(m_win))
    var = sigma2 * (len(m_win) + ones @ xs @ xtx_inv @ xs.T @ ones)
    ar_win = cal.returns[win][:, keep] - xs @ coef
    car = ar_win.sum(axis=0)
    m_span = cal.market[span]
    ar_span = cal.returns[span][:, keep] - np.column_stack([np.ones(len(m_span)), m_span]) @ coef
    rel = np.arange(days[0], days[1] + 1)
    path = np.empty_like(ar_span)
    post = rel >= 0
    path[post] = np.cumsum(ar_span[post], axis=0)
    pre_ar = ar_span[~post]
    tail = np.cumsum(pre_ar[::-1], axis=0)[::-1]      # AR_t + ... + AR_{-1}
    path[~post] = -np.vstack([tail[1:], np.zeros((1, tail.shape[1]))])
    se = np.sqrt(var)
    inds = [c for c, k in zip(cal.industries, keep) if k]
    out = pd.DataFrame({"industry": inds, "car": car, "se": se,
                        "ci_low": car - eventstudy.Z95 * se, "ci_high": car + eventstudy.Z95 * se})
    out["path"] = list(path.T)
    return out


def _spread(c: pd.DataFrame, high: set[str], low: set[str]) -> tuple[float, np.ndarray]:
    hi = c[c.industry.isin(high)]
    lo = c[c.industry.isin(low)]
    car = float(hi.car.mean() - lo.car.mean())
    path = np.vstack(hi.path.to_list()).mean(axis=0) - np.vstack(lo.path.to_list()).mean(axis=0)
    return car, path


def period_groups(scores: pd.DataFrame, measure: str = spread.DEFAULT_MEASURE) -> dict[int, tuple[set, set]]:
    """High and low tercile industries for each exposure base year."""
    out = {}
    for year, g in scores.groupby("data_year"):
        one = g.drop_duplicates("industry").assign(event_id=str(year))
        t = spread.terciles(one, measure)
        out[int(year)] = (set(t.industry[t.group == "high"]), set(t.industry[t.group == "low"]))
    return out


def run_placebos(cal: Calendar, evs: list[events_mod.Event], scores: pd.DataFrame,
                 measure: str = spread.DEFAULT_MEASURE,
                 windows: eventstudy.Windows = eventstudy.Windows(),
                 n_per_period: int = N_PER_PERIOD, seed: int = SEED) -> pd.DataFrame:
    """One row per placebo day: date, period base year, spread, significant count, spread path."""
    pos = event_positions(cal, evs)
    groups = period_groups(scores, measure)
    years = sorted({e.announce_date.year for e in evs})
    by_base: dict[int, list[int]] = {}
    for y in years:
        by_base.setdefault(exposure.base_year(y), []).append(y)
    rng = np.random.default_rng(seed)
    rows = []
    for base, ys in sorted(by_base.items()):
        cand = candidates(cal, pos, set(ys), windows)
        high, low = groups[base]
        for p in draw(cand, n_per_period, rng):
            c = cars_on(cal, int(p), windows)
            sp, path = _spread(c, high, low)
            rows.append({"date": cal.dates[p].date().isoformat(), "position": int(p),
                         "base_year": base, "n_candidates": len(cand), "spread": sp,
                         "n_sig": int(((c.ci_low > 0) | (c.ci_high < 0)).sum()),
                         "n_industries": len(c), "path": path})
    return pd.DataFrame(rows)


def _where(real: float, placebo: np.ndarray) -> dict:
    return {"percentile": float((placebo <= real).mean() * 100),
            "share_as_extreme": float((np.abs(placebo) >= abs(real) - 1e-15).mean()),
            "share_at_least": float((placebo >= real - 1e-15).mean())}


def compare(placebos: pd.DataFrame, evs: list[events_mod.Event], spread_table: pd.DataFrame,
            results: pd.DataFrame, n_draws: int = N_POOLED_DRAWS, seed: int = SEED) -> pd.DataFrame:
    """Where each real spread and significant count falls among the placebo days, per event and pooled."""
    base_of = {e.event_id: exposure.base_year(e.announce_date.year) for e in evs}
    sp = spread_table.set_index("event_id")
    sig = (results.assign(s=(results.ci_low > 0) | (results.ci_high < 0))
           .groupby("event_id").s.sum().astype(int))
    rows = []
    for e in evs:
        pl = placebos[placebos.base_year == base_of[e.event_id]]
        s_real, n_real = float(sp.loc[e.event_id, "spread"]), int(sig[e.event_id])
        ws, wn = _where(s_real, pl.spread.to_numpy()), _where(n_real, pl.n_sig.to_numpy())
        rows.append({
            "event_id": e.event_id, "base_year": base_of[e.event_id], "n_placebo": len(pl),
            "spread": s_real, "placebo_spread_p2_5": float(np.percentile(pl.spread, 2.5)),
            "placebo_spread_p97_5": float(np.percentile(pl.spread, 97.5)),
            "spread_percentile": ws["percentile"], "spread_share_as_extreme": ws["share_as_extreme"],
            "n_sig": n_real, "placebo_n_sig_median": float(pl.n_sig.median()),
            "placebo_n_sig_p95": float(np.percentile(pl.n_sig, 95)),
            "n_sig_percentile": wn["percentile"], "n_sig_share_at_least": wn["share_at_least"],
        })
    out = pd.DataFrame(rows)
    # pooled: one distinct placebo day per event from its period, averaged (spread) or summed (count)
    rng = np.random.default_rng(seed)
    need = out.groupby("base_year").size().to_dict()
    pools = {b: placebos[placebos.base_year == b] for b in need}
    for b, k in need.items():
        if len(pools[b]) < k:
            raise ValueError(f"base year {b}: {len(pools[b])} placebo days, need at least {k}")
    tot_s, tot_n = np.zeros(n_draws), np.zeros(n_draws)
    for b, k in need.items():
        s, n = pools[b].spread.to_numpy(), pools[b].n_sig.to_numpy()
        for i in range(n_draws):
            pick = rng.choice(len(s), size=k, replace=False)
            tot_s[i] += s[pick].sum()
            tot_n[i] += n[pick].sum()
    mean_s = tot_s / len(out)
    s_real, n_real = float(out.spread.mean()), int(out.n_sig.sum())
    ws, wn = _where(s_real, mean_s), _where(n_real, tot_n)
    rows.append({
        "event_id": "pooled", "base_year": pd.NA, "n_placebo": n_draws,
        "spread": s_real, "placebo_spread_p2_5": float(np.percentile(mean_s, 2.5)),
        "placebo_spread_p97_5": float(np.percentile(mean_s, 97.5)),
        "spread_percentile": ws["percentile"], "spread_share_as_extreme": ws["share_as_extreme"],
        "n_sig": n_real, "placebo_n_sig_median": float(np.median(tot_n)),
        "placebo_n_sig_p95": float(np.percentile(tot_n, 95)),
        "n_sig_percentile": wn["percentile"], "n_sig_share_at_least": wn["share_at_least"],
    })
    out = pd.DataFrame(rows)
    out["base_year"] = out["base_year"].astype("Int64")
    return out


def band(placebos: pd.DataFrame, base_year: int, days: tuple[int, int] = eventstudy.PATH_DAYS) -> pd.DataFrame:
    """2.5th and 97.5th percentile of the placebo high-minus-low path, per day, for one period."""
    pl = placebos[placebos.base_year == base_year]
    paths = np.vstack(pl.path.to_list())
    return pd.DataFrame({"rel_day": np.arange(days[0], days[1] + 1),
                         "p2_5": np.percentile(paths, 2.5, axis=0),
                         "p97_5": np.percentile(paths, 97.5, axis=0)})


def summary_line(row: pd.Series | dict, window: str) -> str:
    """One plain sentence on where the real spread and count fall among the placebo days."""
    r = dict(row)
    pooled = r["event_id"] == "pooled"
    who = "pooled over all events" if pooled else f"for {r['event_id']}"
    unit = "draws of one placebo day per event" if pooled else "placebo days"
    count = "significant industry-events" if pooled else "significant industries"
    return (f"Placebo check {who}, days {window}: the high-minus-low spread of {r['spread'] * 100:+.2f}% "
            f"is at percentile {r['spread_percentile']:.1f} of {int(r['n_placebo'])} {unit} "
            f"(middle 95%: {r['placebo_spread_p2_5'] * 100:+.2f}% to {r['placebo_spread_p97_5'] * 100:+.2f}%; "
            f"{r['spread_share_as_extreme'] * 100:.1f}% are at least as far from zero); "
            f"{int(r['n_sig'])} {count} against a placebo median of {r['placebo_n_sig_median']:.0f} "
            f"({r['n_sig_share_at_least'] * 100:.1f}% of placebo values are as high or higher).")
