"""Industry trade-exposure scores, fixed before each event.

For each Fama-French industry and base year the scores are built from US
trade with the World and with China, spread over industries by the HS chapter
crosswalk (`crosswalk.allocate`). With M and X the industry's imports and
exports, and Mc and Xc the parts with China:

* import_share       = M / (M + X)   imports as a share of the industry's trade
* export_share       = X / (M + X)   exports as a share of the industry's trade
* china_import_share = Mc / M        share of the industry's imports from China
* china_export_share = Xc / X        share of the industry's exports sold to China
* china_trade_share  = (Mc + Xc) / (M + X)

Import penetration and export share are usually measured against domestic
output (imports over output plus imports minus exports; exports over output).
Output by industry is not in the data yet, so both are measured against the
industry's own trade instead. They then add up to one and carry one piece of
information: whether the industry mainly faces import competition or mainly
sells abroad. Dollar values are kept so a later step can divide by output.

Look-ahead rule: an event in year T uses the latest base year in `years` that
is strictly before T. With the fetched years (2017, 2024) the 2018-2019 events
use 2017 and the 2025 events use 2024. Trade from the event year onward
already reflects the tariffs (or their anticipation), so it would understate
how exposed an industry was when the news arrived. `check_pre_event` enforces
the rule on every output row.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from . import comtrade, crosswalk, events as events_mod

WORLD = 0
CHINA = 156

SCORE_COLUMNS = ["imports_usd", "exports_usd", "china_imports_usd", "china_exports_usd",
                 "import_share", "export_share", "china_import_share", "china_export_share",
                 "china_trade_share"]


class ExposureError(ValueError):
    pass


def base_year(event_year: int, years: Iterable[int] = comtrade.YEARS) -> int:
    """Latest year in `years` strictly before `event_year`."""
    before = [int(y) for y in years if int(y) < event_year]
    if not before:
        raise ExposureError(f"no trade data dated before {event_year} (have {sorted(years)})")
    return max(before)


def _ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.where(den > 0)).astype(float)


def scores(hs2: pd.DataFrame, table: pd.DataFrame, year: int) -> pd.DataFrame:
    """Exposure scores for every industry that has trade in `year`.

    Only rows of `hs2` dated `year` are read. A share whose denominator is
    zero (an industry with no exports, say) is NaN rather than 0.
    """
    rows = hs2[(hs2.year == year) & hs2.partner_code.isin([WORLD, CHINA])]
    if rows.empty:
        raise ExposureError(f"no trade rows for {year}")
    alloc = crosswalk.allocate(rows, table)
    wide = alloc.pivot_table(index="industry", columns=["partner_code", "flow"],
                             values="value_usd", aggfunc="sum", fill_value=0.0)
    col = lambda p, f: wide[(p, f)] if (p, f) in wide.columns else pd.Series(0.0, index=wide.index)
    out = pd.DataFrame({
        "imports_usd": col(WORLD, "M"),
        "exports_usd": col(WORLD, "X"),
        "china_imports_usd": col(CHINA, "M"),
        "china_exports_usd": col(CHINA, "X"),
    })
    out = out[(out.imports_usd + out.exports_usd) > 0]
    if ((out.china_imports_usd > out.imports_usd + 1e-6).any()
            or (out.china_exports_usd > out.exports_usd + 1e-6).any()):
        raise ExposureError(f"{year}: trade with China exceeds trade with the World")
    trade = out.imports_usd + out.exports_usd
    out["import_share"] = _ratio(out.imports_usd, trade)
    out["export_share"] = _ratio(out.exports_usd, trade)
    out["china_import_share"] = _ratio(out.china_imports_usd, out.imports_usd)
    out["china_export_share"] = _ratio(out.china_exports_usd, out.exports_usd)
    out["china_trade_share"] = _ratio(out.china_imports_usd + out.china_exports_usd, trade)
    out.insert(0, "data_year", int(year))
    out.columns.name = None
    return out.reset_index()[["industry", "data_year"] + SCORE_COLUMNS]


def check_pre_event(frame: pd.DataFrame) -> None:
    """Raise ExposureError if any score row uses data from on or after its event year."""
    event_year = pd.to_datetime(frame["event_date"]).dt.year
    bad = frame[frame["data_year"] >= event_year]
    if len(bad):
        pairs = sorted(set(zip(bad.event_id, bad.data_year)))
        raise ExposureError(f"scores use data from on or after the event year: {pairs}")


def for_events(evs: list[events_mod.Event], hs2: pd.DataFrame, table: pd.DataFrame,
               years: Iterable[int] = comtrade.YEARS) -> pd.DataFrame:
    """One row per (event, industry) with scores from that event's base year.

    The trade rows handed to `scores` are cut to years before the event first,
    so data from the event year onward cannot reach a score even by mistake.
    """
    years = [int(y) for y in years]
    cache: dict[int, pd.DataFrame] = {}
    parts = []
    for e in evs:
        y = base_year(e.announce_date.year, years)
        if y not in cache:
            cache[y] = scores(hs2[hs2.year < e.announce_date.year], table, y)
        part = cache[y].copy()
        part.insert(0, "event_date", e.announce_date.isoformat())
        part.insert(0, "event_id", e.event_id)
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    check_pre_event(out)
    return out


def summary_lines(frame: pd.DataFrame, n: int = 5) -> list[str]:
    """Plain lines naming the industries most exposed to China in each base year."""
    lines = []
    for year, g in frame.drop_duplicates(["data_year", "industry"]).groupby("data_year"):
        ids = ", ".join(sorted(frame.loc[frame.data_year == year, "event_id"].unique()))
        top = g.sort_values("china_import_share", ascending=False).head(n)
        imp = ", ".join(f"{r.industry} {r.china_import_share:.1%}" for r in top.itertuples())
        top = g[g.exports_usd > 0].sort_values("china_export_share", ascending=False).head(n)
        exp = ", ".join(f"{r.industry} {r.china_export_share:.1%}" for r in top.itertuples())
        lines.append(f"{year} trade (events {ids}), {len(g)} industries; "
                     f"highest share of imports from China: {imp}")
        lines.append(f"{year} trade, highest share of exports sold to China: {exp}")
    return lines


def shares_in_range(frame: pd.DataFrame) -> bool:
    """True when every share is in [0, 1] or NaN (a zero denominator)."""
    shares = frame[[c for c in SCORE_COLUMNS if c.endswith("share")]].to_numpy(dtype=float)
    ok = np.isnan(shares) | ((shares >= 0) & (shares <= 1))
    return bool(ok.all())
