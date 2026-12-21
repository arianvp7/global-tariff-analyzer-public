"""Tariff and dollar context for the report: WITS/TRAINS rates and the FRED dollar index.

Nothing here is estimated. The tables are reported rates and index values
rearranged for reading: the all-goods average per year and partner, the
rates of the chapters the US imported most from China, and the change in the
dollar index over each event window.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import comtrade, fred, paths, wits

PARTNER_ORDER = ["World (MFN)", "Canada", "Mexico", "Rep. of Korea"]
CHINA = 156


@dataclass
class Context:
    tariffs: pd.DataFrame    # year x partner all-goods simple average, percent
    chapters: pd.DataFrame   # top chapters of 2017 US imports from China with their rates
    dollar: pd.DataFrame     # DTWEXBGS, date and value
    moves: pd.DataFrame      # dollar index change over each event window
    latest_mfn_year: int
    latest_pref_year: int


def tariff_trend(table: pd.DataFrame) -> pd.DataFrame:
    """All-goods simple average per year (rows) and partner (columns), in percent."""
    g = wits.all_goods(table)
    wide = g.pivot(index="year", columns="partner", values="rate")
    return wide[[p for p in PARTNER_ORDER if p in wide.columns]]


def china_chapters(table: pd.DataFrame, hs2: pd.DataFrame, chapters: pd.DataFrame,
                   n: int = 8, base: int = 2017, latest: int | None = None,
                   pref_year: int | None = None) -> pd.DataFrame:
    """The `n` HS chapters with the largest US imports from China in `base`, with their rates.

    Rates are the MFN averages in `base` and `latest` and the applied rates for
    Canada and Mexico in `pref_year` (the latest year TRAINS has preferences).
    China paid MFN in TRAINS throughout, so the MFN column is China's
    schedule rate before the Section 301 duties.
    """
    latest = latest or int(table["year"].max())
    pref_year = pref_year or int(table.loc[table.partner_code != 0, "year"].max())
    imp = hs2[(hs2.year == base) & (hs2.flow == "M") & (hs2.partner_code == CHINA)]
    top = imp.nlargest(n, "value_usd")[["hs_chapter", "value_usd"]]
    desc = chapters.set_index("hs_chapter")["description"]
    rate = table.set_index(["year", "partner_code", "hs_chapter"])["rate"]

    def r(year: int, partner: int, ch: str) -> float:
        return float(rate.get((year, partner, ch), float("nan")))

    rows = [{
        "hs_chapter": ch,
        "description": desc.get(ch, ""),
        "china_imports_usd": v,
        f"mfn_{base}": r(base, 0, ch),
        f"mfn_{latest}": r(latest, 0, ch),
        f"canada_{pref_year}": r(pref_year, 124, ch),
        f"mexico_{pref_year}": r(pref_year, 484, ch),
    } for ch, v in zip(top["hs_chapter"], top["value_usd"])]
    return pd.DataFrame(rows)


def build(day0: dict[str, pd.Timestamp], extract_dir: Path = paths.EXTRACT) -> Context:
    table = wits.load(extract_dir)
    hs2, _, chapters = comtrade.load()
    dollar = fred.load(extract_dir)
    pref_year = int(table.loc[table.partner_code != 0, "year"].max())
    return Context(
        tariffs=tariff_trend(table),
        chapters=china_chapters(table, hs2, chapters, pref_year=pref_year),
        dollar=dollar,
        moves=fred.event_moves(dollar, day0),
        latest_mfn_year=int(table["year"].max()),
        latest_pref_year=pref_year,
    )
