"""Build and read the small committed extract that lets tests run offline.

The extract keeps only the date ranges the event study needs (estimation and
event windows for 2018-2019 and 2025) from the value-weighted industry block
and the factor file, written back in French's own layout so the same parser
reads both the full files and the extract.
"""

from __future__ import annotations

import csv
from pathlib import Path

import pandas as pd

from . import french, paths, sic

# Each range starts well over 250 trading days before the first event in it.
RANGES = [("2017-01-03", "2019-12-31"), ("2024-01-02", "2025-06-30")]

INDUSTRY_FILE = "ff49_value_weighted_daily_extract.csv"
FACTOR_FILE = "ff_factors_daily_extract.csv"
SIC_FILE = "ff49_sic_ranges.csv"

NOTE = (
    "Extract of {source} (Kenneth R. French Data Library, copyright Eugene F. Fama "
    "and Kenneth R. French), dates {ranges} only. Full file: {url}\n"
    "Missing data are indicated by -99.99 or -999.\n"
)


def _subset(frame: pd.DataFrame) -> pd.DataFrame:
    parts = [frame.loc[a:b] for a, b in RANGES]
    return pd.concat(parts)


def _write_french(frame: pd.DataFrame, path: Path, note: str, title: str | None) -> None:
    pct = (frame * 100).round(2).fillna(-99.99)
    lines = [note, ""]
    if title:
        lines.append("  " + title)
    else:
        lines.append("")
    lines.append("," + ",".join(pct.columns))
    for day, row in pct.iterrows():
        lines.append(day.strftime("%Y%m%d") + "," + ",".join(f"{v:.2f}" for v in row))
    path.write_text("\n".join(lines) + "\n")


def build(raw_dir: Path = paths.RAW, out_dir: Path = paths.EXTRACT) -> list[Path]:
    from .fetch import SOURCES

    out_dir.mkdir(parents=True, exist_ok=True)
    span = "; ".join(f"{a} to {b}" for a, b in RANGES)
    ind = french.read_industry_returns(raw_dir / "49_Industry_Portfolios_Daily.csv")
    fac = french.parse_blocks((raw_dir / "F-F_Research_Data_Factors_daily.csv").read_text())[french.UNTITLED]
    ind_path = out_dir / INDUSTRY_FILE
    fac_path = out_dir / FACTOR_FILE
    _write_french(
        _subset(ind), ind_path,
        NOTE.format(source="49 Industry Portfolios daily, value-weighted block", ranges=span,
                    url=SOURCES["french_49_daily"].url),
        french.VALUE_WEIGHTED,
    )
    _write_french(
        _subset(fac), fac_path,
        NOTE.format(source="Fama/French 3 Factors daily", ranges=span,
                    url=SOURCES["french_factors_daily"].url),
        None,
    )
    sic_map = sic.load(raw_dir / "Siccodes49.txt")
    sic_path = out_dir / SIC_FILE
    with open(sic_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sic_lo", "sic_hi", "industry_number", "industry", "industry_name", "label"])
        for r in sic_map.ranges:
            w.writerow([r.lo, r.hi, r.industry.number, r.industry.short, r.industry.name, r.label])
    return [ind_path, fac_path, sic_path]


def has_full_data(raw_dir: Path = paths.RAW) -> bool:
    return (raw_dir / "49_Industry_Portfolios_Daily.csv").exists() and (
        raw_dir / "F-F_Research_Data_Factors_daily.csv"
    ).exists()


def load_returns(prefer_full: bool = True, raw_dir: Path = paths.RAW,
                 extract_dir: Path = paths.EXTRACT) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """(industry returns, factors with MKT, label of the data used)."""
    if prefer_full and has_full_data(raw_dir):
        ind = french.read_industry_returns(raw_dir / "49_Industry_Portfolios_Daily.csv")
        fac = french.read_factors(raw_dir / "F-F_Research_Data_Factors_daily.csv")
        return ind, fac, "full French files in data/raw"
    ind = french.read_industry_returns(extract_dir / INDUSTRY_FILE)
    fac = french.read_factors(extract_dir / FACTOR_FILE)
    return ind, fac, "committed extract in data/extract"


def load_sic_map(extract_dir: Path = paths.EXTRACT) -> sic.SicMap:
    frame = pd.read_csv(extract_dir / SIC_FILE, dtype={"label": str}, keep_default_na=False)
    ranges = [
        sic.SicRange(int(r.sic_lo), int(r.sic_hi),
                     sic.Industry(int(r.industry_number), r.industry, r.industry_name), r.label)
        for r in frame.itertuples()
    ]
    return sic.SicMap(ranges)
