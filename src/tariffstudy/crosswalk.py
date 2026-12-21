"""HS chapter -> SIC range -> Fama-French 49 industry crosswalk.

The hand-written table `data/hs2_ff49_crosswalk.csv` gives, for every HS
2-digit chapter in the Comtrade extract, the SIC range of the industry that
makes those goods (a producer view: who makes a product, not who sells or uses
it). The Fama-French industry is then read from French's own SIC definitions,
so the only judgement in the table is the HS-to-SIC step. The `industry`
column is typed by hand as a check and must agree with French's definitions.

A chapter whose goods come from two clearly different industries is split
equally (two rows, weight 0.5 each) and marked SPLIT in the note: HS 2-digit
data cannot say how the chapter divides, so an equal split is the plain
default. A chapter that no French industry produces (works of art, goods not
specified by kind, SIC 3999 goods) is left unmapped rather than forced into
an industry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import paths, sic

COLUMNS = ["hs_chapter", "sic_lo", "sic_hi", "weight", "industry", "note"]


class CrosswalkError(ValueError):
    pass


def read(path: Path = paths.CROSSWALK) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"hs_chapter": str, "industry": str, "note": str},
                        keep_default_na=False, na_values={"sic_lo": [""], "sic_hi": [""],
                                                          "weight": [""]})
    if list(frame.columns) != COLUMNS:
        raise CrosswalkError(f"crosswalk columns {list(frame.columns)} != {COLUMNS}")
    return frame


def _industry_of_range(sic_map: sic.SicMap, lo: int, hi: int) -> str | None:
    """The single industry every listed SIC code in [lo, hi] belongs to."""
    found = {r.industry.short for r in sic_map.ranges if r.lo <= hi and r.hi >= lo}
    if len(found) != 1 or sic_map.sic_to_industry(lo) is None:
        return None
    return found.pop()


def validate(frame: pd.DataFrame, sic_map: sic.SicMap, chapters: list[str] | None = None) -> pd.DataFrame:
    """Check the table and return its mapped rows.

    Raises CrosswalkError when a chapter is malformed, a SIC range spans more
    than one industry or starts on an unlisted code, the typed industry differs
    from French's definition, weights of a mapped chapter do not add up to 1, or
    (when `chapters` is given) a chapter in the trade data is missing.
    """
    problems = []
    bad = frame[~frame["hs_chapter"].str.fullmatch(r"\d{2}")]
    problems += [f"bad chapter code {c!r}" for c in bad["hs_chapter"]]
    unmapped = frame["sic_lo"].isna()
    for c, g in frame[unmapped].groupby("hs_chapter"):
        if len(frame[frame.hs_chapter == c]) != 1 or g["industry"].iloc[0] or not pd.isna(g["weight"].iloc[0]):
            problems.append(f"unmapped chapter {c} must be a single row with no SIC, weight or industry")
    mapped = frame[~unmapped].copy()
    for r in mapped.itertuples():
        lo, hi = int(r.sic_lo), int(r.sic_hi)
        got = _industry_of_range(sic_map, lo, hi) if lo <= hi else None
        if got is None:
            problems.append(f"HS {r.hs_chapter}: SIC {lo}-{hi} is not inside one French industry")
        elif got != r.industry:
            problems.append(f"HS {r.hs_chapter}: SIC {lo}-{hi} is {got} in French's definitions, "
                            f"table says {r.industry}")
        if not 0 < r.weight <= 1:
            problems.append(f"HS {r.hs_chapter}: weight {r.weight} outside (0, 1]")
    sums = mapped.groupby("hs_chapter")["weight"].sum()
    problems += [f"HS {c}: weights add up to {s:g}, not 1" for c, s in sums.items() if abs(s - 1) > 1e-9]
    dup = mapped[mapped.duplicated(["hs_chapter", "industry"])]
    problems += [f"HS {c}: industry {i} listed twice" for c, i in zip(dup.hs_chapter, dup.industry)]
    if chapters is not None:
        missing = sorted(set(chapters) - set(frame["hs_chapter"]))
        problems += [f"chapter {c} is in the trade data but not in the crosswalk" for c in missing]
    if problems:
        raise CrosswalkError("; ".join(problems))
    mapped["sic_lo"] = mapped["sic_lo"].astype(int)
    mapped["sic_hi"] = mapped["sic_hi"].astype(int)
    return mapped.reset_index(drop=True)


def load(path: Path = paths.CROSSWALK, sic_map: sic.SicMap | None = None,
         chapters: list[str] | None = None) -> pd.DataFrame:
    """Read and validate the crosswalk; returns the full table (mapped and unmapped rows)."""
    from . import extract

    frame = read(path)
    validate(frame, sic_map or extract.load_sic_map(), chapters)
    return frame


def industries_for(frame: pd.DataFrame, chapter: str) -> dict[str, float]:
    """{industry: weight} for one HS chapter; empty when the chapter is unmapped."""
    rows = frame[(frame.hs_chapter == chapter) & frame.sic_lo.notna()]
    return {r.industry: float(r.weight) for r in rows.itertuples()}


def allocate(hs2: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Spread chapter trade values over industries.

    Returns one row per (year, flow, partner_code, industry) with `value_usd`;
    trade in unmapped chapters is dropped.
    """
    mapped = frame[frame.sic_lo.notna()][["hs_chapter", "industry", "weight"]]
    out = hs2.merge(mapped, on="hs_chapter", how="inner")
    out["value_usd"] = out["value_usd"] * out["weight"]
    return (out.groupby(["year", "flow", "partner_code", "industry"], as_index=False)["value_usd"]
            .sum())


@dataclass(frozen=True)
class Coverage:
    year: int
    flow: str
    total_usd: float
    mapped_usd: float
    split_usd: float
    unmapped: dict[str, float]  # chapter -> value

    @property
    def mapped_share(self) -> float:
        return self.mapped_usd / self.total_usd

    @property
    def split_share(self) -> float:
        return self.split_usd / self.total_usd

    def line(self) -> str:
        flow = {"M": "imports", "X": "exports"}[self.flow]
        gaps = ", ".join(f"HS {c} {v / self.total_usd:.2%}" for c, v in
                         sorted(self.unmapped.items(), key=lambda kv: -kv[1]) if v > 0)
        return (f"{self.year} US {flow}: {self.mapped_share:.1%} of USD {self.total_usd / 1e9:,.1f} bn "
                f"mapped to an industry ({self.split_share:.1%} in split chapters); unmapped: {gaps}")


def coverage(hs2: pd.DataFrame, frame: pd.DataFrame, partner_code: int = 0) -> list[Coverage]:
    """Share of US trade value with `partner_code` (0 = World) mapped to an industry.

    Weights of a mapped chapter add up to 1, so a chapter's value is either
    fully mapped or fully unmapped. Chapters in the data but not in the table
    count as unmapped.
    """
    rows = hs2[hs2.partner_code == partner_code]
    n_ind = frame[frame.sic_lo.notna()].groupby("hs_chapter").size()
    out = []
    for (year, flow), g in rows.groupby(["year", "flow"], sort=True):
        by_ch = g.groupby("hs_chapter")["value_usd"].sum()
        is_mapped = by_ch.index.isin(n_ind.index)
        is_split = by_ch.index.isin(n_ind[n_ind > 1].index)
        out.append(Coverage(int(year), str(flow), float(by_ch.sum()), float(by_ch[is_mapped].sum()),
                            float(by_ch[is_split].sum()),
                            {c: float(v) for c, v in by_ch[~is_mapped].items()}))
    return out
