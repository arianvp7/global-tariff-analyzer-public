"""Parser for Kenneth R. French Data Library CSV files.

The files are not plain CSV: they start with free-text notes, may hold several
blocks (for example value-weighted and equal-weighted returns one after the
other), and code missing values as -99.99 or -999. Returns are in percent.

parse_blocks() returns one DataFrame per block, indexed by trading date, with
returns converted to decimals (1.25 -> 0.0125) and missing codes set to NaN.
"""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd

MISSING_CODES = (-99.99, -999.0)
VALUE_WEIGHTED = "Average Value Weighted Returns -- Daily"
EQUAL_WEIGHTED = "Average Equal Weighted Returns -- Daily"
UNTITLED = "data"


def _blocks(lines: list[str]):
    """Yield (title, header_line, data_lines) for each block in the file.

    A block starts with a header line beginning with a comma. Its title is the
    text line directly above the header; when that line is blank (as in the
    factor file) the block is called UNTITLED.
    """
    i = 0
    while i < len(lines):
        if lines[i].startswith(","):
            above = lines[i - 1].strip() if i > 0 else ""
            title = above if above and not above[0].isdigit() else UNTITLED
            header = lines[i]
            data = []
            i += 1
            while i < len(lines) and lines[i][:1].isdigit():
                data.append(lines[i])
                i += 1
            yield title, header, data
            continue
        i += 1


def parse_blocks(text: str) -> dict[str, pd.DataFrame]:
    lines = text.replace("\r\n", "\n").split("\n")
    out: dict[str, pd.DataFrame] = {}
    for title, header, data in _blocks(lines):
        if title in out:
            raise ValueError(f"duplicate block title {title!r}")
        frame = pd.read_csv(io.StringIO("\n".join([header] + data)), skipinitialspace=True)
        frame = frame.rename(columns={frame.columns[0]: "date"})
        frame.columns = [c.strip() for c in frame.columns]
        frame["date"] = pd.to_datetime(frame["date"].astype(str), format="%Y%m%d")
        frame = frame.set_index("date").astype(float)
        frame = frame.mask(np.isin(frame.to_numpy(), MISSING_CODES))
        out[title] = frame / 100.0
    if not out:
        raise ValueError("no data blocks found")
    return out


def read_industry_returns(path: Path, block: str = VALUE_WEIGHTED) -> pd.DataFrame:
    """Daily industry returns (decimal) for one weighting block."""
    return parse_blocks(Path(path).read_text())[block]


def read_factors(path: Path) -> pd.DataFrame:
    """Daily Fama-French factors with an added total market return column.

    MKT = Mkt-RF + RF, the return on the value-weighted market portfolio used
    as the market-model benchmark.
    """
    frame = parse_blocks(Path(path).read_text())[UNTITLED]
    frame["MKT"] = frame["Mkt-RF"] + frame["RF"]
    return frame
