"""FRED: the nominal broad trade-weighted US dollar index (DTWEXBGS).

The series is published by the Federal Reserve Board (H.10 release) and
served by the Federal Reserve Bank of St. Louis as a plain CSV with no key.
It is daily (business days), indexed to January 2006 = 100, and starts on
2006-01-02. A higher value means a stronger dollar against the currencies of
the main US trading partners, weighted by their trade with the US.

The dollar matters for reading tariff events: a tariff raises the price of
imports, while a dollar appreciation lowers it, so a move in the dollar
around an announcement can offset part of a tariff for importers.

FRED marks days without a value (US holidays when the Board publishes no
rate) with an empty cell in the current CSV format and "." in the older one;
both are read as missing and dropped.
"""

from __future__ import annotations

import datetime as dt
import io
from pathlib import Path

import pandas as pd

from . import fetch, paths

SERIES = "DTWEXBGS"
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
LICENCE = (
    "Board of Governors of the Federal Reserve System (US), Nominal Broad U.S. Dollar Index "
    "[DTWEXBGS], H.10 release, retrieved from FRED, Federal Reserve Bank of St. Louis; "
    "US government data, cited."
)
FILE = "fred_dtwexbgs.csv"
NOTE = ("Board of Governors of the Federal Reserve System (US), Nominal Broad U.S. Dollar Index "
        "(DTWEXBGS, Jan 2006 = 100, daily), retrieved from FRED {url} on {date}. "
        "Days without a value are dropped.\n")


class FredError(RuntimeError):
    pass


def parse_csv(payload: bytes | str, series: str = SERIES) -> pd.DataFrame:
    """Parse a fredgraph.csv download into (date, value), dropping missing days."""
    text = payload.decode() if isinstance(payload, bytes) else payload
    df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    date_col = next((c for c in ("observation_date", "DATE") if c in df.columns), None)
    if date_col is None or series not in df.columns:
        raise FredError(f"expected a date column and {series}, got {list(df.columns)}")
    raw = df[series].str.strip()
    missing = raw.isin(["", "."])
    out = pd.DataFrame({"date": pd.to_datetime(df.loc[~missing, date_col], format="%Y-%m-%d"),
                        "value": pd.to_numeric(raw[~missing], errors="raise")})
    if out["date"].duplicated().any() or not out["date"].is_monotonic_increasing:
        raise FredError("dates are duplicated or out of order")
    return out.reset_index(drop=True)


def save(series: pd.DataFrame, out_dir: Path = paths.EXTRACT, retrieved: str | None = None) -> Path:
    retrieved = retrieved or dt.date.today().isoformat()
    path = out_dir / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        f.write(NOTE.format(url=URL.format(series=SERIES), date=retrieved))
        series.to_csv(f, index=False, date_format="%Y-%m-%d")
    return path


def load(extract_dir: Path = paths.EXTRACT) -> pd.DataFrame:
    return pd.read_csv(extract_dir / FILE, skiprows=1, parse_dates=["date"])


def load_or_fetch(extract_dir: Path = paths.EXTRACT, force: bool = False, getter=fetch.http_get,
                  manifest: Path = paths.MANIFEST) -> pd.DataFrame:
    """Serve the cached extract when present; otherwise download, save and record it."""
    if not force and (extract_dir / FILE).exists():
        return load(extract_dir)
    url = URL.format(series=SERIES)
    path = save(parse_csv(getter(url)), extract_dir)
    entries = fetch.load_manifest(manifest)
    fetch.record(entries, "fred_dtwexbgs", url, path, LICENCE)
    fetch.save_manifest(entries, manifest)
    return load(extract_dir)


def event_moves(series: pd.DataFrame, day0: dict[str, pd.Timestamp], days: int = 2,
                max_span: int = 10) -> pd.DataFrame:
    """Dollar index change over each event window.

    Start: the last published value dated before day 0. End: the `days`-th
    published value on or after day 0 (days=2 covers day 0 and day +1, the
    default event window). H.10 rates are noon New York buying rates, so a
    value dated day -1 is set before an announcement made after that day's
    market close. An event is left out when the series has no value within
    `max_span` calendar days on either side (for example past its end).
    """
    rows = []
    dates = series["date"]
    for event_id, d0 in day0.items():
        i = int(dates.searchsorted(pd.Timestamp(d0)))  # first published day >= day 0
        j = i + days - 1
        if i == 0 or j >= len(series):
            continue
        start, end = series.iloc[i - 1], series.iloc[j]
        if (end.date - start.date).days > max_span:
            continue
        rows.append({"event_id": event_id, "start_date": start.date, "start": start.value,
                     "end_date": end.date, "end": end.value, "change": end.value / start.value - 1})
    cols = ["event_id", "start_date", "start", "end_date", "end", "change"]
    return pd.DataFrame(rows, columns=cols).sort_values("event_id").reset_index(drop=True)
