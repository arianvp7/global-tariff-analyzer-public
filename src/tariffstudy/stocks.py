"""Daily stock returns of the 15 profiled companies, from Yahoo Finance's chart endpoint.

The industry study uses French's portfolios, which are built from CRSP and
cannot be broken back into single stocks. For the companies in
edgar.COMPANIES this module downloads daily prices and cash dividends from
Yahoo Finance's public chart endpoint (no key, no sign-in):

    https://query1.finance.yahoo.com/v8/finance/chart/{ticker}?period1=..&period2=..&interval=1d

The return of day t is the holding-period return CRSP uses, price change
plus any dividend that goes ex on day t:

    r_t = (close_t + D_t) / close_{t-1} - 1

Yahoo's closes and dividends are already adjusted for splits, so a split day
needs no special case. The return is computed over the whole download and
only then cut to the extract's date ranges, so the first day of each range
has a return. Yahoo's own adjusted close gives close_t / (close_{t-1} - D_t)
- 1 on an ex-dividend day instead, which differs by a second-order term;
dividend_check measures the gap and docs/DATA.md reports it.

The endpoint is not an official data service: it is undocumented and can
change without notice. Yahoo's Terms of Service (section 2(h)) forbid
distributing any part of the services without written permission, so
nothing from Yahoo is committed: the downloads and the returns built from
them stay in data/raw/stocks/ (git-ignored), and a fresh clone has no
company returns until `python -m tariffstudy fetch --stocks` is run. The
rest of the study runs without them; docs/LICENSING.md has the details.

Timestamps are the market open in UTC; they are converted to New York time
before the date is taken, so a day is never shifted across midnight.
"""

from __future__ import annotations

import datetime as dt
import gzip
import json
from pathlib import Path

import pandas as pd

from . import edgar, extract, fetch, paths

URL = ("https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
       "?period1={start}&period2={end}&interval=1d&events=div%2Csplit&includeAdjustedClose=true")
# One month before the first extract range (so 2017-01-03 has a prior close) to the day after the last.
START = "2016-12-01"
END = "2025-07-01"
FILE = "company_daily_returns.csv"
RAW_DIR = paths.RAW / "stocks"   # git-ignored: Yahoo's terms do not allow redistribution
LICENCE = ("Yahoo Finance chart endpoint (query1.finance.yahoo.com/v8/finance/chart), unofficial and "
           "undocumented; split-adjusted closes and dividends turned into daily total returns here. "
           "Yahoo Terms of Service 2(h) forbid distributing it without written permission: kept in "
           "data/raw/stocks, never committed (docs/LICENSING.md).")
MISSING = ("no company stock returns in data/raw/stocks: they are not committed because Yahoo's terms "
           "forbid redistribution; run `python -m tariffstudy fetch --stocks` to download them")
NOTE = ("# Daily total returns (decimal) from Yahoo Finance split-adjusted closes and dividends, "
        "{url}, retrieved {date}. Dates {ranges} only. "
        "Return = (close_t + dividend_t) / close_t-1 - 1, computed before the cut.\n")
TZ = "America/New_York"


class StockError(RuntimeError):
    pass


def tickers() -> list[str]:
    return [c.ticker for c in edgar.COMPANIES]


def _epoch(day: str) -> int:
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp())


def url(ticker: str, start: str = START, end: str = END) -> str:
    return URL.format(ticker=ticker, start=_epoch(start), end=_epoch(end))


def parse_chart(payload: bytes | str | dict) -> pd.DataFrame:
    """(date, close, adjclose) from one chart response; days without a close are dropped."""
    data = payload if isinstance(payload, dict) else json.loads(payload)
    chart = data.get("chart", {})
    if chart.get("error"):
        raise StockError(f"chart endpoint error: {chart['error']}")
    try:
        res = chart["result"][0]
        stamps = res["timestamp"]
        adj = res["indicators"]["adjclose"][0]["adjclose"]
        close = res["indicators"]["quote"][0]["close"]
    except (KeyError, IndexError, TypeError) as exc:
        raise StockError(f"unexpected chart response: {exc}") from exc
    tz = res.get("meta", {}).get("exchangeTimezoneName") or TZ
    days = pd.to_datetime(stamps, unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize()
    out = pd.DataFrame({"date": days, "close": close, "adjclose": adj}).dropna(subset=["close"])
    if out["date"].duplicated().any() or not out["date"].is_monotonic_increasing:
        raise StockError("dates are duplicated or out of order")
    if (out["close"] <= 0).any():
        raise StockError("non-positive close")
    return out.reset_index(drop=True)


def daily_returns(prices: pd.DataFrame, dividends: dict[pd.Timestamp, float] | None = None) -> pd.Series:
    """(close_t + D_t) / close_{t-1} - 1 for every day after the first."""
    s = prices.set_index("date")["close"].astype(float)
    d = pd.Series(dividends or {}, dtype=float).reindex(s.index).fillna(0.0)
    missing = set(dividends or {}) - set(s.index)
    if missing:
        raise StockError(f"dividend on a day without a close: {sorted(missing)[0].date()}")
    return ((s + d) / s.shift(1) - 1).iloc[1:]


def returns_frame(charts: dict[str, tuple[pd.DataFrame, dict]], ranges=extract.RANGES) -> pd.DataFrame:
    """Date-indexed returns, one column per ticker, cut to `ranges`. `charts` maps ticker to (prices, dividends)."""
    frame = pd.DataFrame({t: daily_returns(p, d) for t, (p, d) in charts.items()}).sort_index()
    frame.index.name = "date"
    return pd.concat([frame.loc[a:b] for a, b in ranges])


def save(frame: pd.DataFrame, out_dir: Path = RAW_DIR, retrieved: str | None = None) -> Path:
    path = out_dir / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    span = "; ".join(f"{a} to {b}" for a, b in extract.RANGES)
    with open(path, "w", newline="") as f:
        f.write(NOTE.format(url=URL.split("?")[0], date=retrieved or dt.date.today().isoformat(), ranges=span))
        frame.to_csv(f, float_format="%.6f", date_format="%Y-%m-%d")
    return path


def available(data_dir: Path = RAW_DIR) -> bool:
    """True when the company returns have been downloaded and built on this machine."""
    return (data_dir / FILE).exists()


def load(data_dir: Path = RAW_DIR) -> pd.DataFrame:
    """Company returns built from the local download: date index, one column per ticker (decimal returns)."""
    if not available(data_dir):
        raise StockError(MISSING)
    return pd.read_csv(data_dir / FILE, comment="#", index_col="date", parse_dates=["date"])


def fetch_all(names: list[str] | None = None, getter=fetch.http_get, raw_dir: Path = RAW_DIR,
              manifest: Path = paths.MANIFEST, force: bool = False) -> dict[str, tuple[pd.DataFrame, dict]]:
    """Download (or read from data/raw/stocks) one chart per ticker and record each in the manifest."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    entries = fetch.load_manifest(manifest)
    out = {}
    for t in names or tickers():
        path = raw_dir / f"{t}.json.gz"
        if force or not path.exists():
            u = url(t)
            body = getter(u)
            parse_chart(body)  # refuse to cache an error page
            path.write_bytes(gzip.compress(body, mtime=0))
            fetch.record(entries, f"yahoo_chart_{t}", u, path, LICENCE)
        body = gzip.decompress(path.read_bytes())
        out[t] = (parse_chart(body), dividends(body))
    fetch.save_manifest(entries, manifest)
    return out


def load_or_fetch(force: bool = False, getter=fetch.http_get,
                  raw_dir: Path = RAW_DIR, manifest: Path = paths.MANIFEST) -> pd.DataFrame:
    """Serve the local returns file when present; otherwise build it from the cached or downloaded charts."""
    if not force and available(raw_dir):
        return load(raw_dir)
    charts = fetch_all(getter=getter, raw_dir=raw_dir, manifest=manifest, force=force)
    path = save(returns_frame(charts), raw_dir)
    entries = fetch.load_manifest(manifest)
    fetch.record(entries, "company_daily_returns", URL.split("?")[0], path, LICENCE)
    fetch.save_manifest(entries, manifest)
    return load(raw_dir)


def dividend_check(prices: pd.DataFrame, dividends: dict[pd.Timestamp, float]) -> pd.DataFrame:
    """On each ex-dividend day, the adjusted-close return next to (close + dividend) / previous close - 1.

    Yahoo's adjusted close gives close_t / (close_{t-1} - D) - 1 instead, so the two differ by about
    (D / close_{t-1}) times the day's return.
    """
    p = prices.set_index("date")
    rows = []
    for day, amount in sorted(dividends.items()):
        if day not in p.index:
            continue
        i = p.index.get_loc(day)
        if i == 0:
            continue
        prev, cur = p.iloc[i - 1], p.iloc[i]
        rows.append({"date": day, "dividend": amount, "adjusted": cur.adjclose / prev.adjclose - 1,
                     "by_hand": (cur.close + amount) / prev.close - 1})
    return pd.DataFrame(rows, columns=["date", "dividend", "adjusted", "by_hand"])


def dividends(payload: bytes | str | dict) -> dict[pd.Timestamp, float]:
    """Ex-dividend dates (New York) and amounts from a chart response."""
    data = payload if isinstance(payload, dict) else json.loads(payload)
    res = data["chart"]["result"][0]
    tz = res.get("meta", {}).get("exchangeTimezoneName") or TZ
    out = {}
    for d in (res.get("events", {}) or {}).get("dividends", {}).values():
        day = pd.Timestamp(d["date"], unit="s", tz="UTC").tz_convert(tz).tz_localize(None).normalize()
        out[day] = float(d["amount"])
    return out
