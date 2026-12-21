"""Company stock returns: chart parsing, the total-return formula and the local (never committed) returns file."""

import gzip
import json

import pandas as pd
import pytest

from tariffstudy import edgar, extract, fetch, paths, stocks

# Yahoo's terms forbid redistribution, so the returns file exists only where `fetch --stocks` was run.
needs_stocks = pytest.mark.skipif(not stocks.available(), reason=stocks.MISSING)

# 2019-01-02, 01-03, 01-04 at 9:30 New York (14:30 UTC), and 01-07.
STAMPS = [1546439400, 1546525800, 1546612200, 1546871400]


def chart(close, adj=None, dividends=None, stamps=STAMPS, tz="America/New_York"):
    events = {"dividends": {str(s): {"amount": a, "date": s} for s, a in (dividends or {}).items()}}
    return {"chart": {"result": [{"meta": {"exchangeTimezoneName": tz}, "timestamp": stamps,
                                  "events": events,
                                  "indicators": {"quote": [{"close": close}],
                                                 "adjclose": [{"adjclose": adj or close}]}}],
                      "error": None}}


def test_returns_by_hand_with_a_dividend_and_a_missing_day():
    # closes 100, 102, (no trade), 99 with a 1.00 dividend going ex on the last day
    payload = chart([100.0, 102.0, None, 99.0], dividends={STAMPS[3]: 1.0})
    prices = stocks.parse_chart(json.dumps(payload))
    assert list(prices.date.dt.strftime("%Y-%m-%d")) == ["2019-01-02", "2019-01-03", "2019-01-07"]
    r = stocks.daily_returns(prices, stocks.dividends(payload))
    assert r.loc["2019-01-03"] == pytest.approx(0.02)
    assert r.loc["2019-01-07"] == pytest.approx((99 + 1) / 102 - 1)  # -1.9608%
    assert len(r) == 2


def test_timestamps_are_dated_in_new_york_not_utc():
    # 2019-01-03 01:00 UTC is 20:00 on 2019-01-02 in New York
    prices = stocks.parse_chart(chart([10.0], stamps=[1546477200]))
    assert prices.date.iloc[0] == pd.Timestamp("2019-01-02")


def test_errors_and_bad_dividends_are_refused():
    with pytest.raises(stocks.StockError):
        stocks.parse_chart({"chart": {"result": None, "error": {"code": "Not Found"}}})
    with pytest.raises(stocks.StockError):
        stocks.parse_chart(chart([10.0, 10.0], stamps=[STAMPS[0], STAMPS[0]]))
    prices = stocks.parse_chart(chart([100.0, 101.0, 102.0, 103.0]))
    with pytest.raises(stocks.StockError):
        stocks.daily_returns(prices, {pd.Timestamp("2019-01-05"): 1.0})  # a Saturday


def test_dividend_check_shows_yahoo_adjustment_gap_by_hand():
    # Yahoo's adjusted return on an ex day is close_t / (close_t-1 - D) - 1:
    # 99 / (102 - 1) - 1 = -1.9802%, against the total return (99 + 1) / 102 - 1 = -1.9608%.
    adj_prev = 102.0 * (1 - 1 / 102)
    payload = chart([100.0, 102.0, 99.0], adj=[100.0 * (1 - 1 / 102), adj_prev, 99.0],
                    dividends={STAMPS[2]: 1.0}, stamps=STAMPS[:3])
    c = stocks.dividend_check(stocks.parse_chart(payload), stocks.dividends(payload))
    assert len(c) == 1
    assert c.adjusted.iloc[0] == pytest.approx(99 / 101 - 1)
    assert c.by_hand.iloc[0] == pytest.approx(100 / 102 - 1)


def test_cut_to_ranges_keeps_a_return_on_the_first_day():
    days = pd.bdate_range("2016-12-28", "2017-01-06")
    prices = pd.DataFrame({"date": days, "close": [100 + i for i in range(len(days))], "adjclose": 0.0})
    frame = stocks.returns_frame({"X": (prices, {})}, ranges=[("2017-01-03", "2017-01-05")])
    assert list(frame.index.strftime("%Y-%m-%d")) == ["2017-01-03", "2017-01-04", "2017-01-05"]
    # 2017-01-02 is a business day in bdate_range: closes 103 then 104 on 01-03
    assert frame.loc["2017-01-03", "X"] == pytest.approx(104 / 103 - 1)


def test_fetch_all_caches_and_records_without_network(tmp_path):
    calls = []

    def getter(url):
        calls.append(url)
        return json.dumps(chart([100.0, 101.0, 99.0, 98.0])).encode()

    manifest = tmp_path / "manifest.json"
    out = stocks.fetch_all(["AAA"], getter=getter, raw_dir=tmp_path / "raw", manifest=manifest)
    assert len(calls) == 1 and "AAA?period1=1480550400&period2=1751328000" in calls[0]
    assert len(out["AAA"][0]) == 4
    entry = fetch.load_manifest(manifest)["yahoo_chart_AAA"]
    assert entry["sha256"] == fetch.sha256(tmp_path / "raw" / "AAA.json.gz")
    stocks.fetch_all(["AAA"], getter=getter, raw_dir=tmp_path / "raw", manifest=manifest)
    assert len(calls) == 1  # served from the cache


@pytest.fixture(scope="module")
def committed():
    if not stocks.available():
        pytest.skip(stocks.MISSING)
    return stocks.load()


def test_returns_file_is_local_only_and_missing_file_says_how_to_get_it(tmp_path):
    assert stocks.RAW_DIR.is_relative_to(paths.RAW)
    assert not (paths.EXTRACT / stocks.FILE).exists()
    assert not stocks.available(tmp_path)
    with pytest.raises(stocks.StockError, match="fetch --stocks"):
        stocks.load(tmp_path)


def test_extract_has_every_company_on_every_french_trading_day(committed):
    assert list(committed.columns) == [c.ticker for c in edgar.COMPANIES]
    assert not committed.isna().any().any()
    fac = extract.load_returns(prefer_full=False)[1]
    assert list(committed.index) == list(fac.index)
    head = (stocks.RAW_DIR / stocks.FILE).read_text().splitlines()[0]
    assert "Yahoo Finance" in head and "dividend" in head


def test_extract_matches_closes_read_off_the_chart_by_hand(committed):
    # GM closes 2019-01-02..04 from the chart endpoint: 33.64, 32.25, 33.33 (no dividend those days);
    # Apple 2018-01-02..04: 43.065, 43.0575, 43.2575 (split-adjusted).
    assert committed.loc["2019-01-03", "GM"] == pytest.approx(32.25 / 33.64 - 1, abs=1e-6)
    assert committed.loc["2019-01-04", "GM"] == pytest.approx(33.33 / 32.25 - 1, abs=1e-6)
    assert committed.loc["2018-01-03", "AAPL"] == pytest.approx(43.0575 / 43.065 - 1, abs=1e-6)
    assert committed.loc["2018-01-04", "AAPL"] == pytest.approx(43.2575 / 43.0575 - 1, abs=1e-6)


@needs_stocks
def test_manifest_records_the_local_returns_file():
    entry = fetch.load_manifest()["company_daily_returns"]
    assert entry["sha256"] == fetch.sha256(stocks.RAW_DIR / stocks.FILE)
    assert "never committed" in entry["licence"] and "2(h)" in entry["licence"]


def test_raw_cache_rebuilds_the_extract_when_present(committed):
    raw = stocks.RAW_DIR / "GM.json.gz"
    if not raw.exists():
        pytest.skip("data/raw/stocks not downloaded (python -m tariffstudy fetch --stocks --force)")
    body = gzip.decompress(raw.read_bytes())
    r = stocks.returns_frame({"GM": (stocks.parse_chart(body), stocks.dividends(body))})
    assert r["GM"].round(6).tolist() == pytest.approx(committed["GM"].tolist(), abs=1e-9)
