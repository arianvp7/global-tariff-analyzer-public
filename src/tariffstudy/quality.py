"""Data-quality checks: every input loaded into DuckDB and tested with named SQL assertions.

The parsers have tests and the downloads have checksums, but nothing looked at
the data themselves on each build. Here every committed extract (French
industry returns and factors, the event table, the WITS tariff rates, the
crosswalk, the manifest) and the UN Comtrade download go into DuckDB tables,
and each check is one SQL query that returns the rows breaking a rule. Zero
rows means the check passed; any row is a failure, shown as it is.

The checks:

* returns_key_unique / factors_key_unique: one row per (date, industry) and
  per date, so no day is counted twice in a CAR;
* no_missing_value_codes: French codes missing values as -99.99 or -999; after
  parsing they must be gone (as raw percent or divided by 100);
* trading_days_match_nyse: every NYSE session inside the extract's date ranges
  has returns and factors, and no weekend or holiday does;
* daily_returns_within_25pct: no daily return beyond +/-25% unless the
  allow-list below gives it with a reason (missing-value codes are left to
  their own check);
* event_day0_in_extract: every announcement date has a day 0 (first trading day
  on or after it) inside the extract, at most 4 calendar days later;
* manifest_sha256_matches: every file named in data/manifest.json that is on
  disk still has the recorded SHA-256 (downloads not present are not counted);
* comtrade_chapters_in_crosswalk: every HS chapter in the Comtrade files has a
  crosswalk row;
* trade_values_non_negative: no negative trade value in either Comtrade file;
* trade_sums_match_world: partner totals add up to the World row of each year
  and flow, and each partner's chapters add up to its total, within
  SUM_TOLERANCE;
* wits_rates_0_to_100: every WITS chapter average is between 0 and 100 percent
  unless the allow-list below gives it with a reason.

`tariffstudy check-data` prints one line per check and exits 1 on any failure;
`tariffstudy build` writes site/data_quality.csv and the Data quality section
of the report.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd
from dateutil.easter import easter

from . import comtrade, crosswalk, events, extract, fetch, french, paths, wits

RETURN_LIMIT = 0.25       # absolute daily return, as a decimal
SUM_TOLERANCE = 0.001     # relative: parts may differ from their total by 0.1%
DAY0_MAX_DAYS = 4         # calendar days from announcement to day 0 (a Friday before a Monday holiday)
CSV = "data_quality.csv"

# Daily returns beyond +/-25% that are real, each with its reason. None in the committed extract: its largest
# absolute daily return is 19.50% (Autos, 2025-04-09, the day the reciprocal tariffs were paused).
RETURN_ALLOWLIST: tuple[tuple[str, str, str], ...] = ()   # (series, YYYY-MM-DD, reason)

# WITS chapter averages above 100% that are real, each with its reason. Keyed by rate type, WITS partner
# code and HS chapter, for every year.
WITS_ALLOWLIST: tuple[tuple[str, int, str, str], ...] = (
    ("MFN", 0, "24",
     "Tobacco: the US tariff-rate quota on tobacco puts ad valorem rates far above 100% on over-quota lines; "
     "the extract's own columns show it (2010-2021: 6 ad valorem products summing to 1,225 points, average "
     "204.2%; 2023: 11 summing to 1,253.15, average 113.9%), so the average is not a parsing fault"),
)

# NYSE full-day closures that are not regular holidays (national days of mourning and weather).
NYSE_SPECIAL_CLOSURES = {
    dt.date(2001, 9, 11), dt.date(2001, 9, 12), dt.date(2001, 9, 13), dt.date(2001, 9, 14),  # September 11
    dt.date(2004, 6, 11),                          # President Reagan's funeral
    dt.date(2007, 1, 2),                           # President Ford's funeral
    dt.date(2012, 10, 29), dt.date(2012, 10, 30),  # Hurricane Sandy
    dt.date(2018, 12, 5),                          # President George H. W. Bush's funeral
    dt.date(2025, 1, 9),                           # President Carter's funeral
}


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    """n-th (1-based) weekday of a month; n=-1 is the last one. Monday is 0."""
    if n > 0:
        first = dt.date(year, month, 1)
        return first + dt.timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = dt.date(year + (month == 12), month % 12 + 1, 1) - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() - weekday) % 7)


def _observed(day: dt.date) -> dt.date:
    """A holiday on Saturday is observed on Friday, on Sunday on Monday."""
    if day.weekday() == 5:
        return day - dt.timedelta(days=1)
    if day.weekday() == 6:
        return day + dt.timedelta(days=1)
    return day


def nyse_holidays(year: int) -> set[dt.date]:
    """NYSE full-day holidays and special closures in one calendar year (rules in force since 1998)."""
    days = {
        _nth_weekday(year, 1, 0, 3),                # Martin Luther King Jr. Day
        _nth_weekday(year, 2, 0, 3),                # Washington's Birthday
        easter(year) - dt.timedelta(days=2),        # Good Friday
        _nth_weekday(year, 5, 0, -1),               # Memorial Day
        _observed(dt.date(year, 7, 4)),             # Independence Day
        _nth_weekday(year, 9, 0, 1),                # Labor Day
        _nth_weekday(year, 11, 3, 4),               # Thanksgiving
        _observed(dt.date(year, 12, 25)),           # Christmas
    }
    new_year = dt.date(year, 1, 1)
    if new_year.weekday() != 5:                     # on a Saturday it is not moved to the Friday before
        days.add(_observed(new_year))
    if year >= 2022:
        days.add(_observed(dt.date(year, 6, 19)))   # Juneteenth
    return days | {d for d in NYSE_SPECIAL_CLOSURES if d.year == year}


def nyse_sessions(start: str | dt.date, end: str | dt.date) -> list[dt.date]:
    """Weekdays from start to end (inclusive) that are not NYSE holidays or closures."""
    a, b = pd.Timestamp(start).date(), pd.Timestamp(end).date()
    closed = set().union(*(nyse_holidays(y) for y in range(a.year, b.year + 1)))
    out, day = [], a
    while day <= b:
        if day.weekday() < 5 and day not in closed:
            out.append(day)
        day += dt.timedelta(days=1)
    return out


@dataclass
class Inputs:
    """Everything the checks read, as frames, so tests can build a small fixture or inject one fault."""
    industry: pd.DataFrame                       # wide: date index, one column per industry, decimal returns
    factors: pd.DataFrame                        # wide: date index, factor columns, decimal returns
    events: list[events.Event]
    ranges: list[tuple[str, str]]                # date ranges the extract covers
    manifest: dict                               # data/manifest.json
    search_dirs: list[Path]                      # where manifest files may be (searched recursively)
    crosswalk: pd.DataFrame
    wits: pd.DataFrame
    hs2: pd.DataFrame | None = None              # None when the UN Comtrade download is absent
    totals: pd.DataFrame | None = None
    chapters: pd.DataFrame | None = None
    return_allowlist: tuple = RETURN_ALLOWLIST
    wits_allowlist: tuple = WITS_ALLOWLIST


def load_inputs(extract_dir: Path = paths.EXTRACT, raw_dir: Path = paths.RAW,
                comtrade_dir: Path = comtrade.DIR) -> Inputs:
    """The committed extract, the event table, the crosswalk, the manifest and (if present) the Comtrade files."""
    ind = french.read_industry_returns(extract_dir / extract.INDUSTRY_FILE)
    fac = french.parse_blocks((extract_dir / extract.FACTOR_FILE).read_text())[french.UNTITLED]
    hs2 = totals = chapters = None
    if comtrade.available(comtrade_dir):
        hs2, totals, chapters = comtrade.load(comtrade_dir)
    return Inputs(industry=ind, factors=fac, events=events.load(), ranges=list(extract.RANGES),
                  manifest=fetch.load_manifest(), search_dirs=[extract_dir, raw_dir],
                  crosswalk=crosswalk.read(), wits=wits.load(extract_dir),
                  hs2=hs2, totals=totals, chapters=chapters)


def _long(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    return (frame.rename_axis("date").reset_index()
            .melt(id_vars="date", var_name=name, value_name="value").dropna(subset=["value"]))


def _manifest_files(manifest: dict, search_dirs: list[Path]) -> pd.DataFrame:
    """One row per (manifest key, file) found on disk, with the recorded and the actual SHA-256."""
    found: dict[str, Path] = {}
    for d in search_dirs:
        for p in sorted(Path(d).rglob("*")):
            if p.is_file():
                found.setdefault(p.name, p)
    rows = []
    for key, entry in sorted(manifest.items()):
        for file_key, sha_key in (("file", "sha256"), ("text_file", "text_sha256")):
            if file_key not in entry or sha_key not in entry:
                continue
            path = found.get(Path(entry[file_key]).name)
            if path is not None:
                rows.append({"key": key, "file": entry[file_key], "expected": entry[sha_key],
                             "actual": fetch.sha256(path)})
    return pd.DataFrame(rows, columns=["key", "file", "expected", "actual"])


def connect(inputs: Inputs) -> duckdb.DuckDBPyConnection:
    """An in-memory DuckDB with one table per input."""
    con = duckdb.connect()
    sessions = [{"date": d, "range_start": pd.Timestamp(a).date(), "range_end": pd.Timestamp(b).date()}
                for a, b in inputs.ranges for d in nyse_sessions(a, b)]
    frames = {
        "industry_returns": _long(inputs.industry, "industry"),
        "factor_returns": _long(inputs.factors, "factor"),
        "factor_dates": pd.DataFrame({"date": inputs.factors.index}),
        "extract_ranges": pd.DataFrame([{"range_start": pd.Timestamp(a).date(), "range_end": pd.Timestamp(b).date()}
                                        for a, b in inputs.ranges]),
        "nyse_sessions": pd.DataFrame(sessions, columns=["date", "range_start", "range_end"]),
        "events": pd.DataFrame({"event_id": [e.event_id for e in inputs.events],
                                "announce_date": [e.announce_date for e in inputs.events]}),
        "manifest_files": _manifest_files(inputs.manifest, inputs.search_dirs),
        "crosswalk": inputs.crosswalk[["hs_chapter"]].astype(str),
        "wits": inputs.wits[["year", "partner_code", "partner", "rate_type", "hs_chapter", "rate"]],
        "return_allowlist": pd.DataFrame(list(inputs.return_allowlist), columns=["series", "date", "reason"]),
        "wits_allowlist": pd.DataFrame(list(inputs.wits_allowlist),
                                       columns=["rate_type", "partner_code", "hs_chapter", "reason"]),
    }
    if inputs.hs2 is not None:
        frames["comtrade_hs2"] = inputs.hs2
        frames["comtrade_totals"] = inputs.totals
        frames["comtrade_chapters"] = inputs.chapters
    for name, frame in frames.items():
        con.register("_frame", frame)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM _frame")
        con.unregister("_frame")
    for table in ("industry_returns", "factor_returns", "factor_dates"):
        con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * REPLACE (CAST(date AS DATE) AS date) FROM {table}")
    con.execute("CREATE OR REPLACE TABLE return_allowlist AS "
                "SELECT series, CAST(date AS DATE) AS date, reason FROM return_allowlist")
    con.execute("CREATE OR REPLACE TABLE events AS "
                "SELECT event_id, CAST(announce_date AS DATE) AS announce_date FROM events")
    return con


@dataclass(frozen=True)
class Check:
    name: str
    rule: str          # the rule in words, for the report
    checked: str       # SQL: how many rows the check looked at
    failing: str       # SQL: the rows that break the rule
    needs_comtrade: bool = False


MISSING_CODES = "(-99.99, -999.0, -0.9999, -9.99)"   # French's codes, raw and divided by 100
ALL_RETURNS = ("SELECT 'industry' AS source, industry AS series, date, value FROM industry_returns "
               "UNION ALL SELECT 'factor', factor, date, value FROM factor_returns")
DATA_DATES = ("SELECT DISTINCT 'industry returns' AS source, date FROM industry_returns "
              "UNION ALL SELECT DISTINCT 'factors', date FROM factor_dates")

CHECKS = (
    Check("returns_key_unique", "one French industry return per (date, industry)",
          "SELECT count(*) FROM industry_returns",
          "SELECT date, industry, count(*) AS n FROM industry_returns GROUP BY date, industry HAVING count(*) > 1 "
          "ORDER BY date, industry"),
    Check("factors_key_unique", "one row of Fama-French factors per date",
          "SELECT count(*) FROM factor_dates",
          "SELECT date, count(*) AS n FROM factor_dates GROUP BY date HAVING count(*) > 1 ORDER BY date"),
    Check("no_missing_value_codes", "no -99.99 or -999 missing-value code left after parsing",
          f"SELECT count(*) FROM ({ALL_RETURNS})",
          f"SELECT source, series, date, value FROM ({ALL_RETURNS}) "
          f"WHERE round(value, 6) IN {MISSING_CODES} ORDER BY source, series, date"),
    Check("trading_days_match_nyse",
          "every NYSE session in the extract's date ranges has returns and factors, and no weekend or holiday does",
          f"SELECT (SELECT count(*) FROM nyse_sessions) * 2 + "
          f"(SELECT count(*) FROM ({DATA_DATES}) d WHERE d.date NOT IN (SELECT date FROM nyse_sessions))",
          f"SELECT s.source, s.date, 'NYSE session without data' AS problem "
          f"FROM (SELECT 'industry returns' AS source, date FROM nyse_sessions "
          f"      UNION ALL SELECT 'factors', date FROM nyse_sessions) s "
          f"LEFT JOIN ({DATA_DATES}) d ON d.source = s.source AND d.date = s.date WHERE d.date IS NULL "
          f"UNION ALL SELECT d.source, d.date, 'data on a day the NYSE was closed' "
          f"FROM ({DATA_DATES}) d JOIN extract_ranges r ON d.date BETWEEN r.range_start AND r.range_end "
          f"WHERE d.date NOT IN (SELECT date FROM nyse_sessions) ORDER BY 2, 1"),
    Check("daily_returns_within_25pct",
          f"no daily return beyond +/-{RETURN_LIMIT:.0%} unless allow-listed with a reason",
          f"SELECT count(*) FROM ({ALL_RETURNS})",
          f"SELECT r.source, r.series, r.date, r.value FROM ({ALL_RETURNS}) r "
          f"LEFT JOIN return_allowlist a ON a.series = r.series AND a.date = r.date "
          f"WHERE abs(r.value) > {RETURN_LIMIT} AND a.reason IS NULL "
          f"AND round(r.value, 6) NOT IN {MISSING_CODES} ORDER BY r.date, r.series"),
    Check("event_day0_in_extract",
          f"every events.csv announce_date has a day 0 inside the extract, at most {DAY0_MAX_DAYS} calendar days later",
          "SELECT count(*) FROM events",
          f"SELECT e.event_id, e.announce_date, min(d.date) AS day0 FROM events e "
          f"LEFT JOIN extract_ranges r ON e.announce_date BETWEEN r.range_start AND r.range_end "
          f"LEFT JOIN factor_dates d ON d.date >= e.announce_date AND d.date <= r.range_end "
          f"GROUP BY e.event_id, e.announce_date "
          f"HAVING min(d.date) IS NULL OR min(d.date) - e.announce_date > {DAY0_MAX_DAYS} ORDER BY e.event_id"),
    Check("manifest_sha256_matches", "every data/manifest.json file on disk has its recorded SHA-256",
          "SELECT count(*) FROM manifest_files",
          "SELECT key, file, expected, actual FROM manifest_files WHERE expected <> actual ORDER BY key"),
    Check("comtrade_chapters_in_crosswalk", "every HS chapter in the UN Comtrade files has a crosswalk row",
          "SELECT count(*) FROM (SELECT hs_chapter FROM comtrade_hs2 UNION SELECT hs_chapter FROM comtrade_chapters)",
          "SELECT DISTINCT c.hs_chapter FROM (SELECT hs_chapter FROM comtrade_hs2 "
          "UNION SELECT hs_chapter FROM comtrade_chapters) c "
          "WHERE c.hs_chapter NOT IN (SELECT hs_chapter FROM crosswalk) ORDER BY 1",
          needs_comtrade=True),
    Check("trade_values_non_negative", "no negative trade value in the UN Comtrade files",
          "SELECT (SELECT count(*) FROM comtrade_hs2) + (SELECT count(*) FROM comtrade_totals)",
          "SELECT 'by chapter' AS file, year, flow, partner_iso, hs_chapter, value_usd FROM comtrade_hs2 "
          "WHERE value_usd < 0 UNION ALL SELECT 'totals', year, flow, partner_iso, NULL, value_usd "
          "FROM comtrade_totals WHERE value_usd < 0 ORDER BY 1, 2, 3, 4, 5",
          needs_comtrade=True),
    Check("trade_sums_match_world",
          f"partner totals sum to the World row, and each partner's chapters to its total, within "
          f"{SUM_TOLERANCE:.1%}",
          "SELECT (SELECT count(DISTINCT (year, flow)) FROM comtrade_totals) + "
          "(SELECT count(DISTINCT (year, flow, partner_iso)) FROM comtrade_hs2)",
          f"WITH partners AS ("
          f"  SELECT year, flow, 'all partners' AS parts, sum(value_usd) AS parts_sum FROM comtrade_totals "
          f"  WHERE partner_iso <> 'W00' GROUP BY year, flow), "
          f"world AS (SELECT year, flow, value_usd AS total FROM comtrade_totals WHERE partner_iso = 'W00'), "
          f"chapters AS (SELECT year, flow, partner_iso, sum(value_usd) AS parts_sum FROM comtrade_hs2 "
          f"  GROUP BY year, flow, partner_iso), "
          f"joined AS ("
          f"  SELECT p.year, p.flow, 'W00' AS partner_iso, p.parts, p.parts_sum, w.total "
          f"  FROM partners p FULL JOIN world w USING (year, flow) "
          f"  UNION ALL SELECT c.year, c.flow, c.partner_iso, 'chapters', c.parts_sum, t.value_usd "
          f"  FROM chapters c LEFT JOIN comtrade_totals t USING (year, flow, partner_iso)) "
          f"SELECT year, flow, partner_iso, parts, parts_sum, total, (parts_sum - total) / total AS rel_diff "
          f"FROM joined WHERE total IS NULL OR parts_sum IS NULL OR total = 0 "
          f"OR abs(parts_sum - total) / total > {SUM_TOLERANCE} ORDER BY 1, 2, 3, 4",
          needs_comtrade=True),
    Check("wits_rates_0_to_100", "every WITS chapter tariff average is between 0 and 100% unless allow-listed",
          "SELECT count(*) FROM wits",
          "SELECT w.year, w.partner, w.rate_type, w.hs_chapter, w.rate FROM wits w "
          "LEFT JOIN wits_allowlist a ON a.rate_type = w.rate_type AND a.partner_code = w.partner_code "
          "AND a.hs_chapter = w.hs_chapter "
          "WHERE w.rate IS NULL OR w.rate < 0 OR (w.rate > 100 AND a.reason IS NULL) "
          "ORDER BY w.year, w.partner, w.hs_chapter"),
)


@dataclass
class Result:
    name: str
    rule: str
    checked: int
    failing: pd.DataFrame = field(repr=False)
    skipped: str = ""

    @property
    def failures(self) -> int:
        return len(self.failing)

    @property
    def status(self) -> str:
        return "skipped" if self.skipped else ("pass" if self.failures == 0 else "FAIL")

    def line(self) -> str:
        if self.skipped:
            return f"{self.name:<32} skipped: {self.skipped}"
        return f"{self.name:<32} rows checked {self.checked:>7}  failures {self.failures:>4}  {self.status}"


SKIP_COMTRADE = "no UN Comtrade download in data/raw/comtrade (python -m tariffstudy fetch --no-french --comtrade)"


def run(inputs: Inputs, checks: tuple[Check, ...] = CHECKS) -> list[Result]:
    con = connect(inputs)
    out = []
    for c in checks:
        if c.needs_comtrade and inputs.hs2 is None:
            out.append(Result(c.name, c.rule, 0, pd.DataFrame(), SKIP_COMTRADE))
            continue
        checked = int(con.execute(c.checked).fetchone()[0])
        out.append(Result(c.name, c.rule, checked, con.execute(c.failing).df()))
    con.close()
    return out


def failed(results: list[Result]) -> list[Result]:
    return [r for r in results if r.failures]


def table(results: list[Result]) -> pd.DataFrame:
    return pd.DataFrame([{"check": r.name, "rule": r.rule, "rows_checked": r.checked, "failures": r.failures,
                          "status": r.status, "note": r.skipped} for r in results],
                        columns=["check", "rule", "rows_checked", "failures", "status", "note"])


def write_csv(results: list[Result], out: Path = paths.SITE) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / CSV
    table(results).to_csv(path, index=False)
    return path


def report_lines(results: list[Result], show: int = 5) -> list[str]:
    """One line per check, then up to `show` failing rows of each failed check."""
    lines = [r.line() for r in results]
    for r in failed(results):
        lines.append(f"{r.name}: first {min(show, r.failures)} of {r.failures} failing rows")
        lines += ["  " + s for s in r.failing.head(show).to_string(index=False).splitlines()]
    bad = len(failed(results))
    lines.append(f"{len(results)} checks, {bad} failed" + (f", {sum(bool(r.skipped) for r in results)} skipped"
                                                        if any(r.skipped for r in results) else ""))
    return lines
