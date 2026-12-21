"""DuckDB warehouse: staged inputs and the event-study models in SQL.

The inputs are loaded into staged tables: daily industry returns, the
Fama/French factors, the event table, US trade flows by partner and HS chapter
(UN Comtrade), the HS chapter crosswalk and the WITS/TRAINS tariff rates. The
study's own calculations are written as SQL views on top of them (MODELS):

    trading_days     -> event_day0 -> event_panel
    event_panel      -> market_model (regr_intercept, regr_slope, residual variance)
    market_model     -> abnormal_returns -> cars (one row per car_windows row)
                                         -> car_paths (running sums)
    trade_flows + crosswalk -> industry_trade -> exposure_scores -> exposure_long
    exposure_long    -> exposure_thirds (row_number and count windows)
    cars + exposure_thirds -> exposure_spread -> exposure_spread_pooled

The windows (estimation window, event windows, minimum estimation days) live
in the model_params and car_windows tables, so every view reads them from the
database itself and the file can be queried with any SQL client. The Python
modules (eventstudy.py, spread.py, exposure.py) stay the reference: the tests
check the views against them to 1e-10 on the committed extract.

`tariffstudy build` writes the warehouse to data/warehouse.duckdb (git-ignored);
`tariffstudy sql` opens it read-only. docs/SQL.md shows the model graph and
example queries.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import pandas as pd

from . import eventstudy, paths
from .events import Event

PATH = paths.DATA / "warehouse.duckdb"
TOLERANCE = 1e-10   # largest gap allowed between a SQL model and its Python reference
CHINA = 156
WORLD = 0
MEASURES = ("import_share", "export_share", "china_import_share", "china_export_share", "china_trade_share")

STAGED = ("industry_returns", "factors", "events", "trade_flows", "crosswalk", "tariff_rates",
          "model_params", "car_windows")

# Every view below reads its windows from model_params (one row) and car_windows.
MODELS = """
CREATE OR REPLACE VIEW market AS
SELECT date, mkt, rf FROM factors;

-- Trading day number: the factor file has one row per trading day.
CREATE OR REPLACE VIEW trading_days AS
SELECT date, row_number() OVER (ORDER BY date) AS td
FROM factors;

-- Day 0 is the first trading day on or after the announcement date.
CREATE OR REPLACE VIEW event_day0 AS
SELECT e.event_id, e.announce_date, min(t.date) AS day0
FROM events e JOIN trading_days t ON t.date >= e.announce_date
GROUP BY e.event_id, e.announce_date;

-- Every industry's return on every trading day from panel_lo to panel_hi around each day 0.
CREATE OR REPLACE VIEW event_panel AS
SELECT d.event_id,
       r.industry,
       t.date,
       t.td - t0.td AS rel_day,
       r.ret,
       m.mkt
FROM event_day0 d
JOIN trading_days t0 ON t0.date = d.day0
CROSS JOIN model_params p
JOIN trading_days t ON t.td BETWEEN t0.td + p.panel_lo AND t0.td + p.panel_hi
JOIN market m ON m.date = t.date
JOIN industry_returns r ON r.date = t.date;

-- Market model R = alpha + beta * Rm + e fitted by OLS on the estimation window, per event and industry.
-- sigma2 = SSR / (n - 2), and mkt_mean and mkt_sxx give the parameter-error part of Var(CAR).
CREATE OR REPLACE VIEW market_model AS
WITH est AS (
    SELECT e.event_id, e.industry, e.ret, e.mkt, p.min_est_obs
    FROM event_panel e, model_params p
    WHERE e.rel_day BETWEEN p.est_start AND p.est_end
), fit AS (
    SELECT event_id, industry,
           count(*) AS n_est,
           regr_intercept(ret, mkt) AS alpha,
           regr_slope(ret, mkt) AS beta,
           avg(mkt) AS mkt_mean,
           regr_sxx(ret, mkt) AS mkt_sxx
    FROM est
    GROUP BY event_id, industry, min_est_obs
    HAVING count(*) >= min_est_obs
), ssr AS (
    SELECT f.event_id, f.industry, sum((e.ret - (f.alpha + f.beta * e.mkt)) ^ 2) AS ssr
    FROM fit f JOIN est e ON e.event_id = f.event_id AND e.industry = f.industry
    GROUP BY f.event_id, f.industry
)
SELECT f.event_id, f.industry, f.n_est, f.alpha, f.beta, s.ssr / (f.n_est - 2) AS sigma2, f.mkt_mean, f.mkt_sxx
FROM fit f JOIN ssr s ON s.event_id = f.event_id AND s.industry = f.industry;

-- Abnormal return on every panel day after the estimation window.
CREATE OR REPLACE VIEW abnormal_returns AS
SELECT e.event_id, e.industry, e.date, e.rel_day, e.ret, e.mkt,
       m.alpha + m.beta * e.mkt AS expected_ret,
       e.ret - (m.alpha + m.beta * e.mkt) AS ar
FROM event_panel e
JOIN market_model m USING (event_id, industry)
CROSS JOIN model_params p
WHERE e.rel_day > p.est_end;

-- CAR per event, industry and window, kept only when every day of the window has a return.
-- Var(CAR) = sigma2 * (L + L^2 / n + (sum of event-window Rm - L * mean estimation Rm)^2 / Sxx),
-- the same as sigma2 * (L + 1'X*(X'X)^-1 X*'1) in eventstudy.py.
CREATE OR REPLACE VIEW cars AS
WITH w AS (
    SELECT a.event_id, a.industry, c.window_label, c.event_start, c.event_end,
           count(*) AS n_days,
           sum(a.ar) AS car,
           sum(a.mkt) AS mkt_sum,
           exp(sum(ln(1 + a.ret))) - 1 AS raw_return,
           exp(sum(ln(1 + a.mkt))) - 1 AS market_return
    FROM abnormal_returns a
    JOIN car_windows c ON a.rel_day BETWEEN c.event_start AND c.event_end
    GROUP BY ALL
), v AS (
    SELECT w.*, m.alpha, m.beta, m.n_est, sqrt(m.sigma2) AS sigma,
           sqrt(m.sigma2 * (w.n_days + w.n_days * w.n_days / m.n_est
                            + (w.mkt_sum - w.n_days * m.mkt_mean) ^ 2 / m.mkt_sxx)) AS se
    FROM w JOIN market_model m USING (event_id, industry)
    WHERE w.n_days = w.event_end - w.event_start + 1
)
SELECT v.event_id, v.industry, v.window_label, v.event_start, v.event_end,
       v.alpha, v.beta, v.sigma, v.n_est, v.car, v.se, v.car / v.se AS t,
       v.car - p.z95 * v.se AS ci_low, v.car + p.z95 * v.se AS ci_high,
       v.raw_return, v.market_return
FROM v CROSS JOIN model_params p;

-- Daily CAR path from path_lo to path_hi, anchored at zero at the close of day -1:
-- days 0..t are summed forward, days before 0 are minus the sum of the days after them up to -1.
CREATE OR REPLACE VIEW car_paths AS
WITH d AS (
    SELECT a.event_id, a.industry, a.rel_day, a.ar,
           count(*) OVER (PARTITION BY a.event_id, a.industry) AS n_days
    FROM abnormal_returns a, model_params p
    WHERE a.rel_day BETWEEN p.path_lo AND p.path_hi
)
SELECT d.event_id, d.industry, d.rel_day, d.ar,
       CASE WHEN d.rel_day >= 0
            THEN sum(d.ar) OVER (PARTITION BY d.event_id, d.industry, d.rel_day >= 0 ORDER BY d.rel_day
                                 ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)
            ELSE -coalesce(sum(d.ar) OVER (PARTITION BY d.event_id, d.industry, d.rel_day >= 0 ORDER BY d.rel_day
                                           ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING), 0)
       END AS car_path
FROM d, model_params p
WHERE d.n_days = p.path_hi - p.path_lo + 1;

-- US trade with the World and with China per year and industry: chapter values times crosswalk weights.
CREATE OR REPLACE VIEW industry_trade AS
SELECT t.year, c.industry,
       coalesce(sum(t.value_usd * c.weight) FILTER (WHERE t.partner_code = 0 AND t.flow = 'M'), 0) AS imports_usd,
       coalesce(sum(t.value_usd * c.weight) FILTER (WHERE t.partner_code = 0 AND t.flow = 'X'), 0) AS exports_usd,
       coalesce(sum(t.value_usd * c.weight) FILTER (WHERE t.partner_code = 156 AND t.flow = 'M'), 0) AS china_imports_usd,
       coalesce(sum(t.value_usd * c.weight) FILTER (WHERE t.partner_code = 156 AND t.flow = 'X'), 0) AS china_exports_usd
FROM trade_flows t
JOIN crosswalk c ON c.hs_chapter = t.hs_chapter AND c.sic_lo IS NOT NULL
WHERE t.partner_code IN (0, 156)
GROUP BY t.year, c.industry;

-- Look-ahead rule: an event in year T uses the latest trade year strictly before T.
CREATE OR REPLACE VIEW event_base_year AS
SELECT e.event_id, e.announce_date, max(y.year) AS data_year
FROM events e JOIN (SELECT DISTINCT year FROM trade_flows) y ON y.year < year(e.announce_date)
GROUP BY e.event_id, e.announce_date;

-- Exposure scores per event and industry, where a share with a zero denominator is NULL.
CREATE OR REPLACE VIEW exposure_scores AS
SELECT b.event_id, i.industry, b.data_year,
       i.imports_usd, i.exports_usd, i.china_imports_usd, i.china_exports_usd,
       i.imports_usd / nullif(i.imports_usd + i.exports_usd, 0) AS import_share,
       i.exports_usd / nullif(i.imports_usd + i.exports_usd, 0) AS export_share,
       i.china_imports_usd / nullif(i.imports_usd, 0) AS china_import_share,
       i.china_exports_usd / nullif(i.exports_usd, 0) AS china_export_share,
       (i.china_imports_usd + i.china_exports_usd) / nullif(i.imports_usd + i.exports_usd, 0) AS china_trade_share
FROM event_base_year b
JOIN industry_trade i ON i.year = b.data_year
WHERE i.imports_usd + i.exports_usd > 0;

-- One row per event, industry and measure (UNPIVOT drops NULL scores).
CREATE OR REPLACE VIEW exposure_long AS
SELECT event_id, industry, measure, exposure
FROM (UNPIVOT (SELECT event_id, industry, import_share, export_share, china_import_share,
                      china_export_share, china_trade_share FROM exposure_scores)
      ON import_share, export_share, china_import_share, china_export_share, china_trade_share
      INTO NAME measure VALUE exposure);

-- Thirds per event and measure: with n scored industries the bottom n // 3 are low, the top n // 3 high,
-- the rest mid (29 industries: 9 low, 11 mid, 9 high). Ties are broken by industry code.
-- ntile(3) would give 10, 10 and 9, so high and low would not be the same size, so it is only shown for comparison.
CREATE OR REPLACE VIEW exposure_thirds AS
WITH r AS (
    SELECT event_id, industry, measure, exposure,
           row_number() OVER (PARTITION BY measure, event_id ORDER BY exposure, industry) AS exposure_rank,
           count(*) OVER (PARTITION BY measure, event_id) AS n_scored,
           ntile(3) OVER (PARTITION BY measure, event_id ORDER BY exposure, industry) AS ntile3
    FROM exposure_long
)
SELECT *,
       CASE WHEN exposure_rank <= n_scored // 3 THEN 'low'
            WHEN exposure_rank > n_scored - n_scored // 3 THEN 'high'
            ELSE 'mid' END AS exposure_group
FROM r;

-- High-minus-low CAR per measure, window and event, each industry weighted equally.
CREATE OR REPLACE VIEW exposure_spread AS
WITH g AS (
    SELECT x.measure, c.window_label, c.event_id,
           count(*) FILTER (WHERE x.exposure_group = 'high') AS n_high,
           count(*) FILTER (WHERE x.exposure_group = 'low') AS n_low,
           avg(c.car) FILTER (WHERE x.exposure_group = 'high') AS car_high,
           avg(c.car) FILTER (WHERE x.exposure_group = 'low') AS car_low
    FROM cars c JOIN exposure_thirds x USING (event_id, industry)
    GROUP BY x.measure, c.window_label, c.event_id
)
SELECT *, car_high - car_low AS spread
FROM g
WHERE n_high > 0 AND n_low > 0;

-- Equal-weighted mean of the per-event spreads (the bootstrap interval stays in spread.py).
CREATE OR REPLACE VIEW exposure_spread_pooled AS
SELECT measure, window_label,
       count(*) AS n_events,
       avg(car_high) AS car_high,
       avg(car_low) AS car_low,
       avg(spread) AS spread,
       count(*) FILTER (WHERE spread < 0) AS n_negative
FROM exposure_spread
GROUP BY measure, window_label;
"""

VIEWS = ("market", "trading_days", "event_day0", "event_panel", "market_model", "abnormal_returns", "cars",
         "car_paths", "industry_trade", "event_base_year", "exposure_scores", "exposure_long",
         "exposure_thirds", "exposure_spread", "exposure_spread_pooled")

TRADE_COLUMNS = {"year": "INTEGER", "flow": "VARCHAR", "partner_code": "INTEGER", "partner_iso": "VARCHAR",
                 "hs_chapter": "VARCHAR", "value_usd": "DOUBLE"}
CROSSWALK_COLUMNS = {"hs_chapter": "VARCHAR", "sic_lo": "INTEGER", "sic_hi": "INTEGER", "weight": "DOUBLE",
                     "industry": "VARCHAR", "note": "VARCHAR"}
TARIFF_COLUMNS = {"year": "INTEGER", "partner_code": "INTEGER", "partner": "VARCHAR", "rate_type": "VARCHAR",
                  "hs_chapter": "VARCHAR", "products": "INTEGER", "rate": "DOUBLE"}
FACTOR_NAMES = {"MKT": "mkt", "Mkt-RF": "mkt_rf", "SMB": "smb", "HML": "hml", "RF": "rf"}


@dataclass
class Inputs:
    """What the warehouse stages. Trade, crosswalk and tariffs may be None (they become empty tables)."""
    industry: pd.DataFrame          # wide: date index, one column per industry, decimal returns
    factors: pd.DataFrame           # wide: date index, MKT (and RF, Mkt-RF, SMB, HML if present)
    events: list[Event]
    trade: pd.DataFrame | None = None       # comtrade hs2 rows: year, flow, partner_code, partner_iso, hs_chapter, value_usd
    crosswalk: pd.DataFrame | None = None   # crosswalk.read()
    tariffs: pd.DataFrame | None = None     # wits.load()
    windows: eventstudy.Windows = field(default_factory=eventstudy.Windows)
    car_windows: tuple[tuple[int, int], ...] = ()   # extra event windows besides windows'
    path_days: tuple[int, int] = eventstudy.PATH_DAYS
    panel_lo: int | None = None
    panel_hi: int | None = None


def _create(con: duckdb.DuckDBPyConnection, name: str, frame: pd.DataFrame, select: str = "*") -> None:
    con.register("_frame", frame)
    con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT {select} FROM _frame")
    con.unregister("_frame")


def _typed(frame: pd.DataFrame | None, columns: dict[str, str]) -> tuple[pd.DataFrame, str]:
    """(frame with only `columns`, or an empty one, and a SELECT list casting each column)."""
    if frame is None:
        frame = pd.DataFrame({c: pd.Series(dtype="object") for c in columns})
    select = ", ".join(f"CAST({c} AS {t}) AS {c}" for c, t in columns.items())
    return frame[list(columns)], select


def _stage(con: duckdb.DuckDBPyConnection, inputs: Inputs) -> None:
    long = (
        inputs.industry.rename_axis("date").reset_index()
        .melt(id_vars="date", var_name="industry", value_name="ret")
        .dropna(subset=["ret"])
    )
    _create(con, "industry_returns", long, "CAST(date AS DATE) AS date, CAST(industry AS VARCHAR) AS industry, "
                                           "CAST(ret AS DOUBLE) AS ret")
    fac = inputs.factors[[c for c in FACTOR_NAMES if c in inputs.factors.columns]].rename(columns=FACTOR_NAMES)
    if "rf" not in fac.columns:
        fac = fac.assign(rf=float("nan"))
    _create(con, "factors", fac.rename_axis("date").reset_index(),
            "CAST(date AS DATE) AS date, " + ", ".join(f"CAST({c} AS DOUBLE) AS {c}" for c in fac.columns))
    ev = pd.DataFrame(
        {
            "event_id": [e.event_id for e in inputs.events],
            "announce_date": pd.to_datetime([e.announce_date for e in inputs.events]),
            "label": [e.label for e in inputs.events],
            "direction": [e.direction for e in inputs.events],
            "anticipated": [e.anticipated for e in inputs.events],
            "confounded": [e.confounded for e in inputs.events],
        }
    )
    _create(con, "events", ev, "CAST(event_id AS VARCHAR) AS event_id, CAST(announce_date AS DATE) AS announce_date, "
                               "CAST(label AS VARCHAR) AS label, CAST(direction AS VARCHAR) AS direction, "
                               "CAST(anticipated AS BOOLEAN) AS anticipated, CAST(confounded AS BOOLEAN) AS confounded")
    for name, frame, columns in (("trade_flows", inputs.trade, TRADE_COLUMNS),
                                 ("crosswalk", inputs.crosswalk, CROSSWALK_COLUMNS),
                                 ("tariff_rates", inputs.tariffs, TARIFF_COLUMNS)):
        f, select = _typed(frame, columns)
        _create(con, name, f, select)
    w = inputs.windows
    spans = [(w.event_start, w.event_end)] + [s for s in inputs.car_windows if s != (w.event_start, w.event_end)]
    lo = w.est_start if inputs.panel_lo is None else inputs.panel_lo
    hi = max([b for _, b in spans] + [inputs.path_days[1]]) if inputs.panel_hi is None else inputs.panel_hi
    params = pd.DataFrame([{"est_start": w.est_start, "est_end": w.est_end, "event_start": w.event_start,
                            "event_end": w.event_end, "min_est_obs": w.min_est_obs,
                            "path_lo": inputs.path_days[0], "path_hi": inputs.path_days[1],
                            "panel_lo": int(lo), "panel_hi": int(hi), "z95": eventstudy.Z95}])
    _create(con, "model_params", params)
    labels = [eventstudy.Windows(w.est_start, w.est_end, a, b).label for a, b in spans]
    _create(con, "car_windows", pd.DataFrame({"window_label": labels, "event_start": [a for a, _ in spans],
                                              "event_end": [b for _, b in spans],
                                              "is_main": [i == 0 for i in range(len(spans))]}))


def build(inputs: Inputs, path: str | Path = ":memory:") -> duckdb.DuckDBPyConnection:
    """Stage the inputs and create every model view in a DuckDB database at `path`."""
    con = duckdb.connect(str(path))
    _stage(con, inputs)
    con.execute(MODELS)
    return con


def write(inputs: Inputs, path: Path = PATH) -> Path:
    """Build the warehouse file: written next to `path` first, then moved over it in one step."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    for p in (tmp, Path(str(tmp) + ".wal")):
        p.unlink(missing_ok=True)
    con = build(inputs, tmp)
    con.execute("CHECKPOINT")
    con.close()
    os.replace(tmp, path)
    return path


def connect(industry: pd.DataFrame, factors: pd.DataFrame, events: list[Event],
            path: str = ":memory:", lo: int = -260, hi: int = 20) -> duckdb.DuckDBPyConnection:
    """Load the returns and events into DuckDB and build the event panel for rel_day in [lo, hi]."""
    return build(Inputs(industry, factors, events, panel_lo=lo, panel_hi=hi), path)


def open_read_only(path: Path = PATH) -> duckdb.DuckDBPyConnection:
    """Open the warehouse file so that no statement can change it or touch other files.

    read_only refuses INSERT, UPDATE, DELETE, CREATE and DROP on the file;
    enable_external_access=false refuses COPY ... TO, ATTACH and reading or
    writing any other file; lock_configuration stops a query from turning
    either back on.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"no warehouse at {path}: run `python -m tariffstudy build --extract-only` first")
    return duckdb.connect(str(path), read_only=True,
                          config={"enable_external_access": False, "lock_configuration": True})


def query(sql: str, path: Path = PATH) -> pd.DataFrame:
    """Run one SQL statement on the warehouse file, read-only, and return the result."""
    con = open_read_only(path)
    try:
        return con.execute(sql).df()
    finally:
        con.close()


def event_panel(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute(
        "SELECT event_id, industry, date, rel_day, ret, mkt FROM event_panel "
        "ORDER BY event_id, industry, rel_day"
    ).df()


def day0(con: duckdb.DuckDBPyConnection) -> dict[str, pd.Timestamp]:
    rows = con.execute("SELECT event_id, day0 FROM event_day0").fetchall()
    return {k: pd.Timestamp(v) for k, v in rows}


def main_window(con: duckdb.DuckDBPyConnection) -> str:
    return con.execute("SELECT window_label FROM car_windows WHERE is_main").fetchone()[0]


def sql_cars(con: duckdb.DuckDBPyConnection, window: str | None = None) -> pd.DataFrame:
    """The cars view for one window (default: the main one), ordered like eventstudy.run."""
    return con.execute("SELECT * FROM cars WHERE window_label = ? ORDER BY event_id, industry",
                       [window or main_window(con)]).df()


CHECK_COLUMNS = ("alpha", "beta", "sigma", "car", "se", "ci_low", "ci_high", "raw_return", "market_return")


def max_difference(con: duckdb.DuckDBPyConnection, python_cars: pd.DataFrame) -> float:
    """Largest absolute gap between the SQL cars view and eventstudy.run's output, over every shared column.

    Raises ValueError if the two do not cover the same (event, industry) pairs.
    """
    sql = sql_cars(con).set_index(["event_id", "industry"])
    py = python_cars.set_index(["event_id", "industry"]).sort_index()
    if list(sql.index) != list(py.index):
        raise ValueError(f"SQL has {len(sql)} event-industry CARs, Python {len(py)}; the pairs differ")
    return float(max((sql[c] - py[c]).abs().max() for c in CHECK_COLUMNS))
