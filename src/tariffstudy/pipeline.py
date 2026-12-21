"""End-to-end run: data -> warehouse -> event study -> static site."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import (comtrade, companies, context, crosswalk, eventstudy, events, exposure, extract, kinds, nonparametric,
               outofsample, partner_page, paths, placebo, pooled, quality, regression, report, robustness, scenario, spread, stocks, stockstudy, warehouse, wits)

LEAD_EVENT = "E11"  # first screen: the 2025-04-02 reciprocal tariff order


@dataclass
class RunResult:
    results: pd.DataFrame
    summaries: list[report.EventSummary]
    data_label: str
    spread: pd.DataFrame | None = None        # per-event and pooled high-minus-low rows
    groups: pd.DataFrame | None = None        # tercile membership per event
    group_paths: pd.DataFrame | None = None   # mean CAR path of high and low groups
    slopes: pd.DataFrame | None = None        # per-event and pooled CAR-on-exposure slopes
    placebo_days: pd.DataFrame | None = None  # spread and significant count on each placebo day
    placebo: pd.DataFrame | None = None       # where each real value falls among the placebo days
    placebo_band: pd.DataFrame | None = None  # middle 95% of placebo spread paths, lead event's period
    robustness: pd.DataFrame | None = None    # pooled spread and slope per window, sample and left-out event
    outofsample: pd.DataFrame | None = None   # 2018-2019 sensitivity vs 2025 reaction, Spearman rho
    pooled: pd.DataFrame | None = None        # BMP and Kolari-Pynnonen tests per event and pooled
    nonparametric: pd.DataFrame | None = None  # parametric t beside rank and sign tests, per model, window, event
    context: context.Context | None = None    # WITS tariff rates and the FRED dollar index
    stocks: pd.DataFrame | None = None        # own-stock, industry and difference CARs of the 15 companies


def run(prefer_full: bool = True, windows: eventstudy.Windows = eventstudy.Windows(),
        measure: str = spread.DEFAULT_MEASURE, with_spread: bool = True,
        lead: str = LEAD_EVENT) -> RunResult:
    ind, fac, label = extract.load_returns(prefer_full=prefer_full)
    evs = events.load()
    longest = max(b for _, b in robustness.ALT_WINDOWS)
    hi = max(windows.event_end, eventstudy.PATH_DAYS[1], longest) if with_spread else windows.event_end
    con = warehouse.connect(ind, fac, evs, lo=windows.est_start, hi=hi)
    panel = eventstudy.add_factors(warehouse.event_panel(con), fac)   # Mkt-RF, SMB, HML, RF for the ff3 model
    day0 = warehouse.day0(con)
    results = eventstudy.run(panel, windows)
    summaries = [
        report.summarize(e, day0[e.event_id], results[results.event_id == e.event_id])
        for e in evs
    ]
    r = RunResult(results, summaries, label)
    r.outofsample = outofsample.table(results, evs)
    if with_spread:
        scores = exposure_scores()
        r.spread, r.groups = spread.table(results, scores, measure)
        dates = {k: v.date().isoformat() for k, v in day0.items()}
        r.slopes = regression.table(results, scores, measure, dates=dates)
        r.group_paths = spread.group_paths(eventstudy.car_paths(panel, windows), r.groups)
        cal = placebo.calendar(ind, fac)
        r.placebo_days = placebo.run_placebos(cal, evs, scores, measure, windows)
        r.placebo = placebo.compare(r.placebo_days, evs, r.spread, results)
        lead_base = int(r.placebo.set_index("event_id").loc[lead, "base_year"])
        r.placebo_band = placebo.band(r.placebo_days, lead_base)
        model_cars = {m: eventstudy.run(panel, windows, m) for m in robustness.ALT_MODELS}
        r.robustness = robustness.table(panel, scores, evs, dates, measure, base=windows, lead=lead,
                                        base_cars=results, model_cars=model_cars)
        known = {(m, windows.label): c for m, c in model_cars.items()} | {("market", windows.label): results}
        r.nonparametric = nonparametric.table(panel, evs, robustness.windows(windows), cars=known)
    r.pooled = pooled.table(results, pooled.residuals(panel, windows), evs, r.groups)
    r.context = context.build(day0)
    if stocks.available():  # Yahoo returns are local only (licence), so a fresh clone runs without them
        r.stocks = stockstudy.run(stocks.load(), ind, fac, evs, stockstudy.company_industries(), windows)
    return r


def warehouse_inputs(prefer_full: bool = True, windows: eventstudy.Windows = eventstudy.Windows()) -> warehouse.Inputs:
    """Everything the DuckDB warehouse stages: returns, factors, events, trade flows, crosswalk, tariff rates."""
    ind, fac, _ = extract.load_returns(prefer_full=prefer_full)
    hs2 = comtrade.load()[0] if comtrade.available() else None
    return warehouse.Inputs(ind, fac, events.load(), trade=hs2, crosswalk=crosswalk.read(), tariffs=wits.load(),
                            windows=windows, car_windows=robustness.ALT_WINDOWS)


def write_warehouse(results: pd.DataFrame, path: Path = warehouse.PATH, prefer_full: bool = True,
                    windows: eventstudy.Windows = eventstudy.Windows()) -> tuple[Path, float]:
    """Write the warehouse file and check its SQL CARs against `results` (eventstudy.run).

    Returns (path, largest absolute gap); raises RuntimeError when a gap passes warehouse.TOLERANCE.
    """
    path = warehouse.write(warehouse_inputs(prefer_full, windows), path)
    con = warehouse.open_read_only(path)
    try:
        gap = warehouse.max_difference(con, results)
    finally:
        con.close()
    if gap > warehouse.TOLERANCE:
        raise RuntimeError(f"SQL CARs in {path} differ from the Python results by {gap:.3g}")
    return path, gap


def build(out: Path = paths.SITE, prefer_full: bool = True, lead: str = LEAD_EVENT,
          measure: str = spread.DEFAULT_MEASURE, warehouse_path: Path | None = None) -> list[Path]:
    """Run the study and write the report into `out` and the DuckDB warehouse to `warehouse_path`.

    The warehouse goes to data/warehouse.duckdb for the default report folder, and into `out` otherwise,
    so a build into a scratch folder leaves the main warehouse alone.
    """
    r = run(prefer_full=prefer_full, measure=measure, lead=lead)
    if warehouse_path is None:
        warehouse_path = warehouse.PATH if Path(out).resolve() == paths.SITE.resolve() else Path(out) / warehouse.PATH.name
    checks = quality.run(quality.load_inputs())   # the committed extract and the Comtrade download, in SQL
    written = report.write_site(out, r.summaries, r.results, r.data_label, lead,
                                spread=r.spread, groups=r.groups, group_paths=r.group_paths,
                                slopes=r.slopes, placebo=r.placebo, placebo_band=r.placebo_band,
                                robustness=r.robustness, outofsample=r.outofsample,
                                pooled=r.pooled, context=r.context, quality=quality.table(checks),
                                nonparametric=r.nonparametric)
    written.append(quality.write_csv(checks, out))
    written.append(write_warehouse(r.results, warehouse_path, prefer_full=prefer_full)[0])
    path = out / "spread_results.csv"
    r.spread.to_csv(path, index=False, float_format="%.6f")
    written.append(path)
    path = out / "spread_paths.csv"
    r.group_paths.to_csv(path, index=False, float_format="%.6f")
    written.append(path)
    path = out / "slope_results.csv"
    r.slopes.to_csv(path, index=False, float_format="%.6f")
    written.append(path)
    path = out / "placebo_results.csv"
    r.placebo.to_csv(path, index=False, float_format="%.6f")
    written.append(path)
    path = out / "placebo_days.csv"
    r.placebo_days.drop(columns="path").to_csv(path, index=False, float_format="%.6f")
    written.append(path)
    path = out / "placebo_band.csv"   # the grey band of the first chart, for the Quarto site
    r.placebo_band.to_csv(path, index=False, float_format="%.6f")
    written.append(path)
    path = out / "event_days.csv"     # day 0 of every event, for the dollar chart of the Quarto site
    pd.DataFrame([{"event_id": s.event.event_id, "day0": s.day0.date().isoformat(), "window": s.window,
                   "label": s.event.label} for s in r.summaries]).to_csv(path, index=False)
    written.append(path)
    path = out / "robustness_results.csv"
    r.robustness.to_csv(path, index=False, float_format="%.6f")
    written.append(path)
    path = out / "outofsample_results.csv"
    r.outofsample.to_csv(path, index=False, float_format="%.6f")
    written.append(path)
    path = out / "pooled_test_results.csv"
    r.pooled.to_csv(path, index=False, float_format="%.6f")
    written.append(path)
    path = out / "nonparametric_results.csv"
    r.nonparametric.to_csv(path, index=False, float_format="%.6f")
    written.append(path)
    path = out / "tariff_trend.csv"
    r.context.tariffs.to_csv(path, float_format="%.6f")
    written.append(path)
    path = out / "dollar_event_moves.csv"
    r.context.moves.to_csv(path, index=False, float_format="%.6f", date_format="%Y-%m-%d")
    written.append(path)
    written.extend(partner_page.write(out))
    labels = {e.event_id: e.label for e in events.load()}
    written.extend(companies.write(out, r.results, labels, scores=exposure_scores(), stock_cars=r.stocks))
    written.extend(scenario.write(out, r.results, exposure_scores(), labels))
    written.append(kinds.write_csv_kinds(out))   # last: labels every column of every CSV above, or fails
    return written


def event_cars(prefer_full: bool = True, windows: eventstudy.Windows = eventstudy.Windows()) -> pd.DataFrame:
    """CARs of every industry and event, without the exposure, placebo and robustness steps."""
    ind, fac, _ = extract.load_returns(prefer_full=prefer_full)
    con = warehouse.connect(ind, fac, events.load(), lo=windows.est_start, hi=windows.event_end)
    return eventstudy.run(warehouse.event_panel(con), windows)


def trade_coverage(extract_dir: Path = paths.EXTRACT,
                   table: Path = paths.CROSSWALK) -> list[crosswalk.Coverage]:
    """Share of US trade with the World mapped to an industry, per year and flow."""
    hs2, _, chapters = comtrade.load()
    frame = crosswalk.load(table, sic_map=extract.load_sic_map(extract_dir),
                           chapters=list(chapters["hs_chapter"]))
    return crosswalk.coverage(hs2, frame)


def exposure_scores(extract_dir: Path = paths.EXTRACT, table: Path = paths.CROSSWALK) -> pd.DataFrame:
    """Industry exposure scores per event, from the last trade year before each event."""
    hs2, _, chapters = comtrade.load()
    frame = crosswalk.load(table, sic_map=extract.load_sic_map(extract_dir),
                           chapters=list(chapters["hs_chapter"]))
    return exposure.for_events(events.load(), hs2, frame)


def write_exposure(out: Path = paths.SITE) -> tuple[Path, pd.DataFrame]:
    scores = exposure_scores()
    out.mkdir(parents=True, exist_ok=True)
    path = out / "exposure_scores.csv"
    scores.to_csv(path, index=False, float_format="%.6f")
    return path, scores
