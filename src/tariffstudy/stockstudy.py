"""Per-company event study: each company's own stock, next to its industry portfolio.

Three CARs per company and event, all over the same windows and market as
the industry study (eventstudy.Windows, French's market return):

* own CAR: the market model fitted to the company's daily stock return
  (stocks.py). This is the company's reaction.
* industry CAR: the same model fitted to the value-weighted portfolio of the
  company's Fama-French industry, as in the main study. This is the reaction
  of every US-listed stock in the industry, the company included.
* company minus industry CAR: the market model fitted to the daily
  difference r_company - r_industry. OLS is linear in the dependent
  variable, so with the same days in both samples this CAR equals own CAR
  minus industry CAR exactly; its standard error comes from the residual
  variance of the difference, so it allows for the company and its industry
  moving together (a test checks the identity on the data).

The difference is what the company did beyond its industry. It is not a
clean firm-specific effect when the company is a large part of its own
value-weighted portfolio (Apple in Computers, for example): then the
industry CAR already contains much of the company's own move, and the
difference is pulled towards zero. The estimation-window correlation of the
company's and the industry's daily returns is reported for that reason.

Companies whose SIC code is not in French's ranges have an own CAR but no
industry CAR and no difference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import edgar, eventstudy, extract, paths, stocks, warehouse
from .events import Event

COLUMNS = ["ticker", "name", "industry", "event_id", "window", "beta", "sigma", "n_est",
           "car", "se", "t", "ci_low", "ci_high", "raw_return",
           "industry_beta", "industry_sigma", "industry_car", "industry_se", "industry_t",
           "industry_ci_low", "industry_ci_high",
           "diff_car", "diff_se", "diff_t", "diff_ci_low", "diff_ci_high", "est_corr"]


def company_industries(extract_dir=paths.EXTRACT) -> pd.DataFrame:
    """ticker, name, industry (French short name, None when the SIC code is not in the ranges)."""
    filings = edgar.load_filings(extract_dir)
    sic_map = extract.load_sic_map(extract_dir)
    rows = []
    for r in filings.itertuples():
        hit = sic_map.lookup(int(r.sic))
        rows.append({"ticker": r.ticker, "name": r.name, "industry": hit.industry.short if hit else None})
    return pd.DataFrame(rows)


def _panel(frame: pd.DataFrame, factors: pd.DataFrame, evs: list[Event],
           windows: eventstudy.Windows) -> pd.DataFrame:
    con = warehouse.connect(frame, factors, evs, lo=windows.est_start, hi=windows.event_end)
    return warehouse.event_panel(con)


def difference_returns(company: pd.DataFrame, industry: pd.DataFrame, mapping: pd.DataFrame) -> pd.DataFrame:
    """Daily r_company - r_industry for every mapped company, on days both have a return."""
    cols = {}
    for r in mapping.dropna(subset=["industry"]).itertuples():
        if r.ticker in company and r.industry in industry:
            both = pd.concat([company[r.ticker], industry[r.industry]], axis=1, join="inner").dropna()
            cols[r.ticker] = both.iloc[:, 0] - both.iloc[:, 1]
    return pd.DataFrame(cols)


def estimation_correlation(company: pd.DataFrame, industry: pd.DataFrame, mapping: pd.DataFrame,
                           panel: pd.DataFrame, windows: eventstudy.Windows) -> dict[tuple[str, str], float]:
    """Correlation of company and industry daily returns over each event's estimation window."""
    est = panel[(panel.rel_day >= windows.est_start) & (panel.rel_day <= windows.est_end)]
    ind_of = dict(zip(mapping.ticker, mapping.industry))
    out = {}
    for (event_id, ticker), g in est.groupby(["event_id", "industry"]):
        ind = ind_of.get(ticker)
        if ind is None or ind not in industry:
            continue
        days = pd.DatetimeIndex(g.date)
        a = company.loc[days, ticker].to_numpy()
        b = industry.reindex(days)[ind].to_numpy()
        ok = ~np.isnan(b)
        out[(event_id, ticker)] = float(np.corrcoef(a[ok], b[ok])[0, 1])
    return out


def run(company: pd.DataFrame, industry: pd.DataFrame, factors: pd.DataFrame, evs: list[Event],
        mapping: pd.DataFrame, windows: eventstudy.Windows = eventstudy.Windows()) -> pd.DataFrame:
    """One row per (company, event) with the own, industry and company-minus-industry CARs."""
    own_panel = _panel(company, factors, evs, windows)
    own = eventstudy.run(own_panel, windows).rename(columns={"industry": "ticker"})
    mapped = mapping.dropna(subset=["industry"])
    inds = sorted(set(mapped.industry) & set(industry.columns))
    empty = pd.DataFrame(columns=["event_id", "industry", "beta", "sigma", "car", "se", "t", "ci_low", "ci_high"])
    ind = eventstudy.run(_panel(industry[inds], factors, evs, windows), windows) if inds else empty
    diff_ret = difference_returns(company, industry, mapping)
    diff = eventstudy.run(_panel(diff_ret, factors, evs, windows), windows) if len(diff_ret.columns) else empty
    diff = diff.rename(columns={"industry": "ticker"})
    corr = estimation_correlation(company, industry, mapping, own_panel, windows)

    out = own.merge(mapping, on="ticker", how="left")
    ind = ind.rename(columns={c: f"industry_{c}" for c in ("beta", "sigma", "car", "se", "t", "ci_low", "ci_high")})
    out = out.merge(ind[["event_id", "industry"] + [c for c in ind.columns if c.startswith("industry_")]],
                    on=["event_id", "industry"], how="left")
    diff = diff.rename(columns={c: f"diff_{c}" for c in ("car", "se", "t", "ci_low", "ci_high")})
    out = out.merge(diff[["event_id", "ticker", "diff_car", "diff_se", "diff_t", "diff_ci_low", "diff_ci_high"]],
                    on=["event_id", "ticker"], how="left")
    out["est_corr"] = [corr.get((e, t), np.nan) for e, t in zip(out.event_id, out.ticker)]
    order = {t: i for i, t in enumerate(mapping.ticker)}
    out = out.sort_values(["ticker", "event_id"], key=lambda s: s.map(order) if s.name == "ticker" else s)
    return out[COLUMNS].reset_index(drop=True)


def significant(lo: pd.Series, hi: pd.Series) -> pd.Series:
    return (hi < 0) | (lo > 0)


def summary(cars: pd.DataFrame) -> dict:
    """Counts and comparisons over all company-events that have an industry CAR."""
    c = cars.dropna(subset=["industry_car", "diff_car"])
    n = len(c)
    own_sig = significant(c.ci_low, c.ci_high)
    ind_sig = significant(c.industry_ci_low, c.industry_ci_high)
    diff_sig = significant(c.diff_ci_low, c.diff_ci_high)
    pairs = c.drop_duplicates(["industry", "event_id"])
    per_company = c.groupby("ticker", sort=False).agg(est_corr=("est_corr", "median"),
                                                      sigma=("sigma", "median"),
                                                      industry_sigma=("industry_sigma", "median"))
    return {
        "n": n,
        "companies": c.ticker.nunique(),
        "events": c.event_id.nunique(),
        "own_sig": int(own_sig.sum()),
        "own_sig_neg": int((own_sig & (c.car < 0)).sum()),
        "own_sig_pos": int((own_sig & (c.car > 0)).sum()),
        "industry_sig": int(ind_sig.sum()),
        "industry_events": len(pairs),
        "industry_events_sig": int(significant(pairs.industry_ci_low, pairs.industry_ci_high).sum()),
        "diff_sig": int(diff_sig.sum()),
        "chance": 0.05 * n,
        "mean_abs_own": float(c.car.abs().mean()),
        "mean_abs_industry": float(c.industry_car.abs().mean()),
        "mean_abs_diff": float(c.diff_car.abs().mean()),
        "median_sigma_ratio": float((c.sigma / c.industry_sigma).median()),
        "corr_cars": float(np.corrcoef(c.car, c.industry_car)[0, 1]),
        "same_sign": int((np.sign(c.car) == np.sign(c.industry_car)).sum()),
        "median_est_corr": float(c.est_corr.median()),
        "per_company": per_company,
    }


def load_and_run(prefer_full: bool = True, windows: eventstudy.Windows = eventstudy.Windows(),
                 evs: list[Event] | None = None) -> pd.DataFrame:
    """Company returns from the committed extract, industry returns and market as in the main study."""
    from . import events
    ind, fac, _ = extract.load_returns(prefer_full=prefer_full)
    return run(stocks.load(), ind, fac, evs if evs is not None else events.load(), company_industries(), windows)
