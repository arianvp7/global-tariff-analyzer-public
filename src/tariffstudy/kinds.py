"""Three kinds of number, kept apart everywhere the project shows one.

* historical result (tag "reported"): a value recorded in a source and
  carried over as recorded, or counted or divided from such values without a
  fitted model: daily returns, trade flows, tariff rates, filing figures,
  numbers of events, industries and days;
* statistical estimate (tag "estimate"): produced here by a statistical model
  fitted to those past data: alphas, betas, abnormal returns, CARs, standard
  errors, intervals, t and p values, slopes, rank correlations, placebo
  percentiles. Each describes a reaction that already happened;
* hypothetical scenario (tag "scenario"): a what-if for a tariff that has not
  been announced, built from past estimates (scenario.py). No market has
  reacted to it.

The short tags stay the machine-readable keys (the data-tag attribute of the
HTML pages, the tag column of the scenario CSVs); readers see the labels.
Every page carries the key below, with the statement that the project is not
a stock prediction system, and `write_csv_kinds` labels every column of every
CSV the build writes, failing the build when a column has no label.
"""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd

TAGS = ("reported", "estimate", "scenario")

LABELS = {
    "reported": "historical result",
    "estimate": "statistical estimate",
    "scenario": "hypothetical scenario",
}

MEANINGS = {
    "reported": "a value recorded in a source (returns, trade flows, tariff rates, filings), "
                "or counted or divided from such values without a fitted model",
    "estimate": "produced here by a statistical model fitted to past data (CARs, intervals, "
                "slopes, test statistics); it describes a reaction that already happened",
    "scenario": "a what-if for a tariff that has not been announced, built from past estimates; "
                "no market has reacted to it",
}

NOT_A_PREDICTION = (
    "This is not a stock prediction system. Nothing here forecasts a stock price or return, "
    "and nothing is advice to buy or sell. The estimates describe how industry portfolios and "
    "15 stocks moved around past announcements; the scenarios show what those past reactions "
    "would imply if a hypothetical tariff worked the same way."
)

KEY_CSS = (".key{font-size:12px;color:#444;border:1px solid #d9d9d9;padding:6px 10px;margin:0 0 14px}"
           ".key p{margin:2px 0}")


def label(tag: str) -> str:
    if tag not in TAGS:
        raise ValueError(tag)
    return LABELS[tag]


def badge(tag: str) -> str:
    """The visible label of a figure, column or section."""
    return f'<span class="tag">{label(tag)}</span>'


def bracket(tag: str) -> str:
    """The label as the command line prints it, e.g. [hypothetical scenario]."""
    return f"[{label(tag)}]"


def key_html() -> str:
    """The key shown at the top of every report page."""
    items = "; ".join(f"{badge(t)} {html.escape(MEANINGS[t])}" for t in TAGS)
    return (f'<div class="key" data-key="number-kinds"><p>Every number is labelled: {items}.</p>'
            f"<p><strong>{html.escape(NOT_A_PREDICTION)}</strong></p></div>")


def key_markdown() -> str:
    """The same key for results.md."""
    items = "; ".join(f"{LABELS[t]} = {MEANINGS[t]}" for t in TAGS)
    return f"Labels: {items}. {NOT_A_PREDICTION}"


# --- the CSVs of site/ ---------------------------------------------------------------------------
# For each file: the columns that only describe a row (ids, names, dates, text) and the kind of every
# other column. "*" gives the kind of every column not named (the partner columns of tariff_trend.csv).

def csv_columns() -> dict[str, tuple[set[str], dict[str, str]]]:
    from .companies import REACTION_EVENT as E   # imported here: companies imports report, which imports this

    def k(reported=(), estimate=(), scenario=()) -> dict[str, str]:
        out = {c: "reported" for c in reported}
        out.update({c: "estimate" for c in estimate})
        out.update({c: "scenario" for c in scenario})
        return out

    car = ("alpha", "beta", "sigma", "car", "se", "t", "ci_low", "ci_high")
    return {
        "car_results.csv": ({"event_id", "industry", "window"},
                            k(("n_est", "raw_return", "market_return"), car)),
        "company_cars.csv": ({"ticker", "name", "industry", "event_id", "window"},
                             k(("n_est", "raw_return"),
                               ("beta", "sigma", "car", "se", "t", "ci_low", "ci_high",
                                "industry_beta", "industry_sigma", "industry_car", "industry_se", "industry_t",
                                "industry_ci_low", "industry_ci_high", "diff_car", "diff_se", "diff_t",
                                "diff_ci_low", "diff_ci_high", "est_corr"))),
        "company_profiles.csv": ({"ticker", "name", "cik", "sic", "sic_description", "industry", "filing_date",
                                  "fiscal_year_end", "geographic_revenue", "revenue_tag", "url"},
                                 k(("us_revenue_share", "words", "tariff_sentences", "tariff_sentences_item_1a",
                                    "tariff_risk_quotes", "quantified_tariff_quotes",
                                    f"industry_china_import_share_{E}"),
                                   (f"industry_car_{E}", f"own_car_{E}", f"own_minus_industry_car_{E}"))),
        "company_quotes.csv": ({"ticker", "kind", "quote", "text_file", "url"}, {}),
        "data_quality.csv": ({"check", "rule", "status", "note"}, k(("rows_checked", "failures"))),
        "dollar_event_moves.csv": ({"event_id", "start_date", "end_date"}, k(("start", "end", "change"))),
        "event_days.csv": ({"event_id", "day0", "window", "label"}, {}),
        "exposure_scores.csv": ({"event_id", "event_date", "industry", "data_year"},
                                k(("imports_usd", "exports_usd", "china_imports_usd", "china_exports_usd",
                                   "import_share", "export_share", "china_import_share", "china_export_share",
                                   "china_trade_share"))),
        "nonparametric_results.csv": ({"model", "window", "event_id", "signed"},
                                      k(("n",), ("mean_car", "t_bmp", "p_bmp", "t_kp", "p_kp", "rank_t", "rank_p",
                                                 "n_positive", "p_hat", "sign_z", "sign_p"))),
        "outofsample_results.csv": ({"comparison", "sign", "events_2018_2019", "events_2025", "exact"},
                                    k(("n_industries", "n_perm", "n_boot", "top_n"),
                                      ("rho", "rho_ci_low", "rho_ci_high", "p_perm", "pearson", "bottom_overlap",
                                       "bottom_overlap_chance"))),
        "partner_comparison.csv": ({"partner_code", "partner_iso", "partner", "named_actions",
                                    "all_partner_actions", "map_iso", "status"},
                                   k(("imports_2017", "imports_2024", "exports_2017", "exports_2024",
                                      "total_2017", "balance_2017", "import_share_2017", "total_2024",
                                      "balance_2024", "import_share_2024", "import_change", "n_named",
                                      "n_all_partner"))),
        "partner_map_join.csv": ({"partner_code", "partner_iso", "partner", "map_iso", "status"}, {}),
        "placebo_band.csv": ({"rel_day"}, k(estimate=("p2_5", "p97_5"))),
        "placebo_days.csv": ({"date", "position", "base_year"},
                             k(("n_candidates", "n_industries"), ("spread", "n_sig"))),
        "placebo_results.csv": ({"event_id", "base_year"},
                                k(("n_placebo",),
                                  ("spread", "placebo_spread_p2_5", "placebo_spread_p97_5", "spread_percentile",
                                   "spread_share_as_extreme", "n_sig", "placebo_n_sig_median", "placebo_n_sig_p95",
                                   "n_sig_percentile", "n_sig_share_at_least"))),
        "pooled_test_results.csv": ({"event_id", "group", "signed"},
                                    k(("n",), ("mean_car", "mean_scar", "sd_scar", "t_bmp", "p_bmp", "rbar",
                                               "kp_factor", "t_kp", "p_kp", "scar_ci_low", "scar_ci_high", "n_sig",
                                               "count_p"))),
        "robustness_results.csv": ({"check", "window", "sample", "measure", "dropped", "model"},
                                   k(("n_events", "n_clusters", "n_industry_events"),
                                     ("spread", "spread_ci_low", "spread_ci_high", "n_negative", "slope",
                                      "slope_ci_low", "slope_ci_high", "slope_p", "n_sig", "lead_spread"))),
        "scenario_by_event_count.csv": ({"events", "tag"},
                                        k(("n_events",), (), ("mean", "sd", "multiplier", "low", "high", "width"))),
        "scenario_results.csv": ({"scenario_id", "label", "partner", "chapters", "base_year", "events",
                                  "industry_rank", "industry", "tag"},
                                 k(("imports_usd", "covered_imports_usd", "exposure", "n_events"), (),
                                   ("rate_pp", "central", "low", "high", "past_low", "past_high"))),
        "slope_results.csv": ({"event_id", "measure", "se_type"},
                              k(("n_obs", "n_events", "n_clusters"),
                                ("slope", "se", "t", "p", "ci_low", "ci_high", "se_hc1", "r2", "t_hc1"))),
        "spread_paths.csv": ({"event_id", "rel_day"}, k(estimate=("high", "low", "spread"))),
        "spread_results.csv": ({"event_id", "measure"},
                               k(("n_high", "n_low", "n_events"),
                                 ("car_high", "car_low", "spread", "ci_low", "ci_high", "n_negative"))),
        "tariff_trend.csv": ({"year"}, {"*": "reported"}),
    }


KINDS_CSV = "number_kinds.csv"


def csv_kinds(site: Path) -> pd.DataFrame:
    """One row per column of every CSV in `site`: its kind, or "describes the row".

    Raises ValueError for a CSV or a column that has no entry, and for an entry naming
    a column the file does not have, so the build cannot write an unlabelled number."""
    table = csv_columns()
    rows, problems = [], []
    for path in sorted(site.glob("*.csv")):
        if path.name == KINDS_CSV:
            continue
        if path.name not in table:
            problems.append(f"{path.name}: no entry")
            continue
        describe, kinds = table[path.name]
        cols = list(pd.read_csv(path, nrows=0).columns)
        for c in cols:
            tag = "" if c in describe else kinds.get(c, kinds.get("*"))
            if tag is None:
                problems.append(f"{path.name}: column {c} has no label")
                continue
            rows.append({"file": path.name, "column": c, "tag": tag,
                         "label": LABELS[tag] if tag else "describes the row"})
        problems += [f"{path.name}: {c} is not a column" for c in (describe | set(kinds)) - set(cols) - {"*"}]
    if problems:
        raise ValueError("; ".join(problems))
    return pd.DataFrame(rows, columns=["file", "column", "tag", "label"])


def write_csv_kinds(site: Path) -> Path:
    path = site / KINDS_CSV
    csv_kinds(site).to_csv(path, index=False)
    return path
