"""Static HTML report: one overview page and one page per event.

Every figure and every numeric table column carries a tag saying what kind of
number it is:

* reported, shown as "historical result" - taken from a source file (for
  example the market return);
* estimate, shown as "statistical estimate" - produced by a model in this
  repo (every CAR);
* scenario, shown as "hypothetical scenario" - a what-if projection
  (scenario.py, on its own page).

(kinds.py defines the three and their labels), every figure names its source,
and every page opens with the key to the labels and the statement that this
is not a stock prediction system. Charts are plain inline SVG so these pages
need no JavaScript and no network access. The published Quarto site
(quarto_site.py) reuses these pages and puts an interactive Plotly version of
each chart (plots.py) in place of the SVG.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import comtrade
from .events import Event
from .kinds import KEY_CSS, TAGS, badge, key_html
POS = "#257de0"   # blue: positive CAR
NEG = "#ec4647"   # red: negative CAR
INK = "#191919"
INK2 = "#666666"
GRID = "#d9d9d9"
HIGH = "#f47230"  # orange: high-exposure tercile (solid line)
LOW = "#257de0"   # blue: low-exposure tercile (dashed line)
BAND = "#e3e3e3"  # grey: placebo range behind the first chart
# tariff trend lines, fixed order (checked with a colour-vision-deficiency validator;
# the lighter three sit below 3:1 contrast, so every line is labelled and has a table view)
SERIES = {"World (MFN)": "#257de0", "Canada": "#f47230", "Mexico": "#00b894", "Rep. of Korea": "#f2a600"}

SOURCE_SPREAD = (
    "Kenneth R. French Data Library returns and UN Comtrade trade by HS chapter; "
    "market-model CARs, exposure terciles and bootstrap intervals by this repo"
)

SOURCE_SLOPE = (
    "Kenneth R. French Data Library returns and UN Comtrade trade by HS chapter; "
    "market-model CARs and OLS slopes (statsmodels, HC1 and date-clustered errors) by this repo"
)

MEASURE_LABELS = {
    "china_trade_share": "share of the industry's trade (imports plus exports) that is with China",
    "china_import_share": "share of the industry's imports that come from China",
    "china_export_share": "share of the industry's exports sold to China",
    "import_share": "imports as a share of the industry's trade",
    "export_share": "exports as a share of the industry's trade",
}

SOURCE_PLACEBO = (
    "Kenneth R. French Data Library returns and UN Comtrade trade by HS chapter; "
    "market-model CARs on random non-event trading days by this repo"
)

SOURCE_ROBUST = (
    "Kenneth R. French Data Library returns and Fama/French 3 factors, and UN Comtrade trade by HS chapter; "
    "market-model, market-adjusted and three-factor CARs, exposure terciles, bootstrap intervals and OLS slopes "
    "by this repo"
)

SOURCE_NONPARAM = (
    "Kenneth R. French Data Library returns and Fama/French 3 factors; abnormal returns under three "
    "normal-return models, BMP and Kolari-Pynnonen t, Corrado rank test and generalized sign test by this repo"
)

SOURCE_OOS = (
    "Kenneth R. French Data Library returns; market-model CARs, Spearman rank correlation "
    "and permutation p-values by this repo"
)

SOURCE_POOLED = (
    "Kenneth R. French Data Library returns and UN Comtrade trade by HS chapter; market-model CARs, "
    "BMP standardized test and Kolari-Pynnonen adjustment by this repo"
)

SOURCE_TARIFF = (
    "World Bank WITS, UNCTAD TRAINS (US tariff schedule, datatype reported); "
    "simple averages of HS 6-digit product rates over HS chapters and years by this repo"
)

SOURCE_DOLLAR = (
    "Board of Governors of the Federal Reserve System, Nominal Broad U.S. Dollar Index "
    "(DTWEXBGS), via FRED, Federal Reserve Bank of St. Louis"
)

SOURCE_QUALITY = (
    "SQL checks by this repo (quality.py) on the committed extract (French Data Library returns and factors, "
    "events.csv, WITS/TRAINS rates, data/manifest.json) and the UN Comtrade download"
)

SOURCE_RETURNS = (
    "Kenneth R. French Data Library, 49 Industry Portfolios (daily, value-weighted) "
    "and Fama/French factors; market-model estimates by this repo"
)

CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;color:#191919;max-width:980px;margin:24px auto;padding:0 16px;line-height:1.45}
h1{font-size:24px;margin:0 0 4px}h2{font-size:18px;margin-top:28px}
.sub{color:#666;margin:0 0 16px}
.tag{display:inline-block;font-size:11px;padding:1px 6px;border-radius:8px;border:1px solid #999;color:#444;margin-left:6px;vertical-align:middle}
.finding{background:#f4f6f8;border-left:4px solid #666;padding:10px 14px;margin:12px 0}
table{border-collapse:collapse;font-size:13px;width:100%}
th,td{padding:4px 8px;border-bottom:1px solid #e3e3e3;text-align:left}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
figure{margin:12px 0}figcaption{font-size:12px;color:#666;margin-top:4px}
svg text{font-family:inherit}
.bar:hover{opacity:.75}
a{color:#1a5fb4}
.nw{white-space:nowrap}
""" + KEY_CSS


@dataclass(frozen=True)
class EventSummary:
    event: Event
    day0: pd.Timestamp
    window: str
    market_return: float
    median_car: float
    n_industries: int
    n_sig_neg: int
    n_sig_pos: int


def summarize(event: Event, day0: pd.Timestamp, res: pd.DataFrame) -> EventSummary:
    sig_neg = int((res.ci_high < 0).sum())
    sig_pos = int((res.ci_low > 0).sum())
    return EventSummary(event, day0, res.window.iloc[0], float(res.market_return.iloc[0]),
                        float(res.car.median()), len(res), sig_neg, sig_pos)


def pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:+.{digits}f}%"


def finding_sentence(s: EventSummary) -> str:
    """Plain statement of what was and was not found for one event."""
    flagged = s.n_sig_neg + s.n_sig_pos
    chance = 0.05 * s.n_industries
    text = (
        f"Over trading days {s.window} from {s.day0.date()}, {flagged} of {s.n_industries} "
        f"industries had a cumulative abnormal return whose 95% interval excludes zero "
        f"({s.n_sig_neg} negative, {s.n_sig_pos} positive). With {s.n_industries} industries "
        f"tested at the 5% level, about {chance:.1f} would be flagged by chance alone. "
    )
    if flagged <= 2 * chance:
        text += "This is not clearly more than chance, so it is reported as no clear industry pattern."
    else:
        text += "That is more than chance would produce, but each industry result is an estimate, not proof."
    return text


def car_chart(res: pd.DataFrame, title: str) -> str:
    """Horizontal bars of CAR per industry with 95% interval whiskers (inline SVG)."""
    res = res.sort_values("car").reset_index(drop=True)
    row_h, top, left, right, width = 15, 50, 70, 20, 900
    plot_w = width - left - right
    height = top + row_h * len(res) + 30
    lo = min(res.ci_low.min(), 0.0)
    hi = max(res.ci_high.max(), 0.0)
    pad = (hi - lo) * 0.10 or 0.01  # room for the value labels
    lo, hi = lo - pad, hi + pad

    def x(v: float) -> float:
        return left + (v - lo) / (hi - lo) * plot_w

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" '
        f'role="img" aria-label="{html.escape(title)}">',
        f'<text x="{left}" y="16" font-size="13" fill="{INK}">{html.escape(title)}</text>',
    ]
    step = _nice_step(hi - lo)
    t = (lo // step + 1) * step
    while t < hi:
        parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{height - 26}" stroke="{GRID}" stroke-width="1"/>')
        for ty in (top - 12, height - 10):  # axis labels above and below the bars
            parts.append(f'<text x="{x(t):.1f}" y="{ty}" font-size="11" fill="{INK2}" text-anchor="middle">{_tick(t)}</text>')
        t += step
    zero = x(0.0)
    parts.append(f'<line x1="{zero:.1f}" x2="{zero:.1f}" y1="{top - 6}" y2="{height - 26}" stroke="{INK}" stroke-width="1"/>')
    labelled = set(range(3)) | set(range(len(res) - 3, len(res)))
    for i, r in res.iterrows():
        y = top + i * row_h
        cy = y + row_h / 2
        color = POS if r.car >= 0 else NEG
        x0, x1 = sorted((zero, x(r.car)))
        tip = (f"{r.industry}: CAR {pct(r.car)} (95% CI {pct(r.ci_low)} to {pct(r.ci_high)}), "
               f"t = {r.t:.2f}, beta = {r.beta:.2f}")
        parts.append(f'<g class="bar"><title>{html.escape(tip)}</title>')
        parts.append(f'<rect x="{left}" y="{y}" width="{plot_w}" height="{row_h}" fill="transparent"/>')
        parts.append(f'<rect x="{x0:.1f}" y="{y + 3}" width="{max(x1 - x0, 1):.1f}" height="{row_h - 6}" rx="2" fill="{color}"/>')
        parts.append(f'<line x1="{x(r.ci_low):.1f}" x2="{x(r.ci_high):.1f}" y1="{cy}" y2="{cy}" stroke="{INK2}" stroke-width="1"/>')
        parts.append(f'<text x="{left - 6}" y="{cy + 4}" font-size="11" fill="{INK}" text-anchor="end">{html.escape(r.industry)}</text>')
        if i in labelled:
            # label just beyond the interval whisker, on the side the bar points to
            if r.car < 0:
                lx, anchor = x(r.ci_low) - 4, "end"
            else:
                lx, anchor = x(r.ci_high) + 4, "start"
            parts.append(f'<text x="{lx:.1f}" y="{cy + 4}" font-size="11" fill="{INK}" text-anchor="{anchor}">{pct(r.car, 1)}</text>')
        parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts)


def path_chart(paths: pd.DataFrame, title: str, band: pd.DataFrame | None = None) -> str:
    """Two lines: mean CAR path of the high and low exposure groups by trading day (inline SVG).

    `paths` has rel_day, high, low, spread for one event. High is a solid
    orange line, low a dashed blue line; both are labelled at their right end
    and in a legend, and each day has a hover column with the three values.

    `band` (rel_day, p2_5, p97_5) is the middle 95% of high-minus-low gaps on
    placebo days. It is drawn in grey around the low line (low + p2_5 to
    low + p97_5): where the high line leaves the band, the gap between the
    two groups is larger than on 95% of non-event days.
    """
    paths = paths.sort_values("rel_day").reset_index(drop=True)
    if band is not None:
        paths = paths.merge(band, on="rel_day", how="left")
        paths["band_lo"] = paths.low + paths.p2_5
        paths["band_hi"] = paths.low + paths.p97_5
    width, height, left, right, top, bottom = 900, 340, 60, 130, 56, 40
    plot_w, plot_h = width - left - right, height - top - bottom
    d0, d1 = int(paths.rel_day.min()), int(paths.rel_day.max())
    cols = [paths.high, paths.low] + ([paths.band_lo, paths.band_hi] if band is not None else [])
    vals = pd.concat(cols)
    lo, hi = min(vals.min(), 0.0), max(vals.max(), 0.0)
    pad = (hi - lo) * 0.08 or 0.01
    lo, hi = lo - pad, hi + pad

    def x(d: float) -> float:
        return left + (d - d0) / (d1 - d0) * plot_w

    def y(v: float) -> float:
        return top + (hi - v) / (hi - lo) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" '
        f'role="img" aria-label="{html.escape(title)}">',
        f'<text x="{left}" y="16" font-size="13" fill="{INK}">{html.escape(title)}</text>',
    ]
    # legend, above the plot
    lx = left
    for name, color, dash in (("High exposure (top third)", HIGH, ""), ("Low exposure (bottom third)", LOW, ' stroke-dasharray="6 4"')):
        parts.append(f'<line x1="{lx}" x2="{lx + 24}" y1="36" y2="36" stroke="{color}" stroke-width="2"{dash}/>')
        parts.append(f'<text x="{lx + 30}" y="40" font-size="12" fill="{INK}">{name}</text>')
        lx += 230
    if band is not None:
        parts.append(f'<rect x="{lx}" y="30" width="24" height="12" fill="{BAND}"/>')
        parts.append(f'<text x="{lx + 30}" y="40" font-size="12" fill="{INK}">Placebo range for the high line</text>')
        upper = " ".join(f"{x(r.rel_day):.1f},{y(r.band_hi):.1f}" for r in paths.itertuples())
        lower = " ".join(f"{x(r.rel_day):.1f},{y(r.band_lo):.1f}" for r in paths[::-1].itertuples())
        parts.append(f'<polygon points="{upper} {lower}" fill="{BAND}" stroke="none"/>')
    step = _nice_step(hi - lo)
    t = (lo // step + 1) * step
    while t < hi:
        parts.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{left - 6}" y="{y(t) + 4:.1f}" font-size="11" fill="{INK2}" text-anchor="end">{_tick(t, 0 if step >= 0.01 else 1)}</text>')
        t += step
    parts.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y(0):.1f}" y2="{y(0):.1f}" stroke="{INK}" stroke-width="1"/>')
    parts.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{top}" y2="{top + plot_h}" stroke="{INK2}" stroke-width="1" stroke-dasharray="3 3"/>')
    parts.append(f'<text x="{x(0) + 4:.1f}" y="{top + 12}" font-size="11" fill="{INK2}">day 0</text>')
    for d in range(d0, d1 + 1):
        parts.append(f'<text x="{x(d):.1f}" y="{height - bottom + 16}" font-size="11" fill="{INK2}" text-anchor="middle">{d:+d}</text>')
    parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{height - 6}" font-size="11" fill="{INK2}" text-anchor="middle">trading days from the announcement (CAR set to 0 at the close of day -1)</text>')
    for col, color, dash in (("low", LOW, ' stroke-dasharray="6 4"'), ("high", HIGH, "")):
        pts = " ".join(f"{x(r.rel_day):.1f},{y(getattr(r, col)):.1f}" for r in paths.itertuples())
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2"{dash} stroke-linejoin="round"/>')
        for r in paths.itertuples():
            parts.append(f'<circle cx="{x(r.rel_day):.1f}" cy="{y(getattr(r, col)):.1f}" r="4" fill="{color}" stroke="#ffffff" stroke-width="2"/>')
    # direct labels at the right end, nudged apart if they would overlap
    end = paths.iloc[-1]
    ys = {"high": y(end.high), "low": y(end.low)}
    if abs(ys["high"] - ys["low"]) < 14:
        mid = (ys["high"] + ys["low"]) / 2
        upper, lower = ("high", "low") if end.high >= end.low else ("low", "high")
        ys[upper], ys[lower] = mid - 7, mid + 7
    for col, name in (("high", "High"), ("low", "Low")):
        parts.append(f'<text x="{x(d1) + 8:.1f}" y="{ys[col] + 4:.1f}" font-size="11" fill="{INK}">{name} {pct(end[col], 1)}</text>')
    # hover columns
    half = plot_w / (d1 - d0) / 2
    for r in paths.itertuples():
        tip = (f"Day {r.rel_day:+d}: high {pct(r.high)}, low {pct(r.low)}, "
               f"high minus low {pct(r.spread)}")
        if band is not None:
            tip += f"; placebo gaps, middle 95%: {pct(r.p2_5)} to {pct(r.p97_5)}"
        parts.append(f'<g class="bar"><title>{html.escape(tip)}</title>'
                     f'<rect x="{x(r.rel_day) - half:.1f}" y="{top}" width="{2 * half:.1f}" height="{plot_h}" fill="transparent"/></g>')
    parts.append("</svg>")
    return "\n".join(parts)


def spread_rows(spread: pd.DataFrame, labels: dict[str, str]) -> str:
    out = []
    for r in spread.itertuples():
        name = "All events (pooled, equal weight per event)" if r.event_id == "pooled" else r.event_id
        link = name if r.event_id == "pooled" else f'<a href="{r.event_id}.html">{r.event_id}</a>'
        out.append(f"<tr><td>{link}</td><td>{html.escape(labels.get(r.event_id, ''))}</td>"
                   f"<td class=num>{pct(r.car_high)}</td><td class=num>{pct(r.car_low)}</td>"
                   f"<td class=num>{pct(r.spread)}</td><td class=num>{pct(r.ci_low)} to {pct(r.ci_high)}</td></tr>")
    return "".join(out)


def spread_section(spread: pd.DataFrame, groups: pd.DataFrame, group_paths: pd.DataFrame,
                   summaries: list[EventSummary], lead: str, band: pd.DataFrame | None = None,
                   n_placebo: int | None = None) -> str:
    """First-screen block: high vs low exposure CAR paths for the lead event and the spread table."""
    from . import spread as spread_mod  # local import: spread does not depend on report

    lead_s = next(s for s in summaries if s.event.event_id == lead)
    measure = spread.measure.iloc[0]
    by_id = spread.set_index("event_id")
    lead_paths = group_paths[group_paths.event_id == lead]
    g = groups[groups.event_id == lead]
    high = ", ".join(g[g.group == "high"].sort_values("exposure", ascending=False).industry)
    low = ", ".join(g[g.group == "low"].sort_values("exposure").industry)
    labels = {s.event.event_id: s.event.label for s in summaries}
    chart = path_chart(lead_paths, f"{lead}: average CAR of high- and low-exposure industries, "
                                   f"days -5 to +5 around {lead_s.day0.date()}", band)
    rows = lead_paths.sort_values("rel_day")
    last = rows.iloc[-1]
    if band is not None:
        rows = rows.merge(band, on="rel_day", how="left")
    path_rows = "".join(f"<tr><td class=num>{r.rel_day:+d}</td><td class=num>{pct(r.high)}</td>"
                        f"<td class=num>{pct(r.low)}</td><td class=num>{pct(r.spread)}</td>"
                        + (f"<td class=num>{pct(r.p2_5)} to {pct(r.p97_5)}</td>" if band is not None else "")
                        + "</tr>" for r in rows.itertuples())
    band_th = th("Placebo high minus low, middle 95%", "estimate", True) if band is not None else ""
    band_note = ("" if band is None else
                 f" Grey band: the low line plus the middle 95% of high-minus-low gaps on {n_placebo} random "
                 f"trading days of the same period with no listed event within 10 trading days (placebo days); "
                 f"where the high line is outside it, the gap is larger than on 95% of those days.")
    return f"""
<h2>High versus low trade exposure: {html.escape(lead)} {html.escape(lead_s.event.label)}</h2>
<div class="finding" data-tag="estimate">{badge("estimate")} {html.escape(spread_mod.summary_line(by_id.loc[lead].to_dict() | {'event_id': lead}, lead_s.window))}<br>
{html.escape(spread_mod.summary_line(by_id.loc['pooled'].to_dict() | {'event_id': 'pooled'}, lead_s.window))}<br>
{html.escape(f"Over the longer window, days 0 to {last.rel_day:+d}, the {lead} gap is {pct(last.spread)} (no interval computed for it).")}</div>
{figure(chart, "estimate", SOURCE_SPREAD, f"Exposure = {MEASURE_LABELS.get(measure, measure)}, from the last full trade year before the event. High = top third of the industries with trade ({high}); low = bottom third ({low}). Lines are equal-weighted averages of industry CARs. Industry portfolios, not individual stocks." + band_note, chart=f"paths:{lead}")}
<details><summary>Table view of the chart</summary>
<table data-source="{html.escape(SOURCE_SPREAD)}"><thead><tr>{th('Day', num=True)}{th('High exposure CAR', 'estimate', True)}{th('Low exposure CAR', 'estimate', True)}{th('High minus low', 'estimate', True)}{band_th}</tr></thead><tbody>{path_rows}</tbody></table>
</details>
<h3>High-minus-low CAR over days {html.escape(lead_s.window)}, every event</h3>
<table data-source="{html.escape(SOURCE_SPREAD)}"><thead><tr>{th('Event')}{th('Action')}{th('High exposure CAR', 'estimate', True)}{th('Low exposure CAR', 'estimate', True)}{th('High minus low', 'estimate', True)}{th('95% bootstrap interval', 'estimate', True)}</tr></thead>
<tbody>{spread_rows(spread, labels)}</tbody></table>
<p class="sub">Per-event intervals redraw industries within each third; the pooled interval redraws whole events,
because all industries on one day share the same news. 2,000 draws, fixed seed.</p>
"""


def placebo_section(pl: pd.DataFrame, summaries: list[EventSummary], lead: str) -> str:
    """Where each real spread and significant-industry count falls among placebo days."""
    from . import placebo as placebo_mod  # local import: placebo does not depend on report

    lead_s = next(s for s in summaries if s.event.event_id == lead)
    labels = {s.event.event_id: s.event.label for s in summaries}
    by_id = pl.set_index("event_id")
    rows = []
    for r in pl.itertuples():
        pooled = r.event_id == "pooled"
        name = "All events (pooled)" if pooled else f'<a href="{r.event_id}.html">{r.event_id}</a>'
        rows.append(f"<tr><td>{name}</td><td>{html.escape(labels.get(r.event_id, ''))}</td>"
                    f"<td class=num>{pct(r.spread)}</td>"
                    f"<td class=num>{pct(r.placebo_spread_p2_5)} to {pct(r.placebo_spread_p97_5)}</td>"
                    f"<td class=num>{r.spread_percentile:.1f}</td>"
                    f"<td class=num>{r.spread_share_as_extreme * 100:.1f}%</td>"
                    f"<td class=num>{int(r.n_sig)}</td><td class=num>{r.placebo_n_sig_median:.0f}</td>"
                    f"<td class=num>{r.n_sig_share_at_least * 100:.1f}%</td>"
                    f"<td class=num>{int(r.n_placebo)}</td></tr>")
    lines = [placebo_mod.summary_line(by_id.loc[k].to_dict() | {"event_id": k}, lead_s.window)
             for k in (lead, "pooled")]
    return f"""
<h2>Placebo dates: how unusual are these numbers on ordinary days?</h2>
<div class="finding" data-tag="estimate">{badge("estimate")} {'<br>'.join(html.escape(x) for x in lines)}</div>
<p>All industries on one day share the same market-wide and sector news, so the per-industry intervals and the
per-event bootstrap overstate how much evidence a single day gives. As an honest benchmark the same calculation
(market model, CAR over days {html.escape(lead_s.window)}, exposure thirds) is run on random trading days of the same
years as the events (2018-2019 or 2025), at least {placebo_mod.EXCLUDE + 1} trading days away from every listed event.
Percentile = share of placebo days with a spread at or below the real one. "As far from zero" is a two-sided
placebo p-value. The pooled row compares the average of the 12 real spreads, and the total count of significant
industry-events, with {int(by_id.loc['pooled', 'n_placebo']):,} draws of one placebo day per event.</p>
<table data-source="{html.escape(SOURCE_PLACEBO)}"><thead><tr>{th('Event')}{th('Action')}{th('High minus low', 'estimate', True)}{th('Placebo spreads, middle 95%', 'estimate', True)}{th('Percentile', 'estimate', True)}{th('Placebos as far from zero', 'estimate', True)}{th('Significant industries', 'estimate', True)}{th('Placebo median', 'estimate', True)}{th('Placebos as high or higher', 'estimate', True)}{th('Placebo days or draws', 'reported', True)}</tr></thead>
<tbody>{''.join(rows)}</tbody></table>
"""


def pooled_section(pt: pd.DataFrame, summaries: list[EventSummary], lead: str) -> str:
    """BMP and Kolari-Pynnonen tests: every event for all industries, and the pooled rows."""
    from . import pooled as pooled_mod  # local import: pooled does not depend on report

    lead_s = next(s for s in summaries if s.event.event_id == lead)
    labels = {s.event.event_id: s.event.label for s in summaries}
    names = {"all": "all industries", "high": "most exposed third", "low": "least exposed third"}
    show = pt[(pt.group == "all") | (pt.event_id == "pooled")]

    def p(x: float) -> str:
        return "&lt; 0.001" if x < 0.001 else f"{x:.3f}"

    rows = []
    for r in show.itertuples():
        pooled = r.event_id == "pooled"
        name = "All events (pooled, signed)" if pooled else f'<a href="{r.event_id}.html">{r.event_id}</a>'
        rows.append(f"<tr><td>{name}</td><td>{html.escape(labels.get(r.event_id, ''))}</td>"
                    f"<td>{names[r.group]}</td><td class=num>{int(r.n)}</td>"
                    f"<td class=num>{pct(r.mean_car)}</td><td class=num>{r.mean_scar:+.2f}</td>"
                    f"<td class=num>{r.t_bmp:+.2f}</td><td class=num>{p(r.p_bmp)}</td>"
                    f"<td class=num>{r.rbar:.3f}</td><td class=num>{r.t_kp:+.2f}</td>"
                    f"<td class=num>{p(r.p_kp)}</td><td class=num>{int(r.n_sig)}</td>"
                    f"<td class=num>{p(r.count_p)}</td></tr>")
    by = pt.set_index(["event_id", "group"])
    keys = [(lead, "all"), ("pooled", "all")] + [("pooled", g) for g in ("high", "low") if ("pooled", g) in by.index]
    lines = [pooled_mod.summary_line(by.loc[k].to_dict() | {"event_id": k[0], "group": k[1]}, lead_s.window)
             for k in keys]
    return f"""
<h2>Pooled significance test that allows for correlated industries</h2>
<div class="finding" data-tag="estimate">{badge("estimate")} {'<br>'.join(html.escape(x) for x in lines)}</div>
<p>Counting industries whose own 95% interval excludes zero, and comparing the count with the 5% expected by
chance (last column, a binomial test), treats the industries on one day as independent. They are not. This table
tests the average reaction instead. Each CAR over days {html.escape(lead_s.window)} is divided by its own standard error
(a standardized CAR, so volatile industries do not dominate). The BMP t (Boehmer, Musumeci and Poulsen, 1991)
compares the average standardized CAR with how much the standardized CARs differ across industries on that day.
The Kolari-Pynnonen t (2010) shrinks it for the average correlation between industries' market-model residuals
over days -250 to -30: t x sqrt((1 - r) / (1 + (n - 1) r)). The pooled rows put all industry-events in one list with
de-escalations (E07, E12) multiplied by -1, treat different dates as uncorrelated, and also test the most and least
China-exposed thirds. Because the market is close to an average of the industries, the average market-model CAR
over all 49 industries is close to zero by construction; the exposure-third rows ask the sharper question.</p>
<table data-source="{html.escape(SOURCE_POOLED)}"><thead><tr>{th('Event')}{th('Action')}{th('Industries tested')}{th('Industry-events', 'reported', True)}{th('Average CAR', 'estimate', True)}{th('Average standardized CAR', 'estimate', True)}{th('BMP t', 'estimate', True)}{th('BMP p', 'estimate', True)}{th('Residual correlation', 'estimate', True)}{th('KP t', 'estimate', True)}{th('KP p', 'estimate', True)}{th('Individually significant', 'estimate', True)}{th('Count test p (assumes independence)', 'estimate', True)}</tr></thead>
<tbody>{''.join(rows)}</tbody></table>
"""


def nonparametric_section(npt: pd.DataFrame, summaries: list[EventSummary], lead: str) -> str:
    """Parametric t beside the rank and sign tests: every event under the market model, pooled under each model."""
    from . import eventstudy, nonparametric  # local import: neither depends on report

    lead_s = next(s for s in summaries if s.event.event_id == lead)
    labels = {s.event.event_id: s.event.label for s in summaries}
    win = lead_s.window
    d = npt[npt.window == win]
    show = pd.concat([d[(d.model == "market") & (d.event_id != "pooled")], d[d.event_id == "pooled"]])

    def p(x: float) -> str:
        return "&lt; 0.001" if x < 0.001 else f"{x:.3f}"

    rows = []
    for r in show.itertuples():
        pooled = r.event_id == "pooled"
        name = "All events (pooled, signed)" if pooled else f'<a href="{r.event_id}.html">{r.event_id}</a>'
        rows.append(f"<tr><td>{name}</td><td>{html.escape(labels.get(r.event_id, ''))}</td>"
                    f"<td>{html.escape(eventstudy.MODEL_LABELS[r.model])}</td><td class=num>{int(r.n)}</td>"
                    f"<td class=num>{pct(r.mean_car)}</td>"
                    f"<td class=num>{r.t_bmp:+.2f} ({p(r.p_bmp)})</td><td class=num>{r.t_kp:+.2f} ({p(r.p_kp)})</td>"
                    f"<td class=num>{r.rank_t:+.2f} ({p(r.rank_p)})</td>"
                    f"<td class=num>{int(r.n_positive)} of {int(r.n)} (expected {r.p_hat * 100:.1f}%)</td>"
                    f"<td class=num>{r.sign_z:+.2f} ({p(r.sign_p)})</td></tr>")
    by = d.set_index(["model", "event_id"])
    keys = [("market", lead)] + [(m, "pooled") for m in eventstudy.MODELS if (m, "pooled") in by.index]
    lines = [nonparametric.summary_line(by.loc[k].to_dict() | {"model": k[0], "event_id": k[1], "window": win})
             for k in keys]
    return f"""
<h2>Rank and sign tests next to the parametric t</h2>
<div class="finding" data-tag="estimate">{badge("estimate")} {'<br>'.join(html.escape(x) for x in lines)}</div>
<p>The t statistics above read a CAR against a standard error and a normal or t distribution. Daily returns have
fat tails (a few very large days), which makes those tail probabilities unreliable. The Corrado (1989) rank test
ranks each industry's abnormal returns over the estimation window (days -250 to -30) and the event window
together, and asks whether the event days rank unusually high or low on average across industries; its scale
comes from the day-by-day average rank, so it also allows for industries moving together. The generalized sign
test (Cowan 1992) counts industries with a positive CAR over days {html.escape(win)} and compares the count with
the share of positive abnormal returns each industry had in its estimation window. Neither needs normal
returns. Rows per event use the market model; the pooled rows repeat all three tests under the market model,
the market-adjusted return (R minus the market return) and the Fama-French three-factor model (market, size and
value factors), with de-escalations (E07, E12) flipped. Every window and model is in
nonparametric_results.csv.</p>
<table data-source="{html.escape(SOURCE_NONPARAM)}"><thead><tr>{th('Event')}{th('Action')}{th('Normal-return model')}{th('Industries', 'reported', True)}{th('Average CAR', 'estimate', True)}{th('BMP t (p)', 'estimate', True)}{th('KP t (p)', 'estimate', True)}{th('Rank t (p)', 'estimate', True)}{th('Positive CARs', 'estimate', True)}{th('Sign Z (p)', 'estimate', True)}</tr></thead>
<tbody>{''.join(rows)}</tbody></table>
"""


def slope_section(slopes: pd.DataFrame, summaries: list[EventSummary], lead: str) -> str:
    """Table of CAR-on-exposure slopes per event and pooled, scaled to 10 points of exposure."""
    from . import regression  # local import: regression does not depend on report

    k = regression.PER_POINTS
    lead_s = next(s for s in summaries if s.event.event_id == lead)
    labels = {s.event.event_id: s.event.label for s in summaries}
    by_id = slopes.set_index("event_id")
    measure = slopes.measure.iloc[0]
    pool = by_id.loc["pooled"]
    rows = []
    for r in slopes.itertuples():
        pooled = r.event_id == "pooled"
        name = (f"All events (pooled, event fixed effects, {int(r.n_events)} events)" if pooled
                else f'<a href="{r.event_id}.html">{r.event_id}</a>')
        p_txt = "&lt; 0.001" if r.p < 0.001 else f"{r.p:.3f}"
        rows.append(f"<tr><td>{name}</td><td>{html.escape(labels.get(r.event_id, ''))}</td>"
                    f"<td class=num>{pct(r.slope * k)}</td><td class=num>{abs(r.se * k) * 100:.2f}%</td>"
                    f"<td class=num>{pct(r.ci_low * k)} to {pct(r.ci_high * k)}</td>"
                    f"<td class=num>{p_txt}</td><td class=num>{int(r.n_obs)}</td>"
                    f"<td>{html.escape(r.se_type)}</td></tr>")
    lines = [regression.summary_line(by_id.loc[lead].to_dict() | {"event_id": lead}, lead_s.window),
             regression.summary_line(pool.to_dict() | {"event_id": "pooled"}, lead_s.window)]
    return f"""
<h2>Slope of CAR on trade exposure</h2>
<div class="finding" data-tag="estimate">{badge("estimate")} {'<br>'.join(html.escape(x) for x in lines)}</div>
<p>Each row is an ordinary least squares regression of industry CAR over days {html.escape(lead_s.window)}
on exposure ({html.escape(MEASURE_LABELS.get(measure, measure))}), using every industry with trade data,
not only the top and bottom thirds. The slope is the change in CAR when exposure is 10 percentage points higher.
Per-event errors are HC1 (robust to industries having different volatility). The pooled row has one intercept per
event, so it compares industries on the same day only, and its errors are clustered by announcement date, because
industries on one date share the same news; with {int(pool.n_clusters)} dates that interval is wide.
Ignoring the clustering (HC1) would give a standard error of {abs(pool.se_hc1 * k) * 100:.2f}% instead of
{abs(pool.se * k) * 100:.2f}%.</p>
<table data-source="{html.escape(SOURCE_SLOPE)}"><thead><tr>{th('Event')}{th('Action')}{th('Slope per 10 points', 'estimate', True)}{th('Std. error', 'estimate', True)}{th('95% interval', 'estimate', True)}{th('p', 'estimate', True)}{th('Industry-events', 'reported', True)}{th('Errors')}</tr></thead>
<tbody>{''.join(rows)}</tbody></table>
"""


def robustness_section(rob: pd.DataFrame, lead: str) -> str:
    """Pooled spread and slope for each window, flagged-event sample and left-out event."""
    from . import regression, robustness  # local import: neither depends on report

    k = regression.PER_POINTS
    names = {"window": "Window", "model": "Normal-return model", "sample": "Flagged events dropped",
             "leave one out": "One event left out"}
    base = robustness.baseline(rob)
    rows = []
    for r in rob.itertuples():
        is_base = r.Index == base.name
        what = "all events (baseline)" if is_base else html.escape(r.sample)
        dropped = r.dropped if isinstance(r.dropped, str) and r.dropped else "none"
        p_txt = "&lt; 0.001" if r.slope_p < 0.001 else f"{r.slope_p:.3f}"
        lead_txt = "dropped" if pd.isna(r.lead_spread) else pct(r.lead_spread)
        rows.append(f"<tr><td>{names[r.check]}</td><td>{html.escape(r.window)}</td><td>{what}</td>"
                    f"<td>{html.escape(dropped)}</td><td class=num>{int(r.n_events)}</td>"
                    f"<td class=num>{pct(r.spread)}</td>"
                    f"<td class=num>{pct(r.spread_ci_low)} to {pct(r.spread_ci_high)}</td>"
                    f"<td class=num>{pct(r.slope * k)}</td>"
                    f"<td class=num>{pct(r.slope_ci_low * k)} to {pct(r.slope_ci_high * k)}</td>"
                    f"<td class=num>{p_txt}</td>"
                    f"<td class=num>{int(r.n_sig)} / {int(r.n_industry_events)}</td>"
                    f"<td class=num>{lead_txt}</td></tr>")
    lines = robustness.summary_lines(rob)
    return f"""
<h2>Robustness: other windows, other normal-return models, flagged events dropped, one event left out</h2>
<div class="finding" data-tag="estimate">{badge("estimate")} {'<br>'.join(html.escape(x) for x in lines)}</div>
<p>Each row reruns the pooled high-minus-low spread and the pooled slope with one choice changed. Window rows use
all events with CARs over a different window: [-1,+1] adds the day before the announcement in case news leaked;
[0,+2] and [0,+5] give the market more days but also take in more unrelated news (for {html.escape(lead)} they
include China's retaliation on 2025-04-04). Model rows measure abnormal returns against the market-adjusted
return (R minus the market return, nothing estimated) and the Fama-French three-factor model (market, size and
value factors, so an exposure third that is mostly small or value firms is measured against what those
factors explain). Flagged rows drop the events marked in data/events.csv as anticipated
(signalled days earlier) or confounded (other trade news on day 0 or +1). The last rows drop each event in turn.
Outside the model rows the market model, exposure thirds and error types stay the same. With only 4 to 12 events per row the pooled
intervals are wide; the question is whether the sign and size hold, not whether each row is significant.</p>
<table data-source="{html.escape(SOURCE_ROBUST)}"><thead><tr>{th('Check')}{th('Window')}{th('Sample')}{th('Events dropped')}{th('Events', 'reported', True)}{th('High minus low, pooled', 'estimate', True)}{th('95% bootstrap interval', 'estimate', True)}{th('Slope per 10 points, pooled', 'estimate', True)}{th('95% interval', 'estimate', True)}{th('p', 'estimate', True)}{th('Significant industry-events', 'estimate', True)}{th(f'{lead} high minus low', 'estimate', True)}</tr></thead>
<tbody>{''.join(rows)}</tbody></table>
"""


def outofsample_section(oos: pd.DataFrame) -> str:
    """2018-2019 sensitivities against 2025 reactions: one row per comparison."""
    from . import outofsample  # local import: outofsample does not depend on report

    rows = []
    for r in oos.itertuples():
        p_txt = "&lt; 0.001" if r.p_perm < 0.001 else f"{r.p_perm:.3f}"
        rows.append(f"<tr><td>{html.escape(r.comparison)}</td><td>{html.escape(r.events_2018_2019)}</td>"
                    f"<td>{html.escape(r.events_2025)}</td><td class=num>{int(r.n_industries)}</td>"
                    f"<td class=num>{r.rho:+.3f}</td><td class=num>{p_txt}</td>"
                    f"<td class=num>{int(r.bottom_overlap)} of {int(r.top_n)}</td>"
                    f"<td class=num>{r.bottom_overlap_chance:.1f}</td></tr>")
    head = oos.iloc[0]
    lines = [outofsample.summary_line(head)]
    return f"""
<h2>Out of sample: do 2018-2019 reactions rank the 2025 reactions?</h2>
<div class="finding" data-tag="estimate">{badge("estimate")} {'<br>'.join(html.escape(x) for x in lines)}</div>
<p>For each of the 49 industries, the 2018-2019 sensitivity is its average CAR over days 0 to +1 across the
2018-2019 events, with de-escalations (E07, E12) multiplied by -1 so every CAR reads as a reaction to more
tariffs. Each comparison ranks the industries by that sensitivity and by their 2025 reaction and gives Spearman's
rank correlation (+1: the same order, 0: no relation, -1: reversed). The p-value shuffles the 2025 values across
industries {int(head.n_perm):,} times and counts how often the shuffled correlation is at least as far from zero.
The first row is the main test; the others are checks, and with seven of them one may look significant by chance.
"Most hurt" are the {int(head.top_n)} industries with the lowest 2018-2019 sensitivity; the last column is the overlap
expected by chance.</p>
<table data-source="{html.escape(SOURCE_OOS)}"><thead><tr>{th('Comparison')}{th('2018-2019 events')}{th('2025 events')}{th('Industries', 'reported', True)}{th('Spearman rho', 'estimate', True)}{th('Permutation p', 'estimate', True)}{th('Most hurt also in 2025 bottom', 'estimate', True)}{th('Chance overlap', 'estimate', True)}</tr></thead>
<tbody>{''.join(rows)}</tbody></table>
"""


def trend_chart(trend: pd.DataFrame, title: str) -> str:
    """Year-by-partner lines of the all-goods simple average tariff (inline SVG, values in percent)."""
    width, height, left, right, top, bottom = 900, 320, 60, 150, 56, 40
    plot_w, plot_h = width - left - right, height - top - bottom
    y0, y1 = int(trend.index.min()), int(trend.index.max())
    hi = float(trend.max().max()) * 1.1

    def x(v: float) -> float:
        return left + (v - y0) / (y1 - y0) * plot_w

    def y(v: float) -> float:
        return top + (hi - v) / hi * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" '
        f'role="img" aria-label="{html.escape(title)}">',
        f'<text x="{left}" y="16" font-size="13" fill="{INK}">{html.escape(title)}</text>',
    ]
    lx = left
    for name in trend.columns:
        parts.append(f'<line x1="{lx}" x2="{lx + 24}" y1="36" y2="36" stroke="{SERIES[name]}" stroke-width="2"/>')
        parts.append(f'<text x="{lx + 30}" y="40" font-size="12" fill="{INK}">{html.escape(name)}</text>')
        lx += 150
    for t in range(0, int(hi) + 1):
        parts.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y(t):.1f}" y2="{y(t):.1f}" '
                     f'stroke="{INK if t == 0 else GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{left - 6}" y="{y(t) + 4:.1f}" font-size="11" fill="{INK2}" text-anchor="end">{t}%</text>')
    for yr in range(y0, y1 + 1):
        parts.append(f'<text x="{x(yr):.1f}" y="{height - bottom + 16}" font-size="11" fill="{INK2}" '
                     f'text-anchor="middle">{yr}</text>')
    ends = {}
    for name in trend.columns:
        col = trend[name].dropna()
        pts = " ".join(f"{x(yr):.1f},{y(v):.1f}" for yr, v in col.items())
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{SERIES[name]}" stroke-width="2" stroke-linejoin="round"/>')
        for yr, v in col.items():
            parts.append(f'<circle cx="{x(yr):.1f}" cy="{y(v):.1f}" r="4" fill="{SERIES[name]}" stroke="#ffffff" stroke-width="2"/>')
        ends[name] = (col.index[-1], col.iloc[-1])
    # direct labels at each line's last year, pushed apart to at least 13px
    order = sorted(ends.items(), key=lambda kv: -kv[1][1])   # top line first
    ys: list[float] = []
    for _, (yr, v) in order:
        ys.append(max(y(v) + 4, ys[-1] + 13) if ys else y(v) + 4)
    # keep the lowest label inside the plot, pushing only the labels above it that would collide
    if ys:
        ys[-1] = min(ys[-1], top + plot_h - 6)
        for k in range(len(ys) - 2, -1, -1):
            ys[k] = min(ys[k], ys[k + 1] - 13)
    for (name, (yr, v)), ly in zip(order, ys):
        parts.append(f'<text x="{x(yr) + 8:.1f}" y="{ly:.1f}" font-size="11" fill="{INK}">'
                     f'{html.escape(name)} {v:.2f}%</text>')
    half = plot_w / (y1 - y0) / 2
    for yr, row in trend.iterrows():
        tip = f"{yr}: " + "; ".join(f"{n} {v:.2f}%" for n, v in row.dropna().items())
        parts.append(f'<g class="bar"><title>{html.escape(tip)}</title><rect x="{x(yr) - half:.1f}" y="{top}" '
                     f'width="{2 * half:.1f}" height="{plot_h}" fill="transparent"/></g>')
    parts.append("</svg>")
    return "\n".join(parts)


def dollar_chart(dollar: pd.DataFrame, day0: dict[str, pd.Timestamp], title: str,
                 start: str = "2017-01-01") -> str:
    """Daily dollar index from `start`, with a dashed line at every event's day 0 (inline SVG)."""
    d = dollar[dollar["date"] >= pd.Timestamp(start)].reset_index(drop=True)
    width, height, left, right, top, bottom = 900, 320, 60, 30, 40, 40
    plot_w, plot_h = width - left - right, height - top - bottom
    t0, t1 = d["date"].iloc[0], d["date"].iloc[-1]
    lo, hi = float(d["value"].min()), float(d["value"].max())
    pad = (hi - lo) * 0.08
    lo, hi = lo - pad, hi + pad

    def x(t: pd.Timestamp) -> float:
        return left + (t - t0) / (t1 - t0) * plot_w

    def y(v: float) -> float:
        return top + (hi - v) / (hi - lo) * plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" '
        f'role="img" aria-label="{html.escape(title)}">',
        f'<text x="{left}" y="16" font-size="13" fill="{INK}">{html.escape(title)}</text>',
    ]
    t = (int(lo) // 5 + 1) * 5
    while t < hi:
        parts.append(f'<line x1="{left}" x2="{left + plot_w}" y1="{y(t):.1f}" y2="{y(t):.1f}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{left - 6}" y="{y(t) + 4:.1f}" font-size="11" fill="{INK2}" text-anchor="end">{t}</text>')
        t += 5
    for yr in range(t0.year + (t0.month > 1 or t0.day > 7), t1.year + 1):
        tx = x(pd.Timestamp(f"{yr}-01-01"))
        parts.append(f'<text x="{tx:.1f}" y="{height - bottom + 16}" font-size="11" fill="{INK2}" text-anchor="middle">{yr}</text>')
    for event_id, d0 in day0.items():
        ex = x(pd.Timestamp(d0))
        parts.append(f'<g class="bar"><title>{html.escape(event_id)}: day 0 {pd.Timestamp(d0).date()}</title>'
                     f'<line x1="{ex:.1f}" x2="{ex:.1f}" y1="{top}" y2="{top + plot_h}" stroke="{INK2}" '
                     f'stroke-width="1" stroke-dasharray="3 3"/>'
                     f'<rect x="{ex - 3:.1f}" y="{top}" width="6" height="{plot_h}" fill="transparent"/></g>')
    groups: dict[int, list[pd.Timestamp]] = {}
    for d0 in day0.values():
        groups.setdefault(pd.Timestamp(d0).year >= 2025, []).append(pd.Timestamp(d0))
    for late, dates in groups.items():
        label = "2025 events" if late else "2018-2019 events"
        parts.append(f'<text x="{x(min(dates)) - 4:.1f}" y="{top + 12}" font-size="11" fill="{INK2}" '
                     f'text-anchor="end">{label}</text>')
    pts = " ".join(f"{x(r.date):.1f},{y(r.value):.1f}" for r in d.itertuples())
    parts.append(f'<polyline points="{pts}" fill="none" stroke="{LOW}" stroke-width="2" stroke-linejoin="round"/>')
    last = d.iloc[-1]
    parts.append(f'<text x="{x(last.date) - 4:.1f}" y="{y(last.value) - 8:.1f}" font-size="11" fill="{INK}" '
                 f'text-anchor="end">{last.date.date()}: {last.value:.1f}</text>')
    # monthly hover columns
    months = d.groupby(d["date"].dt.to_period("M")).last()
    for r in months.itertuples():
        mx = x(r.date)
        parts.append(f'<g class="bar"><title>{r.date.date()}: {r.value:.2f}</title>'
                     f'<rect x="{mx - 2:.1f}" y="{y(r.value) - 4:.1f}" width="4" height="8" fill="transparent"/></g>')
    parts.append("</svg>")
    return "\n".join(parts)


def context_section(ctx, summaries: list[EventSummary]) -> str:
    """Tariff rates from WITS/TRAINS and the dollar index from FRED, all tagged reported."""
    tr = ctx.tariffs
    names = list(tr.columns)
    trend_rows = "".join(
        f"<tr><td>{yr}</td>" + "".join(
            f"<td class=num>{'' if pd.isna(row[n]) else f'{row[n]:.2f}%'}</td>" for n in names) + "</tr>"
        for yr, row in tr.iterrows())
    ch = ctx.chapters
    base, latest, pref = 2017, ctx.latest_mfn_year, ctx.latest_pref_year
    chapter_rows = "".join(
        f"<tr><td>{r.hs_chapter}</td><td>{html.escape(str(r.description).split(';')[0])}</td>"
        f"<td class=num>{r.china_imports_usd / 1e9:.1f}</td>"
        f"<td class=num>{getattr(r, f'mfn_{base}'):.2f}%</td><td class=num>{getattr(r, f'mfn_{latest}'):.2f}%</td>"
        f"<td class=num>{getattr(r, f'canada_{pref}'):.2f}%</td><td class=num>{getattr(r, f'mexico_{pref}'):.2f}%</td></tr>"
        for r in ch.itertuples())
    label = {s.event.event_id: s.event.label for s in summaries}
    move_rows = "".join(
        f"<tr><td>{m.event_id}</td><td>{html.escape(label.get(m.event_id, ''))}</td>"
        f"<td class=nw>{m.start_date.date()}</td><td class=num>{m.start:.2f}</td><td class=nw>{m.end_date.date()}</td>"
        f"<td class=num>{m.end:.2f}</td><td class=num>{pct(m.change)}</td></tr>"
        for m in ctx.moves.itertuples())
    mfn = tr["World (MFN)"].dropna()
    day0 = {s.event.event_id: s.day0 for s in summaries}
    chart = trend_chart(tr, f"US simple average tariff, all goods, {int(tr.index.min())}-{int(tr.index.max())}")
    dchart = dollar_chart(ctx.dollar, day0, "Nominal broad dollar index (January 2006 = 100), daily; dashed lines are event days")
    return f"""
<h2>Tariff and dollar context</h2>
<p>The US tariff schedule as UNCTAD TRAINS records it barely moved: the simple average MFN rate was
{mfn.loc[mfn.index.min()]:.2f}% in {int(mfn.index.min())} and {mfn.iloc[-1]:.2f}% in {int(mfn.index.max())}, and Canada and Mexico paid close to zero
under NAFTA and USMCA. The 2018-2019 and 2025 actions studied here are not in these numbers: Section 232, Section 301
and the 2025 IEEPA duties are temporary additional duties in chapter 99 of the US schedule, which TRAINS leaves out.
So the chart shows the base the events were added on top of, not what importers paid. TRAINS has
preferential rates up to {pref} and MFN rates up to {latest}.</p>
{figure(chart, "reported", SOURCE_TARIFF, "Simple average of the ad valorem rates of all HS 6-digit products. Canada, Mexico and Korea: the preferential rate where one is listed, MFN otherwise. WITS lists no US preferences for China, Germany, Japan, India, Viet Nam or the UK in 2017, so they appear at the MFN rate. Korea's preferences start with KORUS in 2012; TRAINS lists them from 2013.", chart="tariff_trend")}
<table data-source="{html.escape(SOURCE_TARIFF)}"><thead><tr>{th('Year')}{''.join(th(n, 'reported', True) for n in names)}</tr></thead>
<tbody>{trend_rows}</tbody></table>
<h3>Chapters the US imported most from China in {base}</h3>
<p>MFN is the rate China paid before the Section 301 duties; apparel (61) and footwear (64) already carried
double-digit rates, most machinery and electronics close to zero.</p>
<table data-source="{html.escape(SOURCE_TARIFF)}; UN Comtrade"><thead><tr>{th('HS chapter')}{th('Description')}{th(f'US imports from China {base}, USD bn', 'reported', True)}{th(f'MFN {base}', 'reported', True)}{th(f'MFN {latest}', 'reported', True)}{th(f'Canada {pref}', 'reported', True)}{th(f'Mexico {pref}', 'reported', True)}</tr></thead>
<tbody>{chapter_rows}</tbody></table>
<h3>The dollar around the events</h3>
{figure(dchart, "reported", SOURCE_DOLLAR, "Noon New York buying rates, weighted by US trade. A higher value is a stronger dollar.", chart="dollar")}
<p>A stronger dollar makes imports cheaper and offsets part of a tariff for importers; a weaker one adds to it.
The table gives the index from the last value before day 0 to day +1, the default event window.</p>
<table data-source="{html.escape(SOURCE_DOLLAR)}"><thead><tr>{th('Event')}{th('Action')}{th('From')}{th('Index', 'reported', True)}{th('To')}{th('Index', 'reported', True)}{th('Change', 'reported', True)}</tr></thead>
<tbody>{move_rows}</tbody></table>
"""


def _tick(v: float, digits: int = 0) -> str:
    """Axis tick text; rounds away floating noise so zero prints as 0%."""
    v = round(v * 100, 6)
    return "0%" if v == 0 else f"{v:+.{digits}f}%"


def _nice_step(span: float) -> float:
    for s in (0.005, 0.01, 0.02, 0.025, 0.05, 0.1, 0.2):
        if span / s <= 10:
            return s
    return 0.5


def quality_section(quality: pd.DataFrame) -> str:
    """The Data quality section: every check of quality.py with the rows it looked at and its failures."""
    rows = "".join(
        f"<tr><td><code>{html.escape(r.check)}</code></td><td>{html.escape(r.rule)}</td>"
        f"<td class=num>{'' if r.status == 'skipped' else int(r.rows_checked)}</td>"
        f"<td class=num>{'' if r.status == 'skipped' else int(r.failures)}</td>"
        f"<td>{html.escape(r.status + (': ' + r.note if isinstance(r.note, str) and r.note else ''))}</td></tr>"
        for r in quality.itertuples()
    )
    run = quality[quality.status != "skipped"]
    bad = int((run.failures > 0).sum())
    verdict = ("every check passed" if bad == 0 else f"{bad} of {len(run)} checks found failing rows; "
               "run python -m tariffstudy check-data to see them")
    return f"""
<h2 id="data-quality">Data quality</h2>
<p>The numbers on this page rest on the inputs passing these checks: every input is loaded into DuckDB and checked with one SQL query per
rule; each query returns the rows that break its rule, so a failure is a list of rows to look at, not a
guess. On this build {len(run)} of {len(quality)} checks ran and {html.escape(verdict)}.
The same checks run from the command line with <code>python -m tariffstudy check-data</code>, which exits 1 on
any failure; the table is also in <a href="data_quality.csv">data_quality.csv</a>.</p>
<table data-source="{html.escape(SOURCE_QUALITY)}"><thead><tr>{th('Check')}{th('Rule')}{th('Rows checked', 'reported', True)}
{th('Failures', 'reported', True)}{th('Status')}</tr></thead><tbody>{rows}</tbody></table>
"""


def figure(svg: str, tag: str, source: str, caption: str, chart: str | None = None) -> str:
    """A tagged, sourced figure. `chart` names the chart so the Quarto site (quarto_site.py) can
    put the interactive Plotly version of it in place of the SVG."""
    if tag not in TAGS:
        raise ValueError(tag)
    cid = f' data-chart="{html.escape(chart)}"' if chart else ""
    return (f'<figure data-tag="{tag}" data-source="{html.escape(source)}"{cid}>{svg}'
            f'<figcaption>{badge(tag)} {html.escape(caption)} '
            f'Source: {html.escape(source)}.</figcaption></figure>')


def th(label: str, tag: str | None = None, num: bool = False) -> str:
    cls = ' class="num"' if num else ""
    if tag is None:
        return f"<th{cls}>{html.escape(label)}</th>"
    if tag not in TAGS:
        raise ValueError(tag)
    return f'<th{cls} data-tag="{tag}">{html.escape(label)}{badge(tag)}</th>'


def page(title: str, body: str) -> str:
    return (f"<!doctype html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
            f"<title>{html.escape(title)}</title><style>{CSS}</style></head><body>{key_html()}{body}</body></html>")


def event_page(s: EventSummary, res: pd.DataFrame) -> str:
    e = s.event
    docs = ", ".join(f'<a href="https://www.federalregister.gov/d/{d}">{d}</a>' for d in e.fr_documents)
    chart = car_chart(res, f"Cumulative abnormal return by industry, days {s.window}")
    rows = "".join(
        f"<tr><td>{html.escape(r.industry)}</td><td class=num>{pct(r.car)}</td>"
        f"<td class=num>{pct(r.ci_low)} to {pct(r.ci_high)}</td><td class=num>{r.t:.2f}</td>"
        f"<td class=num>{r.beta:.2f}</td><td class=num>{pct(r.raw_return)}</td></tr>"
        for r in res.sort_values("car").itertuples()
    )
    body = f"""
<p><a href="index.html">All events</a></p>
<h1>{html.escape(e.event_id)}: {html.escape(e.label)}</h1>
<p class="sub">Announced {e.announce_date} ({html.escape(e.date_source.replace('_', ' '))},
<a href="{html.escape(e.date_source_url)}">source</a>); day 0 = {s.day0.date()}; direction: {e.direction};
scope: {html.escape(e.scope)}. Federal Register: {docs}.</p>
<div class="finding" data-tag="estimate">{badge("estimate")} {html.escape(finding_sentence(s))}</div>
<p>Market return over the window: {pct(s.market_return)} {badge("reported")}.
Anticipated beforehand: {'yes' if e.anticipated else 'no'}.
{('Other news in or near the window: ' + html.escape(e.confounds) + '.') if e.confounds else ''}</p>
{figure(chart, "estimate", SOURCE_RETURNS, "Bars are CARs from a market model fitted on trading days -250 to -30; grey lines are 95% intervals. Industry portfolios, not individual stocks.", chart=f"car:{e.event_id}")}
<h2>Table view</h2>
<table data-source="{html.escape(SOURCE_RETURNS)}"><thead><tr>{th('Industry')}{th('CAR', 'estimate', True)}{th('95% interval', 'estimate', True)}{th('t', 'estimate', True)}{th('Beta', 'estimate', True)}{th('Raw return', 'reported', True)}</tr></thead>
<tbody>{rows}</tbody></table>
"""
    return page(f"{e.event_id} {e.label}", body)


def index_page(summaries: list[EventSummary], lead_res: pd.DataFrame, data_label: str, lead: str,
               spread: pd.DataFrame | None = None, groups: pd.DataFrame | None = None,
               group_paths: pd.DataFrame | None = None, slopes: pd.DataFrame | None = None,
               placebo: pd.DataFrame | None = None, placebo_band: pd.DataFrame | None = None,
               robustness: pd.DataFrame | None = None, outofsample: pd.DataFrame | None = None,
               pooled: pd.DataFrame | None = None, context=None,
               quality: pd.DataFrame | None = None, nonparametric: pd.DataFrame | None = None) -> str:
    rows = "".join(
        f'<tr><td><a href="{s.event.event_id}.html">{s.event.event_id}</a></td><td>{s.day0.date()}</td>'
        f"<td>{html.escape(s.event.label)}</td><td>{s.event.direction}</td>"
        f"<td class=num>{pct(s.market_return)}</td><td class=num>{pct(s.median_car)}</td>"
        f"<td class=num>{s.n_sig_neg}</td><td class=num>{s.n_sig_pos}</td><td class=num>{s.n_industries}</td></tr>"
        for s in summaries
    )
    lead_s = next(s for s in summaries if s.event.event_id == lead)
    n_pl = None if placebo is None else int(placebo.set_index("event_id").loc[lead, "n_placebo"])
    exposure_block = ("" if spread is None else
                      spread_section(spread, groups, group_paths, summaries, lead, placebo_band, n_pl))
    if placebo is not None:
        exposure_block += placebo_section(placebo, summaries, lead)
    if pooled is not None:
        exposure_block += pooled_section(pooled, summaries, lead)
    if nonparametric is not None:
        exposure_block += nonparametric_section(nonparametric, summaries, lead)
    if slopes is not None:
        exposure_block += slope_section(slopes, summaries, lead)
    if robustness is not None:
        exposure_block += robustness_section(robustness, lead)
    if outofsample is not None:
        exposure_block += outofsample_section(outofsample)
    if context is not None:
        exposure_block += context_section(context, summaries)
    body = f"""
<h1>US tariff announcements and industry stock returns</h1>
<p class="sub">An event study on daily returns of the 49 Fama-French industry portfolios around
{len(summaries)} dated US tariff actions (2018-2019 and 2025). Data used: {html.escape(data_label)}, and
{html.escape(comtrade.DATA_NOTE)}.</p>
<p><a href="partners.html">Trade partners: world map and country comparison</a> |
<a href="companies.html">Company exposure profiles from SEC filings</a> |
<a href="scenario.html">What-if scenarios</a> {badge("scenario")}</p>
{exposure_block}
<h2>All industries: {html.escape(lead_s.event.event_id)}: {html.escape(lead_s.event.label)}</h2>
<div class="finding" data-tag="estimate">{badge("estimate")} {html.escape(finding_sentence(lead_s))}</div>
{figure(car_chart(lead_res, f"Cumulative abnormal return by industry, days {lead_s.window} from {lead_s.day0.date()}"), "estimate", SOURCE_RETURNS, "Bars are CARs; grey lines are 95% intervals. Industry portfolios, not individual stocks.", chart=f"car:{lead}")}
<p><a href="{lead}.html">Table view and event details</a></p>
<h2>All events</h2>
<table data-source="{html.escape(SOURCE_RETURNS)}"><thead><tr>{th('Event')}{th('Day 0')}{th('Action')}{th('Direction')}
{th('Market return', 'reported', True)}{th('Median industry CAR', 'estimate', True)}{th('Significant negative', 'estimate', True)}
{th('Significant positive', 'estimate', True)}{th('Industries', 'reported', True)}</tr></thead><tbody>{rows}</tbody></table>
<h2>How to read this</h2>
<p>A cumulative abnormal return (CAR) is the part of an industry's return over the event window that
its usual co-movement with the whole market does not explain. "Significant" means the 95% interval
excludes zero. The high-versus-low comparison splits the industries that trade goods into thirds by
their pre-event trade exposure and compares the average CAR of the top third with the bottom third; services
and finance industries have no trade data and are left out of it. Dates come from Federal Register records and USTR press releases, which do not
give a time of day, so the window covers the announcement day and the next trading day.</p>
{"" if quality is None else quality_section(quality)}"""
    return page("US tariff announcements and industry stock returns", body)



def write_site(out: Path, summaries: list[EventSummary], results: pd.DataFrame,
               data_label: str, lead: str, spread: pd.DataFrame | None = None,
               groups: pd.DataFrame | None = None,
               group_paths: pd.DataFrame | None = None,
               slopes: pd.DataFrame | None = None,
               placebo: pd.DataFrame | None = None,
               placebo_band: pd.DataFrame | None = None,
               robustness: pd.DataFrame | None = None,
               outofsample: pd.DataFrame | None = None,
               pooled: pd.DataFrame | None = None,
               context=None,
               quality: pd.DataFrame | None = None,
               nonparametric: pd.DataFrame | None = None) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for s in summaries:
        res = results[results.event_id == s.event.event_id]
        p = out / f"{s.event.event_id}.html"
        p.write_text(event_page(s, res))
        written.append(p)
    p = out / "index.html"
    p.write_text(index_page(summaries, results[results.event_id == lead], data_label, lead,
                            spread, groups, group_paths, slopes, placebo, placebo_band, robustness,
                            outofsample, pooled, context, quality, nonparametric))
    written.append(p)
    csv = out / "car_results.csv"
    results.to_csv(csv, index=False, float_format="%.6f")
    written.append(csv)
    return written
