"""Interactive Plotly versions of the report's charts, for the Quarto site.

Each function draws the same data, colours and encodings as its SVG twin
(report.car_chart, report.path_chart, report.trend_chart, report.dollar_chart,
partner_page.world_map, companies.us_share_chart, scenario.range_chart) and
puts the numbers of each mark in its hover text. Plotly is imported here only,
so `tariffstudy build` does not need it.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from . import partners
from .report import BAND, GRID, HIGH, INK, INK2, LOW, NEG, POS, SERIES, pct

FONT = dict(family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif", size=12, color=INK)


def _layout(fig: go.Figure, title: str, height: int, **kw) -> go.Figure:
    kw.setdefault("margin", dict(l=70, r=30, t=70, b=50))
    fig.update_layout(title=dict(text=title, x=0, xanchor="left", font=dict(size=14)), height=height,
                      font=FONT, plot_bgcolor="#ffffff", paper_bgcolor="#ffffff",
                      hoverlabel=dict(namelength=-1), **kw)
    return fig


def _pct_axis(**kw) -> dict:
    return dict(dict(tickformat="+.0%", gridcolor=GRID, zeroline=True, zerolinecolor=INK, zerolinewidth=1), **kw)


def car_figure(res: pd.DataFrame, title: str) -> go.Figure:
    """Horizontal CAR bar per industry with its 95% interval, lowest CAR at the bottom."""
    res = res.sort_values("car").reset_index(drop=True)
    tips = [f"{r.industry}: CAR {pct(r.car)} (95% CI {pct(r.ci_low)} to {pct(r.ci_high)}), "
            f"t = {r.t:.2f}, beta = {r.beta:.2f}" for r in res.itertuples()]
    fig = go.Figure(go.Bar(
        x=res.car, y=res.industry, orientation="h", name="CAR",
        marker=dict(color=[POS if v >= 0 else NEG for v in res.car], line=dict(width=0)),
        error_x=dict(type="data", symmetric=False, array=res.ci_high - res.car,
                     arrayminus=res.car - res.ci_low, color=INK2, thickness=1, width=0),
        hovertext=tips, hoverinfo="text"))
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=list(res.industry),
                     tickfont=dict(size=10))
    fig.update_xaxes(_pct_axis(title="cumulative abnormal return (statistical estimate)"))
    return _layout(fig, title, 15 * len(res) + 140, showlegend=False, bargap=0.25)


def path_figure(paths: pd.DataFrame, title: str, band: pd.DataFrame | None = None) -> go.Figure:
    """Mean CAR path of the high (solid orange) and low (dashed blue) exposure thirds, placebo band in grey."""
    p = paths.sort_values("rel_day").reset_index(drop=True)
    fig = go.Figure()
    if band is not None:
        p = p.merge(band, on="rel_day", how="left")
        fig.add_trace(go.Scatter(x=p.rel_day, y=p.low + p.p97_5, mode="lines", line=dict(width=0),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=p.rel_day, y=p.low + p.p2_5, mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor=BAND, name="Placebo range for the high line",
                                 hoverinfo="skip"))
    tips = [f"Day {r.rel_day:+d}: high {pct(r.high)}, low {pct(r.low)}, high minus low {pct(r.spread)}"
            + (f"; placebo gaps, middle 95%: {pct(r.p2_5)} to {pct(r.p97_5)}" if band is not None else "")
            for r in p.itertuples()]
    for col, name, colour, dash in (("high", "High exposure (top third)", HIGH, "solid"),
                                    ("low", "Low exposure (bottom third)", LOW, "dash")):
        fig.add_trace(go.Scatter(x=p.rel_day, y=p[col], mode="lines+markers", name=name,
                                 line=dict(color=colour, width=2, dash=dash),
                                 marker=dict(size=8, color=colour, line=dict(color="#ffffff", width=2)),
                                 hovertext=tips, hoverinfo="text"))
    end = p.iloc[-1]
    for col, name in (("high", "High"), ("low", "Low")):
        fig.add_annotation(x=end.rel_day, y=end[col], text=f"{name} {pct(end[col], 1)}", showarrow=False,
                           xanchor="left", xshift=8, font=dict(size=11, color=INK))
    fig.add_vline(x=0, line=dict(color=INK2, width=1, dash="dot"))
    days = list(range(int(p.rel_day.min()), int(p.rel_day.max()) + 1))
    fig.update_xaxes(tickvals=days, ticktext=[f"{d:+d}" if d else "0" for d in days], gridcolor=GRID,
                     range=[days[0] - 0.3, days[-1] + 1.2],
                     title="trading days from the announcement (CAR set to 0 at the close of day -1)")
    fig.update_yaxes(_pct_axis(title="average CAR (statistical estimate)"))
    return _layout(fig, title, 420, hovermode="x unified",
                   legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))


def label_positions(ends: dict[str, tuple[int, float]], gap: float) -> list[tuple[str, tuple[int, float], float]]:
    """Direct-label heights for line ends: from the top line down, each at least `gap` below the one
    above it; the lowest is kept at least half a gap above zero, and only the labels it then touches move up."""
    order = sorted(ends.items(), key=lambda kv: -kv[1][1])
    ys: list[float] = []
    for _, (_, v) in order:
        ys.append(min(v, ys[-1] - gap) if ys else v)
    if ys:
        ys[-1] = max(ys[-1], gap / 2)
        for k in range(len(ys) - 2, -1, -1):
            ys[k] = max(ys[k], ys[k + 1] + gap)
    return [(name, end, y) for (name, end), y in zip(order, ys)]


def trend_figure(trend: pd.DataFrame, title: str) -> go.Figure:
    """Simple average tariff per year and partner, in percent."""
    fig = go.Figure()
    ends = {}
    for name in trend.columns:
        col = trend[name].dropna()
        ends[name] = (col.index[-1], float(col.iloc[-1]))
        fig.add_trace(go.Scatter(x=col.index, y=col.values, mode="lines+markers", name=name,
                                 line=dict(color=SERIES[name], width=2),
                                 marker=dict(size=8, color=SERIES[name], line=dict(color="#ffffff", width=2)),
                                 hovertemplate=f"{name}: %{{y:.2f}}%<extra></extra>"))
    for name, (yr, v), y in label_positions(ends, gap=float(trend.max().max()) * 0.05):
        fig.add_annotation(x=yr, y=y, text=f"{name} {v:.2f}%", showarrow=False, xanchor="left", xshift=8,
                           font=dict(size=11, color=INK))
    years = list(trend.index)
    fig.update_xaxes(tickvals=years, gridcolor=GRID, range=[years[0] - 0.3, years[-1] + 1.8])
    fig.update_yaxes(ticksuffix="%", gridcolor=GRID, rangemode="tozero", zerolinecolor=INK,
                     title="simple average applied rate (historical result)")
    return _layout(fig, title, 400, hovermode="x unified",
                   legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))


def dollar_figure(dollar: pd.DataFrame, day0: dict[str, str], title: str, start: str = "2017-01-01") -> go.Figure:
    """Daily dollar index from `start`, with a dotted line at every event's day 0."""
    d = dollar[dollar["date"] >= pd.Timestamp(start)]
    fig = go.Figure(go.Scatter(x=d["date"], y=d["value"], mode="lines", name="DTWEXBGS",
                               line=dict(color=LOW, width=2),
                               hovertemplate="%{x|%Y-%m-%d}: %{y:.2f}<extra></extra>"))
    lo, hi = float(d["value"].min()), float(d["value"].max())
    for event_id, day in day0.items():
        fig.add_trace(go.Scatter(x=[day, day], y=[lo, hi], mode="lines", showlegend=False,
                                 line=dict(color=INK2, width=1, dash="dot"),
                                 hovertemplate=f"{event_id}: day 0 {day}<extra></extra>"))
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID, title="index, January 2006 = 100 (historical result)")
    return _layout(fig, title, 400, showlegend=False)


def _rings_xy(rings: list[list[list[float]]]) -> tuple[list, list]:
    xs, ys = [], []
    for ring in rings:
        for lon, lat in ring:
            x, y = partners.equal_earth(lon, lat)
            xs.append(round(x, 4))
            ys.append(round(y, 4))
        xs.append(None)
        ys.append(None)
    return xs, ys


def map_figure(view, layer) -> go.Figure:
    """Equal Earth choropleth from the committed Natural Earth polygons; one trace per country,
    hover gives the country's numbers. Drawn as filled shapes so no map tiles are downloaded."""
    from .partner_page import NAMED_STROKE, NO_DATA, country_style  # local: partner_page imports report

    fig = go.Figure()
    for colour, label in layer.legend:   # legend entries only
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=label,
                                 marker=dict(size=12, symbol="square", color=colour, line=dict(color=INK2, width=1))))
    outlines_x, outlines_y = [], []
    for c in view.countries:
        if c["ADM0_A3"] == "ATA":
            continue
        xs, ys = _rings_xy(c["rings"])
        colour, tip = country_style(c, layer)
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", fill="toself", fillcolor=colour,
                                 line=dict(color="#ffffff" if colour != NO_DATA else GRID, width=0.5),
                                 name=tip, hoveron="fills", hoverinfo="name", showlegend=False))
        if c["ISO_A3_EH"] in layer.named:
            outlines_x += xs
            outlines_y += ys
    fig.add_trace(go.Scatter(x=outlines_x, y=outlines_y, mode="lines", name="named in a country action",
                             line=dict(color=NAMED_STROKE, width=1.5), hoverinfo="skip"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", range=[partners.equal_earth(0, -60)[1], 1.35])
    return _layout(fig, layer.title, 520, legend=dict(orientation="h", y=1.0, yanchor="bottom", x=0),
                   margin=dict(l=10, r=10, t=90, b=10), hovermode="closest")


def us_share_figure(profiles: pd.DataFrame, title: str) -> go.Figure:
    """US share of revenue per company; companies without a whole-company figure are not drawn."""
    p = profiles[pd.to_numeric(profiles.us_revenue_share, errors="coerce").notna()].copy()
    p["share"] = p.us_revenue_share.astype(float)
    p = p.sort_values("share")
    tips = [f"{r.ticker} ({r.name}): {r.share * 100:.1f}% of revenue from the United States, fiscal year ending "
            f"{r.fiscal_year_end}, {r.industry} industry" for r in p.itertuples()]
    fig = go.Figure(go.Bar(x=p.share, y=p.ticker, orientation="h", marker=dict(color=POS),
                           text=[f"{v * 100:.1f}%" for v in p.share], textposition="outside",
                           textfont=dict(color=INK), hovertext=tips, hoverinfo="text"))
    fig.update_xaxes(range=[0, 1.08], tickformat=".0%", gridcolor=GRID, title="US revenue / total revenue (historical result)")
    fig.update_yaxes(type="category")
    return _layout(fig, title, 24 * len(p) + 140, showlegend=False)


def scenario_figure(rows: pd.DataFrame, title: str) -> go.Figure:
    """Projected CAR range (dashed box, low to high) and centre (dot) per industry; tagged scenario."""
    rows = rows.reset_index(drop=True).iloc[::-1]   # most exposed at the top
    tips = [f"{r.industry} (hypothetical scenario): covered import share {r.exposure * 100:.1f}%, projected CAR "
            f"{pct(r.central)}, range {pct(r.low)} to {pct(r.high)}" for r in rows.itertuples()]
    fig = go.Figure()
    fig.add_trace(go.Bar(x=rows.high - rows.low, base=rows.low, y=rows.industry, orientation="h",
                         name="95% prediction range (hypothetical scenario)", marker=dict(color="#ffffff",
                         line=dict(color=INK2, width=1), pattern=dict(shape="/", fgcolor=GRID)),
                         hovertext=tips, hoverinfo="text"))
    fig.add_trace(go.Scatter(x=rows.central, y=rows.industry, mode="markers", name="centre (hypothetical scenario)",
                             marker=dict(size=8, color=INK), hovertext=tips, hoverinfo="text"))
    fig.update_xaxes(_pct_axis(title="projected CAR, days 0 to +1 (hypothetical scenario)", tickformat="+.1%"))
    fig.update_yaxes(type="category", categoryorder="array", categoryarray=list(rows.industry))
    return _layout(fig, title, 20 * len(rows) + 160, bargap=0.45,
                   legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))
