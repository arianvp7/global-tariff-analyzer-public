"""The trade-partner page: two world maps (inline SVG) and the country comparison table.

Maps are drawn from Natural Earth 1:110m polygons in the Equal Earth
projection, with no JavaScript, like the rest of the report. Colours: a
one-hue blue ramp for the size of trade (sequential) and red to grey to blue
for the change in a partner's share of US imports (diverging, grey = no
change), so the two maps never use one colour for two meanings.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import comtrade, events, naturalearth, partners, paths, wits
from .kinds import badge
from .report import INK, INK2, figure, page, th

SOURCE_TRADE = ("UN Comtrade Database, US imports (CIF) and exports (FOB) by partner, all goods; "
                "shares and changes by this repo")
SOURCE_MAP = "Natural Earth 1:110m Admin 0 countries (public domain); Equal Earth projection by this repo"
SOURCE_RATES = "World Bank WITS, UNCTAD TRAINS (US tariff schedule, datatype reported); simple averages by this repo"

# sequential blue ramp (light to dark) for total trade, bin edges in USD
TRADE_BINS = [1e9, 10e9, 50e9, 200e9]
TRADE_COLORS = ["#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"]
TRADE_LABELS = ["under $1bn", "$1-10bn", "$10-50bn", "$50-200bn", "over $200bn"]
# diverging red - grey - blue for the change in import share, bin edges in percentage points
SHARE_BINS = [-1.0, -0.1, 0.1, 1.0]
SHARE_COLORS = ["#b52d2e", "#f19a9a", "#efefef", "#84b9f3", "#1b64be"]
SHARE_LABELS = ["fell over 1 pt", "fell 0.1-1 pt", "within 0.1 pt", "rose 0.1-1 pt", "rose over 1 pt"]
NO_DATA = "#ffffff"
REPORTER_FILL = "#bdbdbd"
NAMED_STROKE = INK
DISPLAY_NAMES = {"S19": "Taiwan (Comtrade: Other Asia, nes)"}
TOP = 20


@dataclass
class PartnerView:
    table: pd.DataFrame     # one row per partner, see partners.table, plus map status
    join: pd.DataFrame      # every Comtrade partner with map_iso and status
    spare: pd.DataFrame     # polygons with no Comtrade partner
    countries: list[dict]   # Natural Earth polygons
    rates: pd.DataFrame     # all-goods average applied rate per partner code, TRAINS
    rate_year: int
    actions: list[events.Event]


def build(extract_dir: Path = paths.EXTRACT) -> PartnerView:
    _, totals, _ = comtrade.load()
    countries = naturalearth.load(extract_dir)
    evs = events.load()
    joined, spare = partners.join(totals, countries)
    tab = partners.table(totals, evs).merge(joined[["partner_code", "map_iso", "status"]], on="partner_code")
    t = wits.load(extract_dir)
    rate_year = int(t.loc[t.partner_code != 0, "year"].max())
    g = wits.all_goods(t[t.year == rate_year])
    return PartnerView(tab, joined, spare, countries, g[["partner_code", "rate_type", "rate"]],
                       rate_year, evs)


def bin_index(value: float, edges: list[float]) -> int:
    """Index of the bin `value` falls in; a value equal to an edge goes to the upper bin."""
    return sum(value >= e for e in edges)


def matched_share(tab: pd.DataFrame, year: int) -> float:
    """Share of US trade (imports plus exports) with partners that have a polygon on the map."""
    col = f"total_{year}"
    return float(tab.loc[tab.status.str.startswith("matched"), col].sum() / tab[col].sum())


def _ring_path(ring: list[list[float]], sx, sy) -> str:
    pts, last = [], None
    for lon, lat in ring:
        x, y = partners.equal_earth(lon, lat)
        p = (round(sx(x), 1), round(sy(y), 1))
        if p != last:
            pts.append(p)
            last = p
    if len(pts) < 3:
        return ""
    return "M" + "L".join(f"{x:g},{y:g}" for x, y in pts) + "Z"


def world_map(view: PartnerView, fill: dict[str, str], tips: dict[str, str], title: str,
              legend: list[tuple[str, str]], named: set[str]) -> str:
    """Choropleth of `fill` (Natural Earth ISO_A3_EH -> colour); Antarctica is not drawn."""
    width, top, pad = 960, 64, 10
    xmax, ymax = partners.equal_earth(180, 0)[0], partners.equal_earth(0, 90)[1]
    s = (width - 2 * pad) / (2 * xmax)
    ymin = partners.equal_earth(0, -60)[1]   # crop below 60S: only Antarctica and sea
    height = int(top + (ymax - ymin) * s + pad)

    def sx(x: float) -> float:
        return pad + (x + xmax) * s

    def sy(y: float) -> float:
        return top + (ymax - y) * s

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" '
        f'role="img" aria-label="{html.escape(title)}">',
        f'<text x="{pad}" y="16" font-size="13" fill="{INK}">{html.escape(title)}</text>',
    ]
    lx = pad
    for colour, label in legend:
        stroke = INK2 if colour in (NO_DATA, SHARE_COLORS[2]) else colour
        parts.append(f'<rect x="{lx}" y="28" width="14" height="14" rx="2" fill="{colour}" stroke="{stroke}"/>')
        parts.append(f'<text x="{lx + 19}" y="40" font-size="11" fill="{INK}">{html.escape(label)}</text>')
        lx += 26 + 6.2 * len(label)
    parts.append(f'<rect x="{lx}" y="28" width="14" height="14" rx="2" fill="none" stroke="{NAMED_STROKE}" stroke-width="2"/>'
                 f'<text x="{lx + 19}" y="40" font-size="11" fill="{INK}">named in a country action</text>')
    outlines = []
    layer = MapLayer(title, fill, tips, legend, named)
    for c in view.countries:
        key = c["ISO_A3_EH"]
        if c["ADM0_A3"] == "ATA":
            continue
        d = "".join(_ring_path(r, sx, sy) for r in c["rings"])
        if not d:
            continue
        colour, tip = country_style(c, layer)
        parts.append(f'<path class="bar" d="{d}" fill="{colour}" stroke="#ffffff" stroke-width="0.5">'
                     f'<title>{html.escape(tip)}</title></path>')
        if key in named:
            outlines.append(f'<path d="{d}" fill="none" stroke="{NAMED_STROKE}" stroke-width="1.5" '
                            f'pointer-events="none"/>')
    parts.extend(outlines)
    # graticule edge: the outline of the projected globe, faint
    edge = [partners.equal_earth(180, lat) for lat in range(90, -61, -5)]
    edge += [partners.equal_earth(-180, lat) for lat in range(-60, 91, 5)]
    parts.append('<path d="M' + "L".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in edge) +
                 f'Z" fill="none" stroke="{INK2}" stroke-width="0.5" stroke-opacity="0.4"/>')
    parts.append("</svg>")
    return "\n".join(parts)


def _name(r) -> str:
    return DISPLAY_NAMES.get(r.partner_iso, r.partner)


def _bn(v: float) -> str:
    return "" if pd.isna(v) else f"{v / 1e9:,.1f}"


def _pp(v: float) -> str:
    return "" if pd.isna(v) else f"{v * 100:+.2f}"


@dataclass
class MapLayer:
    """What one map shows: a colour and a hover line per Natural Earth ISO code, and its legend."""
    title: str
    fill: dict[str, str]
    tips: dict[str, str]
    legend: list[tuple[str, str]]
    named: set[str]           # partners named in a country-specific action (outlined)


def trade_layer(view: PartnerView, year: int = 2024) -> MapLayer:
    tab = view.table[view.table.map_iso != ""]
    fill = {r.map_iso: TRADE_COLORS[bin_index(getattr(r, f"total_{year}"), TRADE_BINS)] for r in tab.itertuples()}
    tips = {r.map_iso: f"{_name(r)}: US trade {year} ${_bn(getattr(r, f'total_{year}'))}bn "
                       f"(imports {_bn(getattr(r, f'imports_{year}'))}, exports {_bn(getattr(r, f'exports_{year}'))})"
            for r in tab.itertuples()}
    named = set(tab.loc[tab.n_named > 0, "map_iso"])
    legend = list(zip(TRADE_COLORS, TRADE_LABELS)) + [(NO_DATA, "no data")]
    return MapLayer(f"US goods trade (imports plus exports) with each partner, {year}", fill, tips, legend, named)


def share_layer(view: PartnerView, years: tuple[int, int] = partners.YEARS) -> MapLayer:
    y0, y1 = years
    tab = view.table[view.table.map_iso != ""].copy()
    tab["d"] = (tab[f"import_share_{y1}"].fillna(0) - tab[f"import_share_{y0}"].fillna(0)) * 100
    fill = {r.map_iso: SHARE_COLORS[bin_index(r.d, SHARE_BINS)] for r in tab.itertuples()}
    tips = {r.map_iso: f"{_name(r)}: share of US imports {_pp(getattr(r, f'import_share_{y0}')).lstrip('+')}% in {y0}, "
                       f"{_pp(getattr(r, f'import_share_{y1}')).lstrip('+')}% in {y1} ({r.d:+.2f} pt)"
            for r in tab.itertuples()}
    named = set(tab.loc[tab.n_named > 0, "map_iso"])
    return MapLayer(f"Change in each partner's share of US imports, {y0} to {y1}, percentage points",
                    fill, tips, list(zip(SHARE_COLORS, SHARE_LABELS)), named)


def country_style(c: dict, layer: MapLayer) -> tuple[str, str]:
    """Fill colour and hover line of one Natural Earth country on a map layer."""
    key = c["ISO_A3_EH"]
    if c["ADM0_A3"] == "USA":
        return REPORTER_FILL, "United States: the reporter"
    colour = layer.fill.get(key, NO_DATA) if key != "-99" else NO_DATA
    return colour, layer.tips.get(key) or f"{c['NAME']}: no Comtrade partner"


def _draw(view: PartnerView, layer: MapLayer) -> str:
    return world_map(view, layer.fill, layer.tips, layer.title, layer.legend, layer.named)


def trade_map(view: PartnerView, year: int = 2024) -> str:
    return _draw(view, trade_layer(view, year))


def share_map(view: PartnerView, years: tuple[int, int] = partners.YEARS) -> str:
    return _draw(view, share_layer(view, years))


def comparison_rows(view: PartnerView, n: int = TOP) -> str:
    rate = view.rates.set_index("partner_code")
    mfn = float(rate.loc[0, "rate"])
    rows = []
    for r in view.table.head(n).itertuples():
        if r.partner_code in rate.index:
            rt = f"{rate.loc[r.partner_code, 'rate']:.2f}% pref"
        elif r.partner_code == partners.SCOPE_NAMES["China"]:
            rt = f"{mfn:.2f}% MFN"
        else:
            rt = ""
        d = (r.import_share_2024 - r.import_share_2017) * 100
        rows.append(
            f"<tr><td>{html.escape(_name(r))}</td><td class=num>{_bn(r.total_2024)}</td>"
            f"<td class=num>{_bn(r.imports_2017)}</td><td class=num>{_bn(r.imports_2024)}</td>"
            f"<td class=num>{r.import_share_2017 * 100:.1f}%</td><td class=num>{r.import_share_2024 * 100:.1f}%</td>"
            f"<td class=num>{d:+.1f}</td><td class=num>{_bn(r.exports_2024)}</td><td class=num>{_bn(r.balance_2024)}</td>"
            f"<td class=num>{rt}</td><td>{r.named_actions.replace(';', ' ')}</td>"
            f"<td class=num>{r.n_all_partner}</td></tr>")
    return "".join(rows)


def partners_page(view: PartnerView) -> str:
    tab = view.table
    y0, y1 = partners.YEARS
    by = tab.set_index("partner_iso")
    chn, mex, vnm = by.loc["CHN"], by.loc["MEX"], by.loc["VNM"]
    n_partners = len(view.join) - 1
    st = view.join.status.value_counts()
    unmatched = tab[~tab.status.str.startswith("matched")].sort_values(f"total_{y1}", ascending=False)
    un_rows = "".join(f"<tr><td>{html.escape(r.partner)}</td><td>{r.partner_iso}</td>"
                      f"<td class=num>{_bn(r.total_2024)}</td></tr>" for r in unmatched.head(10).itertuples())
    spare = ", ".join(f"{html.escape(r.name)} ({r.adm0_a3})" for r in view.spare.itertuples())
    by_event = []
    for e in view.actions:
        c = partners.parse_scope(e.scope)
        if c.all_partners:
            who = "all partners" + (" except " + ", ".join(
                tab.set_index("partner_code").loc[sorted(c.excluded), "partner"]) if c.excluded else "")
        else:
            who = ", ".join(tab.set_index("partner_code").loc[sorted(c.named), "partner"])
        by_event.append(f'<tr><td><a href="{e.event_id}.html">{e.event_id}</a></td><td class=nw>{e.announce_date}</td>'
                        f"<td>{html.escape(e.label)}</td><td>{e.direction}</td><td>{html.escape(who)}</td></tr>")
    body = f"""
<p><a href="index.html">Event study</a> | <a href="companies.html">Company profiles</a></p>
<h1>US trade partners and the tariff actions covering them</h1>
<p class="sub">US goods trade with {n_partners} partners in {y0} and {y1} from UN Comtrade, the {len(view.actions)} actions
of the event study by the partners they cover, and US applied tariff averages from UNCTAD TRAINS.</p>
<div class="finding" data-tag="reported">{badge("reported")} China's share of US imports fell from {chn[f'import_share_{y0}'] * 100:.1f}% in {y0} to
{chn[f'import_share_{y1}'] * 100:.1f}% in {y1}, the period of the Section 301 duties, while Mexico's rose from
{mex[f'import_share_{y0}'] * 100:.1f}% to {mex[f'import_share_{y1}'] * 100:.1f}% and Viet Nam's from
{vnm[f'import_share_{y0}'] * 100:.1f}% to {vnm[f'import_share_{y1}'] * 100:.1f}%. These are reported shares of the
dollar value of imports, not an estimate of what the tariffs caused: other things changed between {y0} and {y1} too.</div>
{figure(trade_map(view), "reported", SOURCE_TRADE + "; " + SOURCE_MAP, "Black outlines: partners named in a country-specific action (China, Canada, Mexico); actions covering all partners reach every country. Grey: the United States. White: no Comtrade partner for the polygon.", chart="map:trade")}
{figure(share_map(view), "reported", SOURCE_TRADE + "; " + SOURCE_MAP, f"Share of the dollar value of all US imports, {y1} minus {y0}. Red: the partner lost share; blue: it gained share; grey: within 0.1 point.", chart="map:share")}
<h2>Country comparison</h2>
<p>The {TOP} largest US trade partners in {y1}, in USD billions. Balance is US exports minus US imports.
The tariff column is the simple average US applied rate over all HS 6-digit products in {view.rate_year}, the last
year TRAINS lists preferences: the preferential rate where a product has one for the three free trade partners fetched,
and MFN for China. Neither includes the Section 232, 301 or IEEPA duties. The full table for every partner is in
<a href="partner_comparison.csv">partner_comparison.csv</a>.</p>
<table data-source="{html.escape(SOURCE_TRADE)}; {html.escape(SOURCE_RATES)}"><thead><tr>{th('Partner')}{th(f'Trade {y1}', 'reported', True)}
{th(f'Imports {y0}', 'reported', True)}{th(f'Imports {y1}', 'reported', True)}{th(f'Share of US imports {y0}', 'reported', True)}
{th(f'Share {y1}', 'reported', True)}{th('Change, pt', 'reported', True)}{th(f'Exports {y1}', 'reported', True)}
{th(f'Balance {y1}', 'reported', True)}{th(f'Applied tariff {view.rate_year}', 'reported', True)}{th('Actions naming it')}
{th('All-partner actions', 'reported', True)}</tr></thead><tbody>{comparison_rows(view)}</tbody></table>
<h2>Actions by partner covered</h2>
<p>Read from the scope column of the event table. Product limits (steel and aluminum, autos) narrow the goods,
not the partners. E12 paused the higher reciprocal rates for every partner except China; the same order raised
China's rate.</p>
<table data-source="data/events.csv, the hand-reviewed event table"><thead><tr>{th('Event')}{th('Announced')}{th('Action')}{th('Direction')}{th('Partners covered')}</tr></thead>
<tbody>{''.join(by_event)}</tbody></table>
<h2>Map coverage</h2>
<p>Every Comtrade partner is matched to a Natural Earth polygon by ISO alpha-3 code or listed as unmatched.
{st.get('matched', 0)} partners match directly and {st.get('matched via alias', 0)} through an alias (Comtrade reports Taiwan as
"Other Asia, nes", code S19). {st.get('no polygon at 1:110m', 0)} partners are too small to have a polygon at the 1:110m scale and
{st.get('aggregate', 0)} row is the World total. Partners on the map account for {matched_share(tab, y0) * 100:.1f}% of US trade in {y0}
and {matched_share(tab, y1) * 100:.1f}% in {y1}. The largest partners without a polygon:</p>
<table data-source="{html.escape(SOURCE_TRADE)}"><thead><tr>{th('Partner')}{th('Code')}{th(f'Trade {y1}, USD bn', 'reported', True)}</tr></thead>
<tbody>{un_rows}</tbody></table>
<p>Polygons with no Comtrade partner: {spare}. Puerto Rico is inside the US customs territory and the
others are disputed areas Comtrade counts under another partner, or Antarctica. The full join is in
<a href="partner_map_join.csv">partner_map_join.csv</a>.</p>
"""
    return page("US trade partners and tariff actions", body)


def write(out: Path = paths.SITE, view: PartnerView | None = None) -> list[Path]:
    view = view or build()
    out.mkdir(parents=True, exist_ok=True)
    written = []
    p = out / "partners.html"
    p.write_text(partners_page(view))
    written.append(p)
    p = out / "partner_comparison.csv"
    view.table.to_csv(p, index=False, float_format="%.6f")
    written.append(p)
    p = out / "partner_map_join.csv"
    view.join.to_csv(p, index=False)
    written.append(p)
    return written
