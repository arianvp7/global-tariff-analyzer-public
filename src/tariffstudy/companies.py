"""Company exposure profiles: what each company's own 10-K says, next to its industry's measured reaction.

A profile joins four things for each company in edgar.COMPANIES:

* the SIC code from EDGAR, mapped to a Fama-French 49 industry with French's
  own SIC ranges (the same map the exposure scores use), or "unmapped";
* geographic revenue from the Financial Statement and Notes data sets
  (fsn.py), or "not disclosed" when the 10-K tags none;
* tariff sentences quoted verbatim from the cached 10-K text (edgar.py), or
  "not disclosed" when the filing has none of the kind;
* the CARs of the company's industry portfolio from this study;
* the CARs of the company's own stock and of the company minus its industry
  (stockstudy.py), when the stock returns are given.

Industry CARs and own-stock CARs are kept in separate, labelled columns and
tables: the industry CAR is the reaction of a value-weighted portfolio of
every US-listed stock in the industry, the own CAR that of the company's
shares alone.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import edgar, extract, fsn, paths, stockstudy
from .kinds import badge
from .report import INK, INK2, GRID, POS, figure, page, pct, th

NOT_DISCLOSED = "not disclosed"
SOURCE_FILINGS = "SEC EDGAR submissions and 10-K primary documents; sentences selected by this repo"
SOURCE_GEO = ("SEC Financial Statement and Notes data sets, revenue tagged on srt:StatementGeographicalAxis; "
              "shares by this repo")
SOURCE_CAR = "Kenneth R. French Data Library industry portfolios; market-model CARs by this repo"
SOURCE_STOCK = ("Yahoo Finance daily closes and dividends of each company's stock, French market return; "
                "market-model CARs by this repo")
SOURCE_EXPOSURE = "UN Comtrade US trade by HS chapter through this repo's HS-to-industry crosswalk"
REACTION_EVENT = "E11"  # the reciprocal tariff order, the lead event of the report

# Readable names for the members companies use on the geographic axis.
MEMBER_NAMES = {
    "US": "United States", "NonUs": "Outside the US", "CN": "China", "CA": "Canada", "MX": "Mexico",
    "GB": "United Kingdom", "BR": "Brazil", "AU": "Australia", "ES": "Spain", "NL": "Netherlands",
    "JP": "Japan", "OtherCountries": "Other countries", "OtherGeographical": "Other",
    "OtherGeographicalRegions": "Other regions", "OtherForeignCountries": "Other foreign countries",
    "AustraliaAndNewZealand": "Australia and New Zealand", "NorthAmerica": "North America",
    "LatinAmerica": "Latin America", "AsiaPacific": "Asia Pacific", "WesternEurope": "Western Europe",
    "CentralEuropeAndCommonwealthOfIndependentStates": "Central Europe and CIS",
    "AsiaAfricaOceaniaAndMiddleEast": "Asia, Africa, Oceania and Middle East", "MiddleEast": "Middle East",
    "International": "International",
}


def member_name(m: str) -> str:
    return MEMBER_NAMES.get(m, m)


def scope_name(scope: str) -> str:
    """'BusinessGroup=Automotive' -> 'Automotive'; '' -> 'whole company'."""
    if not scope:
        return "whole company"
    parts = dict(p.split("=", 1) for p in scope.split(";"))
    parts.pop("ConsolidationItems", None)
    return ", ".join(v.removesuffix("Segment") for v in parts.values())


@dataclass
class Profile:
    ticker: str
    name: str
    cik: int
    why: str
    sic: int
    sic_description: str
    industry: str | None          # Fama-French 49 short name, None when the SIC code is not listed
    industry_name: str | None
    filing_date: str
    report_date: str
    url: str
    text_file: str
    geo: pd.DataFrame             # member, value, total, share (share NaN without a total)
    geo_tag: str | None
    geo_scope: str | None
    us_share: float | None        # US revenue / total, whole company only
    tariff: edgar.TariffText
    cars: pd.DataFrame            # the industry's CAR per event
    china_import_share: float | None = None
    quotes: list[tuple[str, str]] = field(default_factory=list)  # (kind, sentence)
    stock: pd.DataFrame = field(default_factory=pd.DataFrame)  # own-stock CARs per event (stockstudy.run)

    def own(self, event_id: str, col: str = "car") -> float:
        """A column of the own-stock row for one event, NaN when there is none."""
        if self.stock.empty:
            return float("nan")
        row = self.stock[self.stock.event_id == event_id]
        return float(row[col].iloc[0]) if len(row) else float("nan")

    @property
    def geo_status(self) -> str:
        if self.geo.empty:
            return NOT_DISCLOSED
        return "whole company" if not self.geo_scope else f"{scope_name(self.geo_scope)} only"


def build(results: pd.DataFrame, scores: pd.DataFrame | None = None,
          extract_dir: Path = paths.EXTRACT, stock_cars: pd.DataFrame | None = None) -> list[Profile]:
    filings = edgar.load_filings(extract_dir)
    geo = fsn.load(extract_dir)
    sic_map = extract.load_sic_map(extract_dir)
    why = {c.ticker: c.why for c in edgar.COMPANIES}
    out = []
    for r in filings.itertuples():
        hit = sic_map.lookup(int(r.sic))
        g = geo[geo.ticker == r.ticker].copy()
        g["total"] = pd.to_numeric(g["total"], errors="coerce")
        g["share"] = g["value"] / g["total"]
        scope = g["scope"].iloc[0] if len(g) else None
        us = g.loc[(g.member == "US") & (g.scope == ""), "share"]
        tt = edgar.tariff_text(edgar.text_for(r, extract_dir))
        industry = hit.industry.short if hit else None
        cars = results[results.industry == industry][["event_id", "car", "ci_low", "ci_high", "t"]]
        china = None
        if scores is not None and industry is not None:
            s = scores[(scores.event_id == REACTION_EVENT) & (scores.industry == industry)]
            china = float(s.china_import_share.iloc[0]) if len(s) else None
        p = Profile(r.ticker, r.name, int(r.cik), why.get(r.ticker, ""), int(r.sic), r.sic_description,
                    industry, hit.industry.name if hit else None, r.filing_date, r.report_date, r.url,
                    r.text_file, g[["member", "value", "total", "share"]].reset_index(drop=True),
                    g["tag"].iloc[0] if len(g) else None, scope,
                    float(us.iloc[0]) if len(us) and pd.notna(us.iloc[0]) else None, tt,
                    cars.sort_values("event_id").reset_index(drop=True), china)
        p.quotes = [("risk factor", s) for s in tt.risk_quotes] + [("quantified", s) for s in tt.quantified_quotes]
        if stock_cars is not None:
            p.stock = stock_cars[stock_cars.ticker == r.ticker].sort_values("event_id").reset_index(drop=True)
        out.append(p)
    return out


def table(profiles: list[Profile]) -> pd.DataFrame:
    """One row per company, every missing item written as 'not disclosed'."""
    rows = []
    for p in profiles:
        e = p.cars.set_index("event_id")
        rows.append({
            "ticker": p.ticker, "name": p.name, "cik": p.cik, "sic": p.sic, "sic_description": p.sic_description,
            "industry": p.industry or "unmapped", "filing_date": p.filing_date, "fiscal_year_end": p.report_date,
            "geographic_revenue": p.geo_status, "revenue_tag": p.geo_tag or "",
            "us_revenue_share": p.us_share if p.us_share is not None else NOT_DISCLOSED,
            "words": p.tariff.words, "tariff_sentences": p.tariff.sentences,
            "tariff_sentences_item_1a": p.tariff.risk_sentences,
            "tariff_risk_quotes": len(p.tariff.risk_quotes) or NOT_DISCLOSED,
            "quantified_tariff_quotes": len(p.tariff.quantified_quotes) or NOT_DISCLOSED,
            f"industry_car_{REACTION_EVENT}": e.car.get(REACTION_EVENT, float("nan")),
            f"industry_china_import_share_{REACTION_EVENT}": p.china_import_share,
            f"own_car_{REACTION_EVENT}": p.own(REACTION_EVENT),
            f"own_minus_industry_car_{REACTION_EVENT}": p.own(REACTION_EVENT, "diff_car"),
            "url": p.url,
        })
    return pd.DataFrame(rows)


def quotes_table(profiles: list[Profile]) -> pd.DataFrame:
    return pd.DataFrame([{"ticker": p.ticker, "kind": k, "quote": q, "text_file": p.text_file, "url": p.url}
                         for p in profiles for k, q in p.quotes],
                        columns=["ticker", "kind", "quote", "text_file", "url"])


# ---------------------------------------------------------------- page

def us_share_chart(profiles: list[Profile], title: str) -> str:
    """Horizontal bars of the US share of revenue; companies without a figure are listed, not drawn."""
    shown = sorted((p for p in profiles if p.us_share is not None), key=lambda p: p.us_share)
    row_h, top, left, right, width = 22, 40, 70, 60, 900
    plot_w = width - left - right
    height = top + row_h * len(shown) + 28

    def x(v: float) -> float:
        return left + v * plot_w

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" role="img" '
             f'aria-label="{html.escape(title)}">',
             f'<text x="{left}" y="16" font-size="13" fill="{INK}">{html.escape(title)}</text>']
    for t in (0, 0.25, 0.5, 0.75, 1.0):
        parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{height - 24}" stroke="{GRID}"/>')
        parts.append(f'<text x="{x(t):.1f}" y="{height - 8}" font-size="11" fill="{INK2}" '
                     f'text-anchor="middle">{t * 100:.0f}%</text>')
    for i, p in enumerate(shown):
        y = top + i * row_h
        tip = (f"{p.ticker} ({p.name}): {p.us_share * 100:.1f}% of {p.report_date[:4]} revenue from the United "
               f"States, {p.industry} industry")
        parts.append(f'<g class="bar"><title>{html.escape(tip)}</title>'
                     f'<rect x="{left}" y="{y}" width="{plot_w}" height="{row_h}" fill="transparent"/>'
                     f'<rect x="{left}" y="{y + 4}" width="{max(x(p.us_share) - left, 1):.1f}" height="{row_h - 8}" '
                     f'rx="2" fill="{POS}"/>'
                     f'<text x="{left - 6}" y="{y + row_h / 2 + 4}" font-size="12" fill="{INK}" '
                     f'text-anchor="end">{p.ticker}</text>'
                     f'<text x="{x(p.us_share) + 4:.1f}" y="{y + row_h / 2 + 4}" font-size="11" fill="{INK}">'
                     f'{p.us_share * 100:.1f}%</text></g>')
    parts.append("</svg>")
    return "".join(parts)


def _usd(v: float) -> str:
    return f"{v / 1e9:,.2f}"


def _share(v) -> str:
    return "" if v is None or pd.isna(v) else f"{v * 100:.1f}%"


def _quote_block(p: Profile) -> str:
    risk = [q for k, q in p.quotes if k == "risk factor"]
    quant = [q for k, q in p.quotes if k == "quantified"]
    where = "Item 1A, Risk Factors" if p.tariff.risk_found else "Item 1A could not be located in the text"
    out = [f"<p>Sentences mentioning tariffs: {p.tariff.sentences} in {p.tariff.words:,} words, "
           f"{p.tariff.risk_sentences} of them in Item 1A {badge('reported')}.</p>",
           f"<h4>Tariff risk ({where}, first {len(risk) or 'none'} in order)</h4>"]
    out += ([f"<blockquote>{html.escape(q)}</blockquote>" for q in risk] or [f"<p><em>{NOT_DISCLOSED}</em></p>"])
    out.append("<h4>Tariff sentences with a dollar or percent figure</h4>")
    out += ([f"<blockquote>{html.escape(q)}</blockquote>" for q in quant] or [f"<p><em>{NOT_DISCLOSED}</em></p>"])
    return "".join(out)


def _geo_block(p: Profile) -> str:
    if p.geo.empty:
        return (f"<p>Revenue by geography: <em>{NOT_DISCLOSED}</em>. The 10-K tags no revenue on the "
                f"geographic axis in the Financial Statement and Notes data set.</p>")
    note = ("" if not p.geo_scope else
            f"<p>The 10-K tags geography only inside one part of the business: {html.escape(scope_name(p.geo_scope))}. "
            "Shares are of the whole company's revenue under the same tag, where one is tagged.</p>")
    rows = "".join(f"<tr><td>{html.escape(member_name(r.member))}</td><td class=num>{_usd(r.value)}</td>"
                   f"<td class=num>{_share(r.share)}</td></tr>" for r in p.geo.itertuples())
    total = p.geo.total.iloc[0]
    return (f"{note}<table data-source=\"{html.escape(SOURCE_GEO)}\"><thead><tr>{th('Region as tagged')}"
            f"{th('Revenue, USD bn', 'reported', True)}{th('Share of total', 'reported', True)}</tr></thead>"
            f"<tbody>{rows}</tbody></table><p class=\"sub\">Tag {html.escape(p.geo_tag)}; total "
            f"{'not tagged' if pd.isna(total) else _usd(total) + ' bn'}. Regions are listed as the company tags them "
            "and can overlap (a country inside a region), so shares need not add to 100%.</p>")


def _car_block(p: Profile, labels: dict[str, str]) -> str:
    if p.cars.empty:
        return f"<p>Industry reaction: no industry mapped (SIC {p.sic}).</p>"
    rows = "".join(f'<tr><td><a href="{r.event_id}.html">{r.event_id}</a></td><td>{html.escape(labels[r.event_id])}</td>'
                   f"<td class=num>{pct(r.car)}</td><td class=num>{pct(r.ci_low)} to {pct(r.ci_high)}</td></tr>"
                   for r in p.cars.itertuples())
    return (f"<p>Measured reaction of the <strong>{html.escape(p.industry_name)}</strong> industry portfolio "
            f"({html.escape(p.industry)}), which holds every US-listed stock with an SIC code in its ranges. "
            f"These are industry CARs, not {html.escape(p.ticker)}'s own stock return.</p>"
            f"<table data-source=\"{html.escape(SOURCE_CAR)}\"><thead><tr>{th('Event')}{th('Action')}"
            f"{th('Industry CAR', 'estimate', True)}{th('95% interval', 'estimate', True)}</tr></thead>"
            f"<tbody>{rows}</tbody></table>")


NO_STOCK_DATA = ("Own-stock CARs are not in this build: Yahoo Finance's terms forbid redistributing its data, so the "
                 "company returns are not committed and are only on a machine that has run "
                 "<code>python -m tariffstudy fetch --stocks</code>.")


OWN_STOCK_METHOD = ("Own-stock returns are each day's close plus any dividend going ex that day, over the previous close, "
                    "from Yahoo Finance's public chart endpoint; they run through the same market model as the industries, "
                    "and the company-minus-industry CAR through the same model on the daily difference. ")


def _stock_block(p: Profile, have_stocks: bool = True) -> str:
    if not have_stocks:
        return "<p>Own stock reaction: not in this build (see the note at the top).</p>"
    if p.stock.empty:
        return "<p>Own stock reaction: no stock returns for this company.</p>"
    rows = "".join(
        f'<tr><td><a href="{r.event_id}.html">{r.event_id}</a></td>'
        f"<td class=num>{pct(r.car)}</td><td class=num>{pct(r.ci_low)} to {pct(r.ci_high)}</td>"
        f"<td class=num>{'' if pd.isna(r.industry_car) else pct(r.industry_car)}</td>"
        f"<td class=num>{'' if pd.isna(r.diff_car) else pct(r.diff_car)}</td>"
        f"<td class=num>{'' if pd.isna(r.diff_car) else pct(r.diff_ci_low) + ' to ' + pct(r.diff_ci_high)}</td>"
        f"<td class=num>{'' if pd.isna(r.est_corr) else f'{r.est_corr:.2f}'}</td></tr>"
        for r in p.stock.itertuples())
    return (f"<p>{html.escape(p.ticker)}'s own shares, through the same market model (French's market return, "
            f"estimation days -250 to -30). The industry column repeats the portfolio CAR above; "
            f"<em>company minus industry</em> is the market model fitted to {html.escape(p.ticker)}'s daily return "
            "less the industry's, so its interval allows for the two moving together. The last column is the "
            "correlation of the two daily returns over the estimation window: the higher it is, the more of the "
            "company's move the industry already carries.</p>"
            f"<table data-source=\"{html.escape(SOURCE_STOCK)}; {html.escape(SOURCE_CAR)}\"><thead><tr>{th('Event')}"
            f"{th('Own stock CAR', 'estimate', True)}{th('95% interval', 'estimate', True)}"
            f"{th('Industry portfolio CAR', 'estimate', True)}{th('Company minus industry', 'estimate', True)}"
            f"{th('95% interval', 'estimate', True)}{th('Return correlation', 'estimate', True)}</tr></thead>"
            f"<tbody>{rows}</tbody></table>")


def _stock_finding(profiles: list[Profile]) -> str:
    cars = pd.concat([p.stock for p in profiles if not p.stock.empty], ignore_index=True) \
        if any(not p.stock.empty for p in profiles) else pd.DataFrame()
    if cars.empty:
        return ""
    s = stockstudy.summary(cars)
    return (f"<div class=\"finding\" data-tag=\"estimate\">{badge('estimate')} Own stock against industry portfolio, {s['companies']} companies x "
            f"{s['events']} events = {s['n']} company-events over days [0,+1]: {s['own_sig']} own-stock CARs have a "
            f"95% interval that excludes zero ({s['own_sig_neg']} negative, {s['own_sig_pos']} positive), about "
            f"{s['chance']:.0f} would by chance; {s['industry_events_sig']} of the {s['industry_events']} "
            f"industry-events behind them do; {s['diff_sig']} company-minus-industry CARs do. A single stock is "
            f"noisier than its portfolio (median residual standard deviation {s['median_sigma_ratio']:.2f} times "
            f"the industry's), so its CARs are larger (mean absolute {s['mean_abs_own'] * 100:.2f}% against "
            f"{s['mean_abs_industry'] * 100:.2f}%) but less often significant. Own and industry CARs correlate "
            f"{s['corr_cars']:.2f} across the {s['n']} pairs and share a sign in {s['same_sign']} of them.</div>")


def companies_page(profiles: list[Profile], labels: dict[str, str], have_stocks: bool = True) -> str:
    n = len(profiles)
    n_geo = sum(not p.geo.empty for p in profiles)
    n_whole = sum(not p.geo.empty and not p.geo_scope for p in profiles)
    n_us = sum(p.us_share is not None for p in profiles)
    n_risk = sum(bool(p.tariff.risk_quotes) for p in profiles)
    n_quant = sum(bool(p.tariff.quantified_quotes) for p in profiles)
    n_mapped = sum(p.industry is not None for p in profiles)
    n_any = sum(p.tariff.sentences > 0 for p in profiles)
    summary = "".join(
        f'<tr><td><a href="#{p.ticker}">{p.ticker}</a></td><td>{html.escape(p.name)}</td><td>{p.sic}</td>'
        f"<td>{html.escape(p.industry or 'unmapped')}</td><td class=nw>{p.report_date}</td>"
        f"<td>{html.escape(p.geo_status)}</td><td class=num>{_share(p.us_share) or NOT_DISCLOSED}</td>"
        f"<td class=num>{p.tariff.sentences}</td><td class=num>{len(p.tariff.quantified_quotes) or NOT_DISCLOSED}</td>"
        f"<td class=num>{'no trade data' if p.china_import_share is None else _share(p.china_import_share)}</td>"
        f"<td class=num>{pct(p.cars.set_index('event_id').car.get(REACTION_EVENT, float('nan')))}</td>"
        + (f"<td class=num>{'' if pd.isna(p.own(REACTION_EVENT)) else pct(p.own(REACTION_EVENT))}</td>" if have_stocks else "")
        + "</tr>"
        for p in profiles)
    missing_us = ", ".join(p.ticker for p in profiles if p.us_share is None)
    sections = "".join(
        f'<section id="{p.ticker}"><h2>{p.ticker}: {html.escape(p.name)}</h2>'
        f'<p class="sub">CIK {p.cik}; SIC {p.sic} ({html.escape(p.sic_description)}); chosen as: {html.escape(p.why)}. '
        f'10-K for the year to {p.report_date}, filed {p.filing_date}: <a href="{html.escape(p.url)}">EDGAR</a>.</p>'
        f"<h3>Revenue by geography</h3>{_geo_block(p)}<h3>Tariffs in the 10-K</h3>{_quote_block(p)}"
        f"<h3>Industry reaction</h3>{_car_block(p, labels)}"
        f"<h3>Own stock reaction</h3>{_stock_block(p, have_stocks)}</section>"
        for p in profiles)
    own_csv = ' and every own-stock CAR in <a href="company_cars.csv">company_cars.csv</a>' if have_stocks else ""
    # Without the local Yahoo download nothing on the page comes from Yahoo: no own-stock column, no Yahoo source.
    if have_stocks:
        intro_own = ", next to the reaction of its own stock"
        column_own = ", and the Own stock CAR column the company's shares over the same days"
        own_th = th(f'Own stock CAR {REACTION_EVENT}', 'estimate', True)
        summary_src = f"{SOURCE_FILINGS}; {SOURCE_GEO}; {SOURCE_CAR}; {SOURCE_STOCK}"
        how_own = OWN_STOCK_METHOD
    else:
        intro_own = ". The company's own stock reaction is added only where the Yahoo Finance download is on the machine"
        column_own = ""
        own_th = ""
        summary_src = f"{SOURCE_FILINGS}; {SOURCE_GEO}; {SOURCE_CAR}"
        how_own = ""
    body = f"""
<p><a href="index.html">Event study</a> | <a href="partners.html">Trade partners</a></p>
<h1>Company exposure profiles from SEC filings</h1>
<p class="sub">{n} companies fixed in advance, each with its latest 10-K filed by {edgar.CUTOFF}, its industry and that
industry's measured reaction{intro_own}. Company disclosures are reported as filed; industry
CARs are of industry portfolios and own-stock CARs of the company's shares, always in separate columns.</p>
<div class="finding" data-tag="reported">{badge("reported")} {n_mapped} of {n} companies map to an industry through French's SIC ranges. {n_geo} of {n} tag
revenue by geography in their 10-K ({n_whole} for the whole company, the rest for one segment only) and {n_us}
give a whole-company US figure. {n_any} of {n} 10-Ks mention tariffs; {n_risk} have at least one tariff sentence in Item 1A and
{n_quant} put a dollar or percent figure on tariffs. A company's disclosure is not its stock's reaction: the Industry CAR
column is the industry portfolio around {REACTION_EVENT}, {html.escape(labels.get(REACTION_EVENT, ''))}{column_own}.</div>
{_stock_finding(profiles) if have_stocks else f'<p class="sub">{NO_STOCK_DATA}</p>'}
{figure(us_share_chart(profiles, "Share of revenue from the United States, latest 10-K"), "reported", SOURCE_GEO,
        f"US revenue divided by total revenue under the same XBRL tag. Not drawn ({NOT_DISCLOSED} as a whole-company US figure): {missing_us}.", chart="us_share")}
<h2>Summary</h2>
<table data-source="{html.escape(summary_src)}"><thead><tr>
{th('Ticker')}{th('Company')}{th('SIC')}{th('Industry')}{th('Fiscal year end')}{th('Geographic revenue')}
{th('US share of revenue', 'reported', True)}{th('Tariff sentences', 'reported', True)}
{th('Quantified tariff sentences quoted', 'reported', True)}{th(f'Industry China import share ({REACTION_EVENT} base year)', 'reported', True)}
{th(f'Industry CAR {REACTION_EVENT}', 'estimate', True)}{own_th}</tr></thead><tbody>{summary}</tbody></table>
<h2>How the profiles are built</h2>
<p>SIC code and filings come from the EDGAR submissions API. Geographic revenue comes from the SEC Financial Statement and
Notes data sets: revenue facts of the 10-K whose only dimension is the geographic axis, divided by the undimensioned
revenue of the same tag. When a company tags geography only inside one segment, that segment is shown and labelled.
Tariff sentences are every sentence of the 10-K's visible text containing "tariff"; the page quotes the first three in Item 1A
and the first two anywhere that carry a $ or % figure. Quotes are copied from the cached text without editing, and the
tests check that each one is in it. Amounts inside quotes are in the filing's own units (Deere writes in millions).
{how_own}All quotes are in <a href="company_quotes.csv">company_quotes.csv</a>,
the summary in <a href="company_profiles.csv">company_profiles.csv</a>{own_csv}.</p>
{sections}
"""
    return page("Company exposure profiles", body)


def write(out: Path, results: pd.DataFrame, labels: dict[str, str], scores: pd.DataFrame | None = None,
          extract_dir: Path = paths.EXTRACT, stock_cars: pd.DataFrame | None = None) -> list[Path]:
    profiles = build(results, scores, extract_dir, stock_cars)
    out.mkdir(parents=True, exist_ok=True)
    written = []
    p = out / "companies.html"
    p.write_text(companies_page(profiles, labels, have_stocks=stock_cars is not None))
    written.append(p)
    p = out / "company_profiles.csv"
    table(profiles).to_csv(p, index=False, float_format="%.6f")
    written.append(p)
    p = out / "company_quotes.csv"
    quotes_table(profiles).to_csv(p, index=False)
    written.append(p)
    if stock_cars is not None:
        p = out / "company_cars.csv"
        stock_cars.to_csv(p, index=False, float_format="%.6f")
        written.append(p)
    return written
