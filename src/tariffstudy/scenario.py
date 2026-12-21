"""What-if ranges for a proposed tariff, built from past estimated sensitivities.

Everything this module projects is a hypothetical scenario, not a statistical
estimate and not a forecast: no market has reacted to the proposed action, so
the numbers only say what the past reactions would imply if a new action
worked the same way. Every projected value carries the tag "scenario" in the
CSV and the page (shown as "hypothetical scenario", kinds.py) and starts with
[hypothetical scenario] on the command line.

The steps:

1. Exposure of each industry to the proposal. For a tariff on partner P and
   HS chapters C, an industry's exposure is the share of its imports that the
   tariff would cover, from the last full trade year in the extract:

       x_i = imports of industry i from P in chapters C / imports of industry i from the World

   Chapters are spread over industries by the HS-to-industry crosswalk. A
   tariff on all chapters from China gives exactly the China import share of
   exposure.py, the measure the sensitivities are estimated on.

2. Past sensitivities. For each past escalation on China with a single added
   rate quoted from its Federal Register notice (data/scenario_event_rates.csv),
   the per-event slope b_e of CAR on China import share (regression.py) is
   divided by the added rate r_e in percentage points:

       s_e = b_e / r_e   (CAR per unit of exposure per point of tariff)

   Dividing by the rate assumes the reaction grows in proportion to the rate.
   The past rates run from 10 to 25 points; a proposal outside that range is
   flagged as an extrapolation.

3. A range for the sensitivity of a new action. With n past sensitivities of
   mean m and sample standard deviation sd, the 95% prediction interval for
   one more draw from the same distribution is

       m +/- t(0.975, n - 1) * sd * sqrt(1 + 1/n)

   The t quantile and the sqrt(1 + 1/n) term both grow as n falls, so for the
   same spread the range is wider when fewer past events back it. At least
   two events are needed; one event says nothing about how much a reaction
   varies from action to action.

4. The projected industry reaction is x_i * rate * (that range), with the
   centre x_i * rate * m. The plain range of the past actions,
   x_i * rate * [min s_e, max s_e], is shown next to it.
"""

from __future__ import annotations

import html
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import comtrade, crosswalk, events as events_mod, exposure, extract, federal_register, paths, regression
from .kinds import badge, bracket
from .report import GRID, INK, INK2, figure, page, pct, th

TAG = "scenario"
RATES_CSV = paths.DATA / "scenario_event_rates.csv"
MEASURE = "china_import_share"   # sensitivities are slopes of CAR on this exposure
LEVEL = 0.95
MIN_EVENTS = 2

SOURCE_SCENARIO = ("UN Comtrade US imports by partner and HS chapter through this repo's crosswalk; "
                   "past per-event slopes of CAR on China import share divided by the Federal Register "
                   "rate; what-if range by this repo")
SOURCE_SENS = ("Kenneth R. French Data Library returns and UN Comtrade trade; per-event OLS slopes by this repo; "
               "added tariff rates quoted from the Federal Register notices")

# Illustrative proposals shown on the report page. They are not forecasts of any
# announced action; the CLI takes any partner, chapters and rate.
EXAMPLES = [
    ("S1", "25% on all imports from China", 156, "all", 25.0),
    ("S2", "25% on machinery, electrical equipment and vehicles from Mexico (HS 84, 85, 87)",
     484, "84,85,87", 25.0),
    ("S3", "25% on apparel, footwear and furniture from Viet Nam (HS 61, 62, 64, 94)",
     704, "61,62,64,94", 25.0),
]


class ScenarioError(ValueError):
    pass


@dataclass(frozen=True)
class Proposal:
    partner_code: int
    chapters: tuple[str, ...]   # empty tuple = every chapter
    rate_pp: float
    label: str = ""
    scenario_id: str = "S"

    @property
    def partner(self) -> str:
        return comtrade.PARTNERS[self.partner_code]

    @property
    def chapters_text(self) -> str:
        return "all" if not self.chapters else ",".join(self.chapters)


@dataclass
class Sensitivity:
    """Per-event sensitivities and the prediction range for a new action."""
    table: pd.DataFrame          # event_id, slope, se, added_rate_pp, per_point, tag
    n: int
    mean: float
    sd: float
    low: float
    high: float
    multiplier: float            # t(0.975, n - 1) * sqrt(1 + 1/n)

    @property
    def events(self) -> list[str]:
        return list(self.table.event_id)


@dataclass
class Projection:
    proposal: Proposal
    base_year: int
    sens: Sensitivity
    industries: pd.DataFrame     # one row per industry with imports, tag "scenario"
    warnings: list[str] = field(default_factory=list)


# --- inputs ------------------------------------------------------------------------------------

def load_rates(path: Path = RATES_CSV, evs: list[events_mod.Event] | None = None) -> pd.DataFrame:
    """The hand-entered added rate per past event, checked against the event table."""
    frame = pd.read_csv(path, dtype={"event_id": str, "fr_document": str, "quote": str, "note": str})
    evs = {e.event_id: e for e in (evs if evs is not None else events_mod.load())}
    for r in frame.itertuples():
        e = evs.get(r.event_id)
        if e is None:
            raise ScenarioError(f"{r.event_id}: not in the event table")
        if e.direction != "escalation":
            raise ScenarioError(f"{r.event_id}: only escalations have an added rate")
        if r.fr_document not in e.fr_documents:
            raise ScenarioError(f"{r.event_id}: {r.fr_document} is not one of its documents")
        if not r.added_rate_pp > 0:
            raise ScenarioError(f"{r.event_id}: added rate must be positive")
    if frame.event_id.duplicated().any():
        raise ScenarioError("duplicate event_id in the rate table")
    return frame


def quote_in_text(quote: str, text: str) -> bool:
    """True when `quote` appears in `text` once both have their whitespace collapsed."""
    norm = lambda s: " ".join(s.split())
    return norm(quote) in norm(text)


def check_quotes(rates: pd.DataFrame) -> list[str]:
    """Event ids whose quoted rate sentence is not in the cached Federal Register text."""
    return [r.event_id for r in rates.itertuples()
            if not quote_in_text(r.quote, federal_register.load_text(r.fr_document))]


def resolve_partner(value: str | int) -> int:
    """A Comtrade partner code from a code, an ISO3 code or a name with chapter data."""
    text = str(value).strip()
    named = {k: v for k, v in comtrade.PARTNERS.items() if k != exposure.WORLD}
    if text.isdigit() and int(text) in named:
        return int(text)
    iso = {"CAN": 124, "CHN": 156, "DEU": 276, "JPN": 392, "KOR": 410, "MEX": 484, "IND": 699,
           "VNM": 704, "GBR": 826}
    if text.upper() in iso:
        return iso[text.upper()]
    for code, name in named.items():
        if text.lower() == name.lower():
            return code
    raise ScenarioError(f"partner {value!r} has no chapter data; use one of "
                        + ", ".join(f"{n} ({c})" for c, n in named.items()))


def parse_chapters(value: str, known: list[str]) -> tuple[str, ...]:
    """'all' -> (); '84, 85,87' -> ('84', '85', '87'), each checked against the chapter list."""
    if value.strip().lower() == "all":
        return ()
    out = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        ch = part.zfill(2)
        if ch not in known:
            raise ScenarioError(f"HS chapter {part!r} is not in the trade data")
        if ch not in out:
            out.append(ch)
    if not out:
        raise ScenarioError("no HS chapters given")
    return tuple(sorted(out))


# --- step 1: exposure ---------------------------------------------------------------------------

def covered_share(hs2: pd.DataFrame, table: pd.DataFrame, proposal: Proposal,
                  year: int | None = None) -> tuple[int, pd.DataFrame]:
    """(base year, one row per industry with imports, covered imports and the covered share)."""
    year = int(year if year is not None else hs2.year.max())
    rows = hs2[(hs2.year == year) & (hs2.flow == "M")]
    world = crosswalk.allocate(rows[rows.partner_code == exposure.WORLD], table)
    part = rows[rows.partner_code == proposal.partner_code]
    if part.empty:
        raise ScenarioError(f"no {year} imports from {proposal.partner} in the extract")
    if proposal.chapters:
        part = part[part.hs_chapter.isin(proposal.chapters)]
    covered = crosswalk.allocate(part, table) if len(part) else world.iloc[0:0]
    out = (world.groupby("industry")["value_usd"].sum().rename("imports_usd").to_frame()
           .join(covered.groupby("industry")["value_usd"].sum().rename("covered_imports_usd"))
           .fillna({"covered_imports_usd": 0.0}))
    out = out[out.imports_usd > 0]
    out["exposure"] = out.covered_imports_usd / out.imports_usd
    if (out.exposure > 1 + 1e-9).any():
        raise ScenarioError("covered imports exceed imports from the World")
    return year, out.reset_index()


# --- steps 2 and 3: sensitivities and their range ----------------------------------------------

def multiplier(n: int, level: float = LEVEL) -> float:
    """t(level, n - 1) * sqrt(1 + 1/n): the prediction-interval half width in standard deviations."""
    if n < MIN_EVENTS:
        raise ScenarioError(f"need at least {MIN_EVENTS} past events for a range, have {n}")
    return float(stats.t.ppf(0.5 + level / 2, n - 1) * math.sqrt(1 + 1 / n))


def prediction_range(values, level: float = LEVEL) -> tuple[float, float, float, float, float]:
    """(mean, sd, low, high, multiplier) of the prediction interval for one more value."""
    v = np.asarray(values, dtype=float)
    k = multiplier(len(v), level)
    m, sd = float(v.mean()), float(v.std(ddof=1))
    return m, sd, m - k * sd, m + k * sd, k


def sensitivities(cars: pd.DataFrame, scores: pd.DataFrame, rates: pd.DataFrame,
                  event_ids: list[str] | None = None) -> Sensitivity:
    """Per-event slope of CAR on China import share, divided by the added rate."""
    rates = rates.set_index("event_id")
    ids = list(rates.index) if event_ids is None else list(event_ids)
    missing = [e for e in ids if e not in rates.index]
    if missing:
        raise ScenarioError(f"no added rate for {missing}; events with one: {list(rates.index)}")
    slopes = regression.per_event(cars[cars.event_id.isin(ids)], scores[scores.event_id.isin(ids)], MEASURE)
    slopes = slopes.set_index("event_id").reindex(ids)
    if slopes.slope.isna().any():
        raise ScenarioError(f"no CARs for {list(slopes.index[slopes.slope.isna()])}")
    tab = pd.DataFrame({
        "event_id": ids,
        "slope": slopes.slope.to_numpy(),
        "se": slopes.se.to_numpy(),
        "added_rate_pp": rates.loc[ids, "added_rate_pp"].astype(float).to_numpy(),
    })
    tab["per_point"] = tab.slope / tab.added_rate_pp
    tab["tag"] = "estimate"
    m, sd, lo, hi, k = prediction_range(tab.per_point)
    return Sensitivity(tab, len(tab), m, sd, lo, hi, k)


def by_event_count(sens: Sensitivity, level: float = LEVEL) -> pd.DataFrame:
    """The range per point of tariff when only the first k past events (in date order) are used."""
    rows = []
    for k in range(MIN_EVENTS, sens.n + 1):
        used = sens.table.per_point.iloc[:k]
        m, sd, lo, hi, mult = prediction_range(used, level)
        rows.append({"n_events": k, "events": ",".join(sens.table.event_id.iloc[:k]), "mean": m, "sd": sd,
                     "multiplier": mult, "low": lo, "high": hi, "width": hi - lo, "tag": TAG})
    return pd.DataFrame(rows)


# --- step 4: projection -------------------------------------------------------------------------

def project(proposal: Proposal, exp: pd.DataFrame, sens: Sensitivity, base_year: int) -> Projection:
    """Projected CAR range per industry; every value column is a scenario."""
    if not proposal.rate_pp > 0:
        raise ScenarioError("the proposed rate must be positive")
    out = exp.copy()
    k = out.exposure * proposal.rate_pp
    out["central"] = k * sens.mean
    out["low"] = k * sens.low
    out["high"] = k * sens.high
    out["past_low"] = k * sens.table.per_point.min()
    out["past_high"] = k * sens.table.per_point.max()
    out = out.sort_values(["exposure", "industry"], ascending=[False, True], ignore_index=True)
    out.insert(0, "industry_rank", range(1, len(out) + 1))
    out["n_events"] = sens.n
    out["tag"] = TAG
    warn = []
    r = sens.table.added_rate_pp
    if not r.min() <= proposal.rate_pp <= r.max():
        past = f"{r.min():g}" if r.min() == r.max() else f"{r.min():g} to {r.max():g}"
        warn.append(f"The proposed rate of {proposal.rate_pp:g} points is outside the {past} points of the "
                    "past actions, so the range is a straight-line extrapolation.")
    if proposal.partner_code != exposure.CHINA:
        warn.append(f"The sensitivities come from actions on China; applying them to {proposal.partner} "
                    "assumes markets react to an industry's import share from that partner the same way.")
    if sens.n < 4:
        warn.append(f"Only {sens.n} past events back the range, so it is very wide.")
    return Projection(proposal, base_year, sens, out, warn)


def run(proposal: Proposal, cars: pd.DataFrame, scores: pd.DataFrame, event_ids: list[str] | None = None,
        extract_dir: Path = paths.EXTRACT, table: Path = paths.CROSSWALK) -> Projection:
    hs2, _, chapters = comtrade.load()
    frame = crosswalk.load(table, sic_map=extract.load_sic_map(extract_dir),
                           chapters=list(chapters["hs_chapter"]))
    rates = load_rates()
    sens = sensitivities(cars, scores, rates, event_ids)
    year, exp = covered_share(hs2, frame, proposal)
    return project(proposal, exp, sens, year)


def frame(p: Projection) -> pd.DataFrame:
    """The projection as one flat table with the proposal on every row."""
    out = p.industries.copy()
    pr = p.proposal
    head = {"scenario_id": pr.scenario_id, "label": pr.label, "partner": pr.partner,
            "chapters": pr.chapters_text, "rate_pp": pr.rate_pp, "base_year": p.base_year,
            "events": ",".join(p.sens.events)}
    for i, (k, v) in enumerate(head.items()):
        out.insert(i, k, v)
    return out


def covered(p: Projection) -> pd.DataFrame:
    """Industries with some covered imports, most exposed first."""
    return p.industries[p.industries.exposure > 0]


def summary_lines(p: Projection, n: int = 10) -> list[str]:
    """Plain lines for the command line; every line with a projected number starts with [hypothetical scenario]."""
    pr, s = p.proposal, p.sens
    lines = [f"{bracket(TAG)} What-if: {pr.rate_pp:g}% added tariff on imports from {pr.partner}, HS chapters "
             f"{pr.chapters_text}; exposure from {p.base_year} imports. Not an estimate: no market has reacted.",
             f"{bracket(TAG)} Built from {s.n} past actions on China ({', '.join(s.events)}): CAR per 10 points of "
             f"import share per 10 points of tariff {s.mean * 100:+.3f}% "
             f"(95% prediction range {s.low * 100:+.3f}% to {s.high * 100:+.3f}%)."]
    for r in covered(p).head(n).itertuples():
        lines.append(f"{bracket(TAG)} {r.industry:<6} covered import share {r.exposure * 100:5.1f}%: projected CAR "
                     f"{pct(r.central)}, range {pct(r.low)} to {pct(r.high)}")
    lines += [f"{bracket(TAG)} Note: {w}" for w in p.warnings]
    return lines


# --- report page --------------------------------------------------------------------------------

def range_chart(p: Projection, title: str, n: int = 12) -> str:
    """Horizontal ranges for the n most exposed industries: a bar from low to high, a dot at the centre."""
    rows = covered(p).head(n).reset_index(drop=True)
    row_h, top, left, right, width = 18, 50, 70, 30, 900
    plot_w = width - left - right
    height = top + row_h * len(rows) + 30
    lo, hi = min(rows.low.min(), 0.0), max(rows.high.max(), 0.0)
    pad = (hi - lo) * 0.05 or 0.01
    lo, hi = lo - pad, hi + pad
    x = lambda v: left + (v - lo) / (hi - lo) * plot_w
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" '
             f'role="img" aria-label="{html.escape(title)}">',
             f'<text x="{left}" y="16" font-size="13" fill="{INK}">{html.escape(title)}</text>']
    span = hi - lo
    step = next((s for s in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5) if span / s <= 10), 1.0)
    t = math.floor(lo / step + 1) * step
    while t < hi:
        parts.append(f'<line x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top - 6}" y2="{height - 26}" '
                     f'stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{x(t):.1f}" y="{height - 10}" font-size="11" fill="{INK2}" '
                     f'text-anchor="middle">{round(t * 100, 6):+g}%</text>')
        t += step
    parts.append(f'<line x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{top - 6}" y2="{height - 26}" '
                 f'stroke="{INK}" stroke-width="1"/>')
    for i, r in rows.iterrows():
        cy = top + i * row_h + row_h / 2
        tip = (f"{r.industry} (hypothetical scenario): covered import share {r.exposure * 100:.1f}%, projected CAR "
               f"{pct(r.central)}, range {pct(r.low)} to {pct(r.high)}")
        parts.append(f'<g class="bar" data-tag="{TAG}"><title>{html.escape(tip)}</title>')
        parts.append(f'<rect x="{x(r.low):.1f}" y="{cy - 5:.1f}" width="{max(x(r.high) - x(r.low), 1):.1f}" '
                     f'height="10" fill="#ffffff" stroke="{INK2}" stroke-dasharray="3 2"/>')
        parts.append(f'<circle cx="{x(r.central):.1f}" cy="{cy:.1f}" r="3.5" fill="{INK}"/>')
        parts.append(f'<text x="{left - 6}" y="{cy + 4:.1f}" font-size="11" fill="{INK}" '
                     f'text-anchor="end">{html.escape(r.industry)}</text>')
        parts.append("</g>")
    parts.append("</svg>")
    return "\n".join(parts)


def _sens_rows(sens: Sensitivity, labels: dict[str, str]) -> str:
    return "".join(
        f"<tr><td>{r.event_id}</td><td>{html.escape(labels.get(r.event_id, ''))}</td>"
        f"<td class=num>{r.added_rate_pp:g}</td><td class=num>{r.slope * 0.1 * 100:+.2f}%</td>"
        f"<td class=num>{r.per_point * 100:+.3f}%</td></tr>"
        for r in sens.table.itertuples())


def _count_rows(counts: pd.DataFrame) -> str:
    return "".join(
        f"<tr><td class=num>{r.n_events}</td><td>{r.events}</td><td class=num>{r.multiplier:.2f}</td>"
        f"<td class=num>{r.mean * 100:+.3f}%</td><td class=num>{r.low * 100:+.3f}% to "
        f"{r.high * 100:+.3f}%</td><td class=num>{r.width * 100:.3f}%</td></tr>"
        for r in counts.itertuples())


def _projection_block(p: Projection) -> str:
    pr = p.proposal
    rows = "".join(
        f"<tr><td>{html.escape(r.industry)}</td><td class=num>{r.exposure * 100:.1f}%</td>"
        f"<td class=num>{r.covered_imports_usd / 1e9:,.1f}</td>"
        f"<td class=num data-tag=\"{TAG}\">{pct(r.central)}</td>"
        f"<td class=num data-tag=\"{TAG}\">{pct(r.low)} to {pct(r.high)}</td>"
        f"<td class=num data-tag=\"{TAG}\">{pct(r.past_low)} to {pct(r.past_high)}</td></tr>"
        for r in covered(p).head(12).itertuples())
    warn = "".join(f"<li>{html.escape(w)}</li>" for w in p.warnings)
    n = min(12, len(covered(p)))
    chart = range_chart(p, f"{pr.scenario_id}: projected CAR range, {n} most exposed industries (hypothetical scenario)")
    return f"""
<section id="{pr.scenario_id}" class="scenario" data-tag="{TAG}">
<h2>{html.escape(pr.scenario_id)}: {html.escape(pr.label)} {badge(TAG)}</h2>
<p>Partner: {html.escape(pr.partner)}; HS chapters: {html.escape(pr.chapters_text)}; added rate {pr.rate_pp:g} points;
exposure from {p.base_year} US imports. {p.industries.exposure.gt(0).sum()} of {len(p.industries)} industries
with imports have some covered imports.</p>
{('<ul>' + warn + '</ul>') if warn else ''}
{figure(chart, TAG, SOURCE_SCENARIO, "Dashed boxes are 95% prediction ranges and dots the centres of the projected CAR over days 0 to +1. A what-if, not an estimate; industry portfolios, not individual stocks.", chart=f"scenario:{pr.scenario_id}")}
<table data-source="{html.escape(SOURCE_SCENARIO)}"><thead><tr>{th('Industry')}
{th('Covered import share', 'reported', True)}{th('Covered imports, USD bn', 'reported', True)}
{th('Projected CAR, centre', TAG, True)}{th('95% prediction range', TAG, True)}{th('Range of the past actions', TAG, True)}</tr></thead>
<tbody>{rows}</tbody></table>
</section>"""


def scenario_page(projections: list[Projection], counts: pd.DataFrame, labels: dict[str, str]) -> str:
    sens = projections[0].sens
    blocks = "".join(_projection_block(p) for p in projections)
    style = ("<style>.scenario{border:2px dashed #999;padding:4px 14px 12px;margin:18px 0}"
             ".banner{border:2px dashed #999;padding:10px 14px;background:#fafafa}</style>")
    body = f"""{style}
<p><a href="index.html">Back to the event study</a></p>
<h1>What-if scenarios {badge(TAG)}</h1>
<div class="banner"><strong>Every projected number on this page is a hypothetical scenario: not a statistical estimate and not a forecast.</strong>
No market has reacted to these proposals. The ranges only say what the past reactions to {sens.n} US
tariff actions on China would imply if a new action worked the same way. The past reactions themselves
were small and mixed in sign, so the ranges include zero.</div>
<h2>Past sensitivities used {badge("estimate")}</h2>
<p>For each past action, the slope of the industry CAR (days 0 to +1) on the share of the industry's
imports that came from China, divided by the added tariff rate quoted from the action's Federal Register notice.
The 95% prediction range for one more action is the mean plus or minus t(0.975, n-1) times the standard
deviation times the square root of 1 + 1/n.</p>
<table data-source="{html.escape(SOURCE_SENS)}"><thead><tr>{th('Event')}{th('Action')}
{th('Added rate, points', 'reported', True)}{th('Slope per 10 points of import share', 'estimate', True)}
{th('Per 10 points of share, per 10 points of tariff', 'estimate', True)}</tr></thead><tbody>{_sens_rows(sens, labels)}</tbody></table>
<h2>Fewer past events, wider range {badge(TAG)}</h2>
<p>The range for a new action's sensitivity when only the first k past actions are used, in date order.
The multiplier, t(0.975, k-1) times the square root of 1 + 1/k, falls as k grows; the width also moves with
how much the k sensitivities happen to differ.</p>
<table data-source="{html.escape(SOURCE_SENS)}"><thead><tr>{th('Past events', 'reported', True)}{th('Events used')}
{th('Multiplier', TAG, True)}{th('Mean per 10 x 10 points', TAG, True)}{th('95% prediction range', TAG, True)}
{th('Width', TAG, True)}</tr></thead><tbody>{_count_rows(counts)}</tbody></table>
{blocks}
<p>Data: <a href="scenario_results.csv">scenario_results.csv</a> (every row tagged scenario, shown as hypothetical scenario).
Run your own: <code>tariffstudy scenario --partner MEX --chapters 84,85,87 --rate 25</code>.</p>
"""
    return page("What-if scenarios (hypothetical, not estimates)", body)


def write(out: Path, cars: pd.DataFrame, scores: pd.DataFrame, labels: dict[str, str]) -> list[Path]:
    hs2, _, chapters = comtrade.load()
    known = list(chapters["hs_chapter"])
    projections = []
    for sid, label, code, chs, rate in EXAMPLES:
        prop = Proposal(code, parse_chapters(chs, known), rate, label, sid)
        projections.append(run(prop, cars, scores))
    counts = by_event_count(projections[0].sens)
    out.mkdir(parents=True, exist_ok=True)
    p = out / "scenario.html"
    p.write_text(scenario_page(projections, counts, labels))
    written = [p]
    p = out / "scenario_results.csv"
    pd.concat([frame(x) for x in projections], ignore_index=True).to_csv(p, index=False, float_format="%.6f")
    written.append(p)
    p = out / "scenario_by_event_count.csv"
    counts.to_csv(p, index=False, float_format="%.8f")
    written.append(p)
    return written
