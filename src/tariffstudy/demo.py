"""`tariffstudy demo`: a five-step walk through the project in about a minute of reading.

Everything printed is computed here and now from the committed extract (and the UN Comtrade download
that the tests and the build also need); nothing is quoted from a file of stored results. The same
text, with the command and a talk track around it, is in docs/DEMO.md, and a test fails if the current
code no longer prints what that page shows.
"""

from __future__ import annotations

import textwrap

from . import assistant, comtrade, events, pipeline, regression, scenario

LEAD = pipeline.LEAD_EVENT                     # E11, the 2025-04-02 reciprocal tariff order
QUESTION = "What tariff applies to imported automobiles under the 2025 proclamation?"
OFF_TOPIC = "What is the best pizza topping in Naples?"
WHAT_IF = ("China", "all", 25.0)               # partner, HS chapters, added tariff in points
WIDTH = 110                                    # fits the 120-column terminal of docs/images/demo.gif
KIND = {"reported": "[historical result]", "estimate": "[statistical estimate]",
        "scenario": "[hypothetical scenario]"}


def pct(x: float) -> str:
    return f"{x * 100:+.2f}%"


def _wrap(text: str, indent: str = "    ") -> list[str]:
    return textwrap.wrap(text, 100, initial_indent=indent, subsequent_indent=indent + " ")


def fold(line: str, width: int = WIDTH) -> list[str]:
    """A long line as several, each continuation indented four spaces more than the line itself."""
    if len(line) <= width:
        return [line]
    lead = line[:len(line) - len(line.lstrip())]
    return textwrap.wrap(line.strip(), width, initial_indent=lead, subsequent_indent=lead + "    ",
                         break_on_hyphens=False)


def step_events(evs: list[events.Event], n_industries: int, lead: events.Event, day0) -> list[str]:
    early = sum(e.announce_date.year < 2025 for e in evs)
    return [
        "1. The question and the events",
        "   Around dated US tariff announcements, did industries with more trade with China react differently?",
        f"   {KIND['reported']} {len(evs)} dated US tariff actions ({early} in 2018-2019, {len(evs) - early} in 2025), "
        f"{n_industries} industry portfolios.",
        f"   {KIND['reported']} {lead.event_id}, announced {lead.announce_date}: {lead.label}.",
        f"   {KIND['reported']} Day 0 is {day0.date()}; the window is day 0 and day +1, because official "
        "records give a date but no time.",
    ]


def step_industries(results, lead_id: str, window: str) -> list[str]:
    e = results[results.event_id == lead_id].sort_values("car")
    sig = e[(e.ci_low > 0) | (e.ci_high < 0)]
    out = [f"2. What {lead_id} did to industries (CAR = return beyond what the market model expected, days {window})"]
    for label, rows in (("largest falls", e.head(3)), ("largest rises", e.tail(3).iloc[::-1])):
        parts = [f"{r.industry} {pct(r.car)} ({pct(r.ci_low)} to {pct(r.ci_high)})" for r in rows.itertuples()]
        out.append(f"   {KIND['estimate']} {label}: " + ", ".join(parts))
    out.append(f"   {KIND['estimate']} {len(sig)} of {len(e)} industries have a 95% interval that excludes zero "
               f"({len(e) * 0.05:.2f} expected by chance alone).")
    return out


def step_exposure(r: pipeline.RunResult, lead: events.Event) -> list[str]:
    lead_id = lead.event_id
    sp = r.spread.set_index("event_id")
    sl = r.slopes.set_index("event_id")
    pc = r.placebo.set_index("event_id")
    g = r.groups[r.groups.event_id == lead_id]
    high = g[g.group == "high"].sort_values("exposure", ascending=False)
    low = g[g.group == "low"]
    s, p, pooled_s, pooled_sl = sp.loc[lead_id], pc.loc[lead_id], sp.loc["pooled"], sl.loc["pooled"]
    return [
        "3. Did more China-exposed industries fall more?",
        f"   {KIND['reported']} Industries split into thirds by China's share of their trade in "
        f"{int(p.base_year)}: {len(high)} high, {len(low)} low; most exposed "
        + ", ".join(f"{x.industry} {x.exposure * 100:.1f}%" for x in high.head(3).itertuples()) + ".",
        f"   {KIND['estimate']} {lead_id} high minus low: {pct(s.spread)} (95% bootstrap interval "
        f"{pct(s.ci_low)} to {pct(s.ci_high)}).",
        f"   {KIND['estimate']} Placebo: on {int(p.n_placebo)} ordinary trading days of {lead.announce_date.year} in the "
        f"extract, {p.spread_share_as_extreme * 100:.1f}% had a spread at least as far from zero.",
        f"   {KIND['estimate']} All {int(pooled_s.n_events)} events pooled: spread {pct(pooled_s.spread)} "
        f"({pct(pooled_s.ci_low)} to {pct(pooled_s.ci_high)}), but the regression slope is "
        f"{pct(pooled_sl.slope * regression.PER_POINTS)} per {regression.PER_POINTS * 100:.0f} points of exposure (p {pooled_sl.p:.3f}): a mixed result, reported as found.",
    ]


def step_assistant(index: assistant.Index) -> list[str]:
    a = index.ask(QUESTION, k=1)
    h = a.hits[0]
    quote = h.text if len(h.text) <= 230 else h.text[:227].rsplit(" ", 1)[0] + " ..."
    b = index.ask(OFF_TOPIC)
    return [
        "4. The research assistant: quotes official documents with citations, or refuses",
        f'   $ python -m tariffstudy ask -k 1 "{QUESTION}"',
        f"   [1] {h.source.citation}",
        f"       coverage {h.coverage:.0%} of the question's weighted terms",
        *_wrap(f'"{quote}"', "       "),
        f'   $ python -m tariffstudy ask "{OFF_TOPIC}"',
        "   refused: no passage answers this" + (" (in no passage: " + ", ".join(b.missing_terms) + ")"
                                                  if b.missing_terms else "") + ".",
    ]


def step_scenario(results) -> list[str]:
    partner, chapters, rate = WHAT_IF
    _, _, chs = comtrade.load()
    prop = scenario.Proposal(scenario.resolve_partner(partner),
                             scenario.parse_chapters(chapters, list(chs["hs_chapter"])), rate, label="demo")
    p = scenario.run(prop, results, pipeline.exposure_scores())
    top = scenario.covered(p).iloc[0]
    return [
        f"5. What-if: a {rate:g}% tariff on all imports from {partner} (own page in the report, never mixed with estimates)",
        f"   {KIND['scenario']} Most exposed industry {top.industry}: {top.exposure * 100:.1f}% of its imports "
        f"covered, range {pct(top.low)} to {pct(top.high)} from {p.sens.n} past actions.",
        f"   {KIND['scenario']} " + ("The range spans zero: past reactions do not settle even the direction."
                                     if top.low < 0 < top.high else "The range does not span zero."),
    ]


def lines() -> list[str]:
    """The whole demo, from the committed extract and the Comtrade download (never the full French files or Yahoo)."""
    r = pipeline.run(prefer_full=False)
    evs = events.load()
    summary = next(s for s in r.summaries if s.event.event_id == LEAD)
    out = ["Tariff event study, five-step demo (python -m tariffstudy demo)",
           f"Data: {r.data_label}, and {comtrade.DATA_NOTE}.",
           "Not a stock prediction system; every number carries one of three labels.", ""]
    out += step_events(evs, summary.n_industries, summary.event, summary.day0) + [""]
    out += step_industries(r.results, LEAD, summary.window) + [""]
    out += step_exposure(r, summary.event) + [""]
    out += step_assistant(assistant.Index()) + [""]
    out += step_scenario(r.results) + [""]
    out.append("Full numbers: results.md. The report: python -m tariffstudy preview.")
    return [row for line in out for row in fold(line)]
