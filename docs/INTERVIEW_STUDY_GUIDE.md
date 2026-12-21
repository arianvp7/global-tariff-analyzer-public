# Interview study guide: Global Tariff Analyzer

## Two versions: know which one you are describing

- **Public website and repository** (`arianvp7/global-tariff-analyzer-public`, GitHub Pages): announcement timeline
  with Federal Register sources, a world map of applied tariff rates (World Bank, CC BY 4.0), the Federal Reserve
  Board dollar index, 15 companies' 10-K exposure, and source search. It contains only data that may be republished.
- **Private full study** (`global-tariff-analyzer`, private): adds the industry event study, exposure spread,
  placebo test and what-if simulator. These are computed from Ken French returns, which may not be redistributed.
  You can show them on your own laptop, but not on the public site.

## The 30-second pitch

"I directed an AI-assisted build of a tariff research dashboard on top of an event study I had commissioned the same way. It takes the 12 dated US tariff announcements since
2018 from the Federal Register, measures how 49 US industries' stocks reacted in the two trading days after each one, and
checks whether industries that import more from China reacted differently. The full version has industry and company views and a
what-if simulator. The public site shows what may legally be republished: a world tariff map, an announcement
timeline with official sources, company 10-K exposure, and a search over the official documents that only quotes them. Every number is labelled as observed data, an estimate with uncertainty, or a
hypothetical scenario."

## Business value

- **Who would use it:** corporate strategy and sourcing teams, equity and credit analysts, trade-policy researchers.
- **Questions it answers:** Which industries are most exposed to a partner's imports? How did comparable industries
  react to past announcements, and with how much uncertainty? What does a proposed tariff imply, at most, for an
  industry like mine? What did the official notice actually say?
- **Why the labelling matters:** decision makers over-trust point estimates. Showing intervals, placebo bands and
  "not a forecast" labels is the difference between research and a guess dressed up as one.

## Statistical methodology (be ready to explain)

1. **Event study.** For each industry *i* and event, fit the market model R_i = α + β·R_m + ε on trading days −250 to
   −30. The abnormal return is the actual return minus α̂ + β̂·R_m; the CAR sums it over days 0 and +1. Its standard
   error is the prediction variance of the summed abnormal returns: the residual variance over the two days plus the
   estimation error of α̂ and β̂ (`eventstudy.abnormal_linear`), giving a t-statistic and a 95% interval.
2. **Exposure.** An industry's China import share = imports from China ÷ imports from the world, mapping HS chapters
   to industries with a hand-written crosswalk (some chapters are split by weights).
3. **Spread.** Average CAR of high-exposure minus low-exposure industries, with a bootstrap interval. Caveat: industries
   on the same day share news, so the bootstrap's independence assumption makes the interval too narrow.
4. **Placebo test.** The same spread on many random non-event days; if the real spread sits inside the placebo 95% band,
   it is not distinguishable from ordinary days.
5. **Regression.** CAR on exposure per event (OLS, HC1 robust SE) and pooled.
6. **What-if.** For each past China action, slope ÷ added rate = CAR per tariff point per unit of exposure. Six such
   values give a mean and a prediction interval (mean ± t₀.₉₇₅,ₙ₋₁·sd·√(1 + 1/n)). A proposal's range for an industry is
   exposure × rate × that interval. It is linear, assumes the next action resembles past ones, and warns when the rate
   is outside 10–25 points or the partner is not China.
7. **Honest result to quote:** most individual industry CARs are not significant; in the interval chart only a few
   events (for example E11, the April 2025 reciprocal-tariff order) show a spread whose interval excludes zero. Check
   the live numbers on the Overview page before quoting.

## Technical implementation

- **Python:** pandas, statsmodels, scipy, DuckDB (warehouse checked against the pandas results to 1e-10).
- **Export:** `scripts/export_web.py` turns the pipeline's outputs into JSON, one dataset per file, each tagged with
  kind, licence and source; three licence profiles from the same code.
- **Front end:** vanilla ES modules, no build step; D3 for the Equal Earth map, zoom, interval charts and line charts;
  hash routing; dark/light theme; accessibility (skip link, ARIA, keyboard-selectable countries); CSV/JSON downloads.
- **Source search (not generative AI):** BM25 implemented in JavaScript over 15,166 passages, ranked in the browser; refuses below a score
  threshold.
- **Testing:** private repository: 650 pytest tests (627 pass, 23 skip), 8 JS unit tests including a golden test that
  the JS what-if equals the Python one on all 29 industries, and Playwright browser tests of every page on desktop and
  mobile (28 for the full build, 26 for the public build). Public repository (GitHub Actions): 332 pass and 191 skip, each skip stating
  that it needs restricted data or a private-study document.
- **Security:** static site, strict CSP, escaped output, no secrets, dependency audit, licence gate in the export.
- **Licensing work (a good interview story):** three sources had unclear terms. Reading the providers' own pages
  showed that Ken French forbids redistribution, and that FRED's terms restrict its copy while the Federal Reserve
  Board's own site is public domain. WITS stayed unconfirmed. So the public build swaps in the Board's series and the
  World Bank WDI tariff indicators (CC BY 4.0), excludes the rest, and is published from a clean export with a fresh
  git history, because the private repository's history contains the restricted files.

## Likely questions

- *Why an event study instead of a regression on prices?* It isolates the announcement's effect from market-wide moves
  and gives a clean, testable question: was the return on these days unusual for this industry?
- *How do you know the effect is real?* Intervals, the placebo comparison, and robustness to other models/windows in
  the study code. Several events were anticipated, which biases CARs toward zero; they are flagged.
- *Why not use an LLM for the assistant?* $0 budget and no fabricated citations: retrieval returns the source's own
  words with a link. Free options were compared in docs/AI_INTEGRATION.md: hosted free tiers would expose a key in
  a static site; in-browser models are private but large. The recommended next step is in-browser semantic search,
  which still only quotes the sources.
- *Biggest limitation?* Twelve events, industry-level data, and tariff-rate data that miss Section 232/301 duties.

## Who did what (be accurate when you talk about it)

- **Original study (tariff-event-study):** developed with AI assistance (Claude Code) under Arian Vatanparast's
  direction; work was split into GitHub issues, done on branches, and merged from his account. Its own
  `docs/AUTHORSHIP.md` says the git history cannot show who typed each change and credits no file to him as its author.
  Say: "I directed and reviewed an AI-assisted build", not "I wrote every line".
- **This repository's new parts** (export script, web app, JS tests, browser tests, licence resolution, open-data
  fetcher, public export, deployment workflows, these docs): written by an AI coding assistant (Claude Code) on
  2026-12-21 at Arian's request, reviewed through automated tests and screenshots. Arian has
  not yet reviewed the code himself. An attempt to delegate the build to Codex produced only stubs and was discarded.
- **What Arian can credibly claim:** choosing the project and its questions, insisting on data integrity, licence and
  labelling rules, directing the work, and being able to explain the methodology above. Study this guide and the
  Methods page until you can explain every step without notes.
