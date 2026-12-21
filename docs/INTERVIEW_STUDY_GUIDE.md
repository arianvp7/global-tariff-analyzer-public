# Interview study guide: Global Tariff Analyzer

Use this guide to explain the project accurately in an interview. Each section gives the facts to know and the wording
to use. Check the live site before quoting a number: https://arianvp7.github.io/global-tariff-analyzer-public/

## 1. Two versions: know which one you are describing

| | Public website and repository | Private full study |
|---|---|---|
| Where | `arianvp7/global-tariff-analyzer-public`, GitHub Pages | `arianvp7/global-tariff-analyzer` (private) |
| Data | only sources whose terms allow republishing: Federal Register, USTR, SEC EDGAR, Federal Reserve Board, World Bank WDI (CC BY 4.0), BLS price indexes, Natural Earth | adds Ken French daily industry returns, UN Comtrade trade shares and WITS tariff rates, which may not be redistributed |
| Industry impact | abnormal change in BLS **producer and import prices** after each announcement | abnormal **stock returns** (CAR) of 49 industries |
| Company view | 10-K exposure + the BLS price index of the company's industry | 10-K exposure + the industry's CAR |
| What-if | price response to a hypothetical China tariff, from 6 past China actions | CAR response scaled by China import exposure |
| Also | world tariff map, timeline, dollar index, source search, methodology | exposure spread, placebo test, regression |

You can show the private version on your own laptop, but not publish it.

## 2. The 30-second pitch

"I directed an AI-assisted build of a public tariff research dashboard. It takes the 12 dated US tariff announcements
since 2018 from the Federal Register and asks what happened next: how producer and import prices moved in 39 BLS
price indexes, with confidence intervals, and what a hypothetical new tariff on China would imply if it worked like
past ones. It also maps applied tariff rates worldwide, quotes what 15 companies say about tariffs in their 10-Ks,
and has a search that only quotes official documents. The part I'm proudest of is the data discipline: I checked
every source's licence and rebuilt the features whose data couldn't legally be republished, and every number is
labelled as observed data, a historical estimate, or a hypothetical scenario."

## 3. Business value

- **Users:** sourcing and procurement teams, corporate strategy, equity and credit analysts, trade-policy researchers.
- **Questions it answers:** Did prices in my industry move after past tariff announcements, and how sure can we be?
  What did the official notice actually say? How exposed does a company say it is? What range of price response is
  consistent with past China actions for a given rate?
- **Why the labelling matters:** decision makers over-trust point estimates. Intervals, "not a forecast" labels and
  extrapolation warnings separate research from a guess.

## 4. Methodology of the public price study (`src/tariffstudy/pricestudy.py`)

1. **Data.** 39 monthly BLS series, 2016–2025: 32 industry producer price indexes (NAICS), 1 commodity index
   (soybeans), and 6 import price indexes (all imports and imports from China, Canada, Mexico, Japan and the EU).
2. **Normal trend.** Monthly log changes. The estimation window is the 24 months before the announcement month; its
   mean change m and standard deviation sd describe "normal".
3. **Abnormal change.** For a window of k = 3 or 6 months: abnormal = actual log change over k months − k·m.
4. **Uncertainty.** se = sd·√(k + k²/24): the first term is the noise of k new months, the second the error in the
   estimated trend. A 95% interval uses the t distribution with 23 degrees of freedom.
5. **What-if.** For the six past China actions with a quoted added rate (E02, E03, E04, E05, E06, E08: 25, 25, 10, 10,
   15 and 10 points), abnormal change ÷ rate = sensitivity per tariff point. Their mean and a prediction interval,
   mean ± t·sd·√(1 + 1/n), are multiplied by the rate you enter. Outside 10–25 points the page warns that this is an
   extrapolation.
6. **Verification.** Five unit tests check the formulas against hand calculations; a JavaScript test checks that the
   browser's what-if equals the Python one for every industry.

**Results you can quote (3-month window, check the site first):**
- Iron and steel mills PPI after the February 2025 steel and aluminum restoration (E09): +17.6%, 95% interval +3.4%
  to +31.8%. After the auto tariffs (E10): +23.7% (+9.6% to +37.8%).
- Alumina and aluminum PPI after the March 2018 Section 232 proclamations (E01): +5.4% (+1.8% to +8.9%).
- Import prices from China after E10: −1.7% (−2.3% to −1.0%). That is consistent with exporters absorbing part of
  the tariff, but the data cannot prove it.
- Overall: 76 of 468 index-event pairs have a 95% interval that excludes zero at 3 months (89 at 6 months). About 23
  would do so by chance alone, so treat single results with care.

## 5. Methodology of the private stock-return study (only if asked)

Market-model event study: R_i = α + β·R_m + ε fitted on trading days −250 to −30, CAR over days 0 and +1 with a
prediction-variance standard error; exposure = China import share via an HS-to-industry crosswalk; high-minus-low
exposure spread with a bootstrap interval; a placebo test on random non-event days; regression of CAR on exposure.
Most individual industry CARs are not significant.

## 6. Technical implementation

- **Python:** pandas, statsmodels, scipy, DuckDB. `scripts/export_web.py` writes one JSON file per dataset, each tagged
  with its kind (observed / estimate / scenario), licence and source. A licence profile decides what may be written.
- **Front end:** plain ES modules, no build step, vendored D3 (Equal Earth map, interval charts, line charts), hash
  routing, dark/light theme, accessibility (skip link, ARIA, keyboard navigation), CSV/JSON downloads.
- **Source search (not generative AI):** keyword retrieval over 15,166 passages from 16 Federal Register documents
  and 15 10-Ks, running in the browser. Version 1 (BM25) always showed something: on 120 hand-written questions it
  answered 48 of 59 answerable questions but declined 0 of 50 that it could not answer. Version 2 shows a passage
  only if it contains at least 50% of the question's rarity-weighted words. It searches only a company's own 10-K
  when the question names that company, and it lists the words it found nowhere. Result: 53 of 59 answered, 36 of
  50 declined. The threshold was tuned on the 24 development questions only, to avoid fitting it to the test set.
- **Testing:**
  - Private repository: 655 pytest tests (635 pass, 20 skip); 11 JavaScript unit tests, including golden tests
    against the Python code and a search-quality regression test; Playwright tests of every page on desktop and mobile.
  - Public repository: the same suite in GitHub Actions. Tests that need restricted data are skipped with a stated
    reason, never counted as passed.
- **Security:** static site, strict Content Security Policy, all data escaped, no cookies, accounts, API keys or
  third-party requests. CI runs a secret and personal-data scan, a dependency audit and a licence gate.
- **Deployment:** GitHub Pages ($0). The deploy workflow refuses any build whose manifest is not "public". The public
  repository is a clean export with a fresh git history, because the private history contains restricted files.

## 7. The licensing story (a strong behavioural answer)

Five sources had unclear or restrictive terms. Reading each provider's own terms showed:

- **Ken French data:** redistribution is forbidden in any form.
- **FRED's copy of the dollar index:** FRED's terms restrict it, but the Federal Reserve Board's own copy is public
  domain.
- **WITS:** could not be confirmed.
- **UN Comtrade:** forbids redistribution.
- **US Census API:** needs a key and has no explicit reuse statement.

So the public build:

- uses the Board's dollar-index series;
- uses World Bank WDI tariff rates (CC BY 4.0) instead of WITS;
- uses BLS price indexes (public domain) for industry impact.

It excludes everything else, and the code enforces this. The trade-off to state plainly: the public site measures
price effects, not stock-market reactions, because that is what the legal data support.

## 8. Likely questions

- *Why monthly prices instead of daily stock returns?* Licensing. Daily industry returns with redistribution
  permission were not available, but BLS price indexes are public domain. Prices also answer a business question
  directly: did input costs move?
- *How do you know an effect is the tariff?* You don't, fully. Monthly windows include other news, so this is
  evidence consistent with a tariff effect, not proof. Intervals, the 24-month baseline and the count of results
  expected by chance are on the page.
- *Why not an LLM assistant?* The budget was $0, and an LLM can produce fabricated citations. A hosted free tier would
  expose an API key in a static site. The search quotes sources verbatim and declines when the evidence is weak. The
  next step evaluated is in-browser semantic search, which still only quotes (`docs/AI_INTEGRATION.md`).
- *Biggest limitations?* There are 12 events, and the what-if rests on 6 of them. Industry-level data say nothing
  about a specific firm. WDI tariff rates miss Section 232/301 duties.

## 9. Who did what (be accurate)

- **Original study (tariff-event-study):** built with AI assistance (Claude Code) under Arian Vatanparast's direction.
  Its `docs/AUTHORSHIP.md` credits no file to him as author.
- **This project's new parts:** the export, web app, BLS price study, search v2, tests, licence work, public export
  and deployment. An AI coding assistant (Claude Code) wrote them in December 2026 at Arian's direction, and they
  were checked with automated tests and screenshots. Arian has not reviewed the code line by line.
- **What Arian can credibly claim:** choosing the project and its questions, setting the data-integrity, licensing and
  labelling rules, directing and checking the work, and explaining the methodology above. Say "I directed and
  reviewed an AI-assisted build", never "I wrote the code".
