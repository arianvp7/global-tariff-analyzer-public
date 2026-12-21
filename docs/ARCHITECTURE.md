# Architecture

## Layers

1. **Sources → extract** (reused, `src/tariffstudy/fetch.py`, `extract.py`, `comtrade.py`, `wits.py`, …). Public
   sources are fetched with row-limited, paused calls and cached. A small extract is committed (`data/extract`);
   UN Comtrade is downloaded at build time and git-ignored (its licence forbids redistribution).
2. **Warehouse and statistics** (reused). DuckDB stages returns, factors, events, trade and tariffs
   (`warehouse.py`, checked against the pandas results). `eventstudy.py` fits a market model per industry and event
   (estimation window −250..−30 trading days) and sums abnormal returns into CARs with standard errors.
   `spread.py` compares high- and low-China-exposure industries with a bootstrap interval; `placebo.py` repeats it on
   random non-event days; `regression.py` regresses CAR on exposure; `scenario.py` turns per-event slopes into a
   sensitivity per tariff point with a t-based prediction range.
   `pricestudy.py` (new, public build) does the same kind of analysis on monthly BLS price indexes: abnormal log
   change over 3 or 6 months against the trend of the previous 24 months, a 95% t interval, a per-tariff-point
   sensitivity over the six rated China actions, and a what-if with a prediction range. It is unit-tested against
   hand calculations (`tests/test_pricestudy.py`).
3. **Export** (new, `scripts/export_web.py`). Runs the pipeline once and writes one JSON file per dataset to
   `web/data/`, each with `meta = {kind, licence, derived, source, source_url, description, rows, latest_date}`,
   plus `manifest.json` (datasets, what was withheld and why, generation time, profile). Three profiles:
   `public` (public-domain/open only), `public --allow-unclear`, `full` (adds Ken French- and Comtrade-derived
   statistics; never raw USD trade values). Licence labels: `public-domain`, `open` (CC BY), `unclear`,
   `no-redistribution`. Ken French-derived estimates are `no-redistribution` since the library's page forbids
   redistribution in any form (re-read 2026-12-21).
   `scripts/fetch_open_data.py` downloads the two openly licensed replacements used by the public build: the H.10
   Broad Dollar Index directly from the Federal Reserve Board (not FRED) and the World Bank WDI applied tariff rates;
   it refuses to write the WDI file unless the indicator metadata still says CC BY-4.0. It also downloads 39 BLS
   price index series (public domain) through the keyless BLS API v1 and records the access date and the BLS
   disclaimer in the file header. Each company is linked to the BLS index of its industry by hand from its SIC code
   (`COMPANY_PRICE_SERIES` in `export_web.py`).
4. **Web app** (new, `web/`). No build step: `index.html`, `style.css`, `js/theme.js` (theme before first paint),
   `js/lib.mjs` (pure, unit-tested logic: coverage-rule search, both what-if projections, filters, CSV, formatters) and
   `js/app.mjs` (hash router, page renderers, D3 charts and map). D3 is vendored. Data are fetched lazily per page
   and cached; a dataset the manifest does not list is never requested. The industry, company and what-if pages fall
   back to the BLS price version when the stock-return datasets are absent; other panels show a "withheld" notice.

5. **Two repositories.** The PRIVATE development repository holds restricted extracts for offline tests (its history
   contains them, so its visibility is never changed; a `PRIVATE_REPOSITORY` marker lets the licence check allow
   them there only). `scripts/make_public_export.py` builds the PUBLIC repository from it: tracked files minus the
   restricted data, fixtures and the study's result documents, plus the public-profile `web/data`, with a fresh
   one-commit history. It refuses to run unless `web/data` is a public build without restricted datasets, then the
   export passes the strict licence check, the security scan and its own tests. In the export, a test that needs
   restricted data is reported as skipped with the reason (conftest hook), never as passed.
6. **Hosting.** GitHub Pages (free for public repositories) serves `web/` through `.github/workflows/pages.yml`,
   which refuses to deploy if `web/data/manifest.json` is not a public build.

## Key design decisions

- **Static site.** No server means $0 hosting, no attack surface beyond static files, and reproducible builds.
- **Licence as data.** The licence status travels with every dataset, so the UI and the tests can enforce it; the
  public build is produced by the same code with a flag.
- **What-if in the browser, verified against Python.** The JS port (`project`, `exposureFor`) is checked against
  `tariffstudy.scenario.run` for China/all chapters/+25 pp on all 29 industries (`web/tests/golden_scenario.json`).
- **Price what-if verified against Python.** `priceProject` equals `pricestudy.project` for every industry
  (`web/tests/lib.test.mjs`, which runs the Python code).
- **Retrieval, not generation.** "Source search" returns verbatim passages with citations and is labelled as
  keyword search, not generative AI. This keeps the $0 budget and avoids presenting generated text as research.
  Free AI options are compared in [AI_INTEGRATION.md](AI_INTEGRATION.md).
- **Security.** Strict CSP (scripts only from the site), all data escaped before insertion, only `https:` links
  rendered, `rel="noopener noreferrer"`, no cookies, no third-party requests, no secrets anywhere in the build.

## Data flow per page

| Page | Datasets |
|---|---|
| Overview | events, spread, event_summaries, group_paths |
| Map | world.geojson, wdi_tariff_rates, partner_import_shares, partner_actions, tariff_rates_by_chapter, hs_chapters |
| Timeline | events, announced_rates, dollar_index, dollar_moves |
| Industries | industry_cars, events (full); price_effects, price_series, events (public) |
| Companies | companies, company_industry_cars, events; company_price_links, price_effects (public) |
| What-if | scenario_sensitivity, scenario_exposure, hs_chapters (full); price_scenario (public) |
| Source search | passages |
| Methodology | manifest |

In the public build the datasets marked no-redistribution or unclear are absent; their panels show the reason and how
to reproduce them locally. Public build: events, announced_rates, passages, world.geojson, partner_actions,
hs_chapters, companies, dollar_index, dollar_moves, wdi_tariff_rates, price_series, price_effects, price_scenario,
company_price_links (14 datasets; 12 withheld).
