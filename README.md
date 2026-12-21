# Global Tariff Analyzer

A static research dashboard on US tariff announcements, applied tariff rates around the world, the trade-weighted
dollar, how US producer and import prices moved after each announcement, and the tariff exposure that US companies
describe in their annual reports. Every panel says whether it
shows **observed data**, a **historical estimate**, or a **hypothetical scenario**, and nothing here is a forecast.

**Live site:** https://arianvp7.github.io/global-tariff-analyzer-public/

![Global map with World Bank applied tariff rates](docs/screenshots/map-worldbank-dark.png)

![Industry impact: abnormal change of BLS price indexes after an announcement, with 95% intervals](docs/screenshots/industries-prices.png)

## What the public site contains

| Page | What it shows | Source and licence |
|---|---|---|
| Global map | Applied tariff rate (simple and trade-weighted mean, all products) of every economy with data, 2010 to latest; country search, zoom, details panel, CSV/JSON download | World Bank, World Development Indicators, TM.TAX.MRCH.SM.AR.ZS and TM.TAX.MRCH.WM.AR.ZS, **CC BY 4.0** |
| Timeline | 12 dated US tariff announcements (2018 to 2019 and 2025), their Federal Register documents, rates quoted from the notices, and the dollar index around each date | Federal Register / GPO, USTR (US government works); Federal Reserve Board H.10 (public domain) |
| Industry impact | Abnormal change of 32 industry producer price indexes, 1 commodity index and 6 import price indexes by origin over 3 or 6 months after each announcement, with 95% intervals; filters, sorting, interval chart, the index around the date | U.S. Bureau of Labor Statistics (public domain); calculation in `src/tariffstudy/pricestudy.py` |
| Company exposure | 15 US companies: revenue by geography and tariff sentences quoted from their latest 10-K, plus the BLS producer price index of each company's industry around each announcement | SEC EDGAR (public information); BLS |
| What-if simulator | Hypothetical: the price response of each industry to an added tariff on China that you choose, scaled from 6 past China actions, with a 95% prediction range and a warning outside the rates seen in the past | BLS; rates quoted from the Federal Register notices |
| Source search | Keyword search over 15,166 passages from the 16 Federal Register documents and 15 10-K filings; a passage is shown only if it contains at least half of the question's weighted words, so off-topic questions get "no supported answer"; a question naming a company searches only its 10-K | as above |
| Methodology & data | Every dataset with its kind, licence, source, row count and date range; what is withheld and why | |

**Source search is not generative AI.** It ranks and quotes passages; no text is written by a model.
See [docs/AI_INTEGRATION.md](docs/AI_INTEGRATION.md) for the free, private options that were investigated.

## What is not in the public build, and why

The underlying research code (an event study of how 49 US industry portfolios reacted to each announcement) is
included, but some of its inputs may not be republished:

| Left out | Why | What replaced it |
|---|---|---|
| Daily industry stock returns and every estimate computed from them (stock-return event study, exposure spread, placebo) | The Kenneth R. French Data Library states that it does not allow redistribution of its data in any form | the industry, company and what-if pages use monthly BLS price indexes (public domain) and a separate calculation instead. They answer a different question (prices, not stock returns), and the pages say so |
| Dollar index as downloaded from FRED | FRED's terms bar storing its content in a database provided to others | the same H.10 series downloaded directly from the Federal Reserve Board (public domain); identical values |
| US tariff rates by HS chapter (WITS/TRAINS) | no confirmed redistribution permission could be found | World Bank WDI applied tariff rates (CC BY 4.0), country level |
| Partner shares of US imports (UN Comtrade) | the UN Comtrade licence forbids redistribution | BLS import price indexes by origin (China, Canada, Mexico, Japan, EU) show price effects by partner; trade shares are not replaced (the US Census trade API needs a registered key and no reuse statement was found) |

You can run the full study on your own computer: download the restricted data yourself under each provider's terms,
then run `python scripts/export_web.py --profile full`. Details: [docs/LICENSING.md](docs/LICENSING.md) and
[docs/SECURITY_AND_LICENCE_AUDIT.md](docs/SECURITY_AND_LICENCE_AUDIT.md).

## Run it locally

```bash
python -m http.server 8000 -d web          # the committed public build; open http://127.0.0.1:8000/
```

The committed `web/data/` is the output of `scripts/export_web.py --profile public`, run in the development
environment. The exporter runs the whole study pipeline, so regenerating it needs the study's inputs, some of which
may not be republished and are therefore not in this repository. Download them yourself under each provider's terms;
the public profile still writes only the licence-confirmed datasets. (This full rebuild from a fresh clone has not
yet been tested end to end; the development environment, where it runs, already holds the downloads.)

```bash
python -m venv .venv && .venv/bin/pip install -e . pytest truststore
.venv/bin/python scripts/fetch_open_data.py          # Federal Reserve Board, World Bank (refuses if a licence changed), BLS
.venv/bin/python -m tariffstudy fetch --extract --comtrade --wits --fred   # Ken French, UN Comtrade, WITS, FRED: under their own terms
.venv/bin/python scripts/export_web.py --profile public
```

## Tests

```bash
.venv/bin/python -m pytest -q -rs           # tests that need restricted data are SKIPPED with the reason, never passed
node --test web/tests/*.test.mjs            # JavaScript logic: search, filters, CSV, what-if maths
npm i --no-save playwright@1 && npx playwright install chromium
python -m http.server 8765 -d web & node web/e2e/smoke.mjs http://127.0.0.1:8765/ --public   # every page, desktop + mobile
```

CI runs the licence register check, the secret and personal-data scan, the Python tests, the JavaScript tests and
the browser tests on every push. GitHub Pages deploys `web/` only when `web/data/manifest.json` says `public`.

## How the price study works

For each BLS index and announcement: take the monthly log changes, use the 24 months before the announcement month as
the "normal" trend, and compare the actual change over the next 3 (or 6) months with 3 (or 6) times the normal monthly
change. The 95% interval uses the spread of those 24 monthly changes (se = sd·√(k + k²/24), t distribution). The
what-if divides each past China action's abnormal change by its added rate (25, 25, 10, 10, 15 and 10 points), takes
the mean and a prediction interval over those six, and multiplies by the rate you enter. It describes the past, is
not a forecast, and says so when the rate lies outside 10 to 25 points. Monthly data mix the tariff with everything
else that happened in the same months; most intervals include zero. BLS.gov cannot vouch for the data or analyses
derived from these data.

## Architecture

Python (pandas, statsmodels, DuckDB) computes and exports one JSON file per dataset, each tagged with its kind,
licence and source; a licence profile decides what may be written. The site is plain HTML, CSS and JavaScript
modules with a vendored copy of D3, no build step, no server, no cookies and no third-party requests, under a
strict Content Security Policy. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Who built this

Directed by Arian Vatanparast. The code and documents were written with AI assistance (Claude Code): the analysis
core comes from an earlier private study developed the same way, and the web export, dashboard, tests and these
documents were written by Claude Code in December 2026 at his direction and checked with the automated tests above.

## Licence

Code: MIT ([LICENSE](LICENSE)). Data keep their own terms: World Bank WDI data are CC BY 4.0 (attribution: "The World
Bank: World Development Indicators"); Federal Reserve Board, Federal Register and SEC material is public; Natural
Earth is public domain; D3 is ISC ([web/vendor/d3.LICENSE](web/vendor/d3.LICENSE)).
