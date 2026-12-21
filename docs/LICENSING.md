# Data licences and redistribution

For every data source: its licence or terms, where they were read, and
whether the copies committed to this repository may be redistributed. The
machine-readable version is [`data/licences.csv`](../data/licences.csv);
`python scripts/licence_check.py` checks it against the files git tracks and
the download manifest, and CI runs it on every push and pull request.

This is a reading of the published terms, not legal advice. The terms pages
were fetched on 2026-12-05 (issue #50), and the quotes below are from those
copies. The repository is private, and nothing here has been published.

## Summary

**Re-checked 2026-12-21 for the public release.** The Ken French library page now reads "We do not allow
redistribution of the data in any form", so French is **no**. FRED's legal terms bar storing FRED content in a
database or compilation provided to others, so the FRED copy is **no**; the same H.10 series is taken directly from
the Federal Reserve Board, whose website disclaimer puts its information in the public domain. WITS/TRAINS remains
**unclear** (only "free of charge" access statements were readable), so it is replaced in the public build by the
World Bank WDI tariff indicators, whose metadata gives `License_Type: CC BY-4.0`. The files marked no or unclear stay
only in the private development repository; the public repository is a separate clean export without them.

| Source | Committed here | Redistribute? | Terms read |
|---|---|---|---|
| Kenneth R. French Data Library | date-restricted extracts of the 49-industry and factor files, SIC table (**private development repository only**; not in the public repository) | **no** | https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html |
| Federal Register / GPO | document metadata, full text of 16 documents, two HTML excerpts in `tests/fixtures` | yes | https://www.govinfo.gov/about/policies |
| USTR press releases | dates and links only, typed into `data/events.csv` | yes | https://ustr.gov/ |
| UN Comtrade | **nothing (removed)** | **no** | https://comtrade.un.org/en/license-agreement |
| World Bank WITS / UNCTAD TRAINS | tariff rates averaged by HS chapter, two XML excerpts in `tests/fixtures` (**private development repository only**) | **unclear** | https://www.worldbank.org/ext/en/legal/terms-conditions/datasets |
| FRED, DTWEXBGS | the daily series, an excerpt in `tests/fixtures` (**private development repository only**) | **no** | https://fred.stlouisfed.org/legal/ and https://fred.stlouisfed.org/series/DTWEXBGS |
| Natural Earth | 1:110m country polygons, rounded | yes | https://www.naturalearthdata.com/about/terms-of-use/ |
| SEC EDGAR | company list with SIC codes, text of 15 10-Ks | yes | https://www.sec.gov/privacy |
| SEC Financial Statement and Notes data sets | 57 revenue-by-geography rows | yes | https://www.sec.gov/data-research/sec-markets-data/financial-statement-notes-data-sets |
| Yahoo Finance chart endpoint | **nothing (removed)** | **no** | https://legal.yahoo.com/us/en/yahoo/terms/otos/index.html |
| Written in this project | crosswalk, scenario rates, question sets, manifest, register, synthetic fixture | yes (MIT) | [LICENSE](../LICENSE) |
| Federal Reserve Board, H.10 (direct, not FRED) | Nominal Broad Dollar Index, daily from 2017 (`data/extract/fed_h10_broad_dollar.csv`) | yes (public domain) | https://www.federalreserve.gov/disclaimer.htm |
| World Bank WDI tariff indicators | applied tariff rate, all products, simple and weighted mean, every economy, 2010 on (`data/extract/wdi_tariff_rates.csv`) | yes (CC BY 4.0) | https://datacatalog.worldbank.org/public-licenses#cc-by |
| U.S. Bureau of Labor Statistics | 32 industry producer price indexes, 1 commodity PPI and 6 import price indexes by origin, monthly 2016–2025 (`data/extract/bls_price_indexes.csv`, header carries the access date and the BLS disclaimer) | yes (public domain; cite BLS) | https://www.bls.gov/opub/copyright-information.htm |

## Removed from the working tree

**Yahoo Finance.** The Yahoo Terms of Service say: "Unless you have explicit
written permission, you must not reproduce, modify, rent, lease, sell,
trade, distribute ..." (section 2(h)). They also forbid using data from the
services "to create any database, archive" (2(d)(10)), collecting data
"using any automated means" without express prior permission (2(d)(4)(ix)),
and commercial use (2(d)(5)). The Yahoo Finance additional terms cover only
the community forums and grant no data licence. Before this issue,
`data/extract/company_daily_returns.csv` held daily returns with six
decimals. Prices can be rebuilt from those up to a constant, so the file was
the price data in another form. It is removed. `python -m tariffstudy fetch
--stocks` now builds it in `data/raw/stocks/`, which git ignores.

**UN Comtrade.** Section 5 of the licence agreement says the database
"contains copyrighted material and/or other proprietary information" and
that "any copying, automated browsing or downloading, redistribution,
publication, or commercial exploitation of any material" is "strictly
prohibited without the prior written permission of the United Nations".
The three `data/extract/comtrade_*.csv` files and the real API excerpt in
`tests/fixtures` are removed. `python -m tariffstudy fetch --no-french
--comtrade` downloads the data into `data/raw/comtrade/`, which git
ignores. CI runs the same command once, in a job before the tests, and keeps the files in
the repository's own Actions cache. The test fixture is now synthetic: the
API's layout with invented values. The old terms page
(uncomtrade.org/docs/terms-of-use) returns 404.

## Unclear: kept and flagged for the owner

**Kenneth R. French Data Library.** The library page states no licence and
says nothing about reuse. Its only line is "Copyright Eugene F. Fama and
Kenneth R. French". A copyright line with no licence means permission is
needed to redistribute, and the portfolios are built from CRSP, which is
licensed. The extracts stay because the tests, the report build and CI need
returns offline. They are date-restricted (1,128 trading days), and the
first line of each return file names the source and its copyright. Before the repository is made public, the
owner should ask the authors, or remove the extracts and have CI download
the full files.

**WITS / UNCTAD TRAINS.** The World Bank dataset terms make its datasets
CC BY 4.0, but they also say some third-party data "may not be
redistributed or reused without the consent of the original data
provider". TRAINS is UNCTAD's data. The WITS about page says only that
"Access to UNCTAD TRAINS is free and accessible for all users". The WITS
legal notice returned HTTP 403 and could not be read. The general World
Bank terms, amended 2025-07-25, allow only non-commercial use. This
repository is non-commercial. The chapter averages stay, with the
attribution.

**FRED, DTWEXBGS.** The series page tags it "Public Domain: Citation
Requested". The same page also says "Data in this graph are copyrighted.
Please review the copyright information in the series notes before
sharing", but the notes contain no copyright sentence. The source is the
Federal Reserve Board's H.10 release. Public-domain series "may be used
without permission", and FRED asks users to cite the source and FRED. The
series stays with that citation.

## Allowed

- **Federal Register and GPO**: works of the US government have no
  copyright protection (17 U.S.C. 105). GPO's policy page says "public
  documents can generally be reprinted without legal restriction". The
  federalregister.gov policy pages redirected to an access check and were
  not read.
- **Natural Earth**: "All versions of Natural Earth raster + vector map data
  found on this website are in the public domain."
- **SEC**: "Information presented on sec.gov is considered public
  information and may be copied or further distributed by users of the web
  site without the SEC's permission." The 10-K text is written by the
  companies. No separate licence from them was looked for. The Notes data
  sets page has an accuracy disclaimer and no licence.
- **USTR**: only dates and URLs are stored, nothing copied from the pages.

## What this does not settle

- **Git history.** The removed files are still in the commits made before
  this branch. A push sends them to GitHub with the rest of the history.
  Taking them out means rewriting history and force-pushing. That is the
  owner's decision, and it was not done here.
- **Numbers computed from removed data.** `results.md`, the README and the
  report contain statistics computed from the Yahoo returns (own-stock CARs)
  and from Comtrade (trade shares, exposure scores, the partner table), plus
  a few single values typed into tests and their comments. Neither set of
  terms says whether such derived figures may be published. They stay, and
  this is flagged.
- **The downloads themselves.** Yahoo's terms bar automated collection
  without permission. Comtrade's section 5 names "automated browsing or
  downloading", although Comtrade offers the preview API for exactly that.
  FRED's FAQ asks users not to scrape. This issue is about redistribution.
  Whether to keep these sources at all is left to the owner.
- **Screenshots and the built site.** `docs/images/` holds screenshots of
  the report. They show tables and charts computed from all the sources,
  including Yahoo and Comtrade. The built site (`site/`, `site_quarto/`) is
  not committed.
