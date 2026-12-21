# Security and data-licence audit for the public release (2026-12-21)

Scope: the public repository `global-tariff-analyzer-public` and its website, built from the private development
repository `global-tariff-analyzer` by `scripts/make_public_export.py`. The original `tariff-event-study`
repository was not changed and stays private.

## 1. Git history

| Repository | History | Finding | Action |
|---|---|---|---|
| `global-tariff-analyzer` (private, 2 commits) | contains `data/extract/ff49_*.csv`, `ff_factors_daily_extract.csv`, `fred_dtwexbgs.csv`, `wits_us_tariff_by_chapter.csv` and WITS/FRED test fixtures | restricted data is in its history | **never made public**; marked by a `PRIVATE_REPOSITORY` file |
| `tariff-event-study` (private, original) | many commits | same restricted extracts; an earlier audit also found a personal e-mail address in commit metadata | untouched, stays private |
| `global-tariff-analyzer-public` (public) | fresh `git init`, one commit, author is the GitHub no-reply address | no restricted file, no history from either private repository | published |

The export refuses to run unless `web/data` is a public-profile build with no restricted dataset, and it checks
that no restricted file name ends up in the export.

## 2. Secrets and personal data

`scripts/security_scan.py`, which scans files and every blob in history, ran on the export. Findings:
- **Credentials:** none.
- **E-mail addresses:** the GitHub no-reply commit address, and one investor-relations address published inside a
  company's 10-K. Both are public by design.
- **Home-directory paths and image metadata:** none.

No college, financial-aid or personal records are in either repository.

## 3. Dependencies

- **Python:** `pip-audit` on the development environment reports no known vulnerabilities, after upgrading the local
  `pip` installer, which had advisories. The website runs no Python.
- **Browser:** the only third-party code is D3 v7.9.0, vendored with its ISC licence. The page loads nothing from other
  origins.

## 4. Web application

- **Content Security Policy:** `default-src 'self'; script-src 'self'; connect-src 'self'; base-uri 'none'`. Scripts
  load only from the site itself.
- **Output safety:** every value is escaped before insertion into the page. Only `https:` links are rendered, and they
  open with `rel="noopener noreferrer"`.
- **No tracking or accounts:** no cookies, no analytics, no forms that send data anywhere, no API keys.
- **Hosting:** GitHub Pages serves static files only. `pages.yml` refuses to deploy a build whose manifest is not
  `public`. CI runs with a read-only token.

## 5. Data licences: resolution of the three unresolved sources

Terms were re-read on 2026-12-21 from the providers' own pages:

| Source | What the terms say | Verdict | Public build |
|---|---|---|---|
| Kenneth R. French Data Library | the library page: "We do not allow redistribution of the data in any form", including in distributed software | **no** | excluded, with everything computed from it: industry CARs, spread, placebo, slopes, group paths, what-if sensitivities |
| FRED copy of DTWEXBGS | FRED's legal terms bar storing FRED content in any database or compilation provided to others | **no** (FRED copy) | replaced by the same H.10 series from the **Federal Reserve Board**, whose disclaimer says its site information is in the public domain and may be copied and distributed; values identical on all 2,471 overlapping days |
| World Bank WITS / UNCTAD TRAINS | WITS pages say only that access is free of charge; the UNCTAD terms PDF was unreadable and the WITS legal notice returned HTTP 403 | **unclear**, so treated as not permitted | excluded; replaced by **World Bank WDI** applied tariff rates, whose indicator metadata gives `License_Type: CC BY-4.0` |
| UN Comtrade | licence agreement forbids redistribution | **no** | excluded (partner import shares, what-if exposure) |

Sources used in the public build:

| Source | Licence |
|---|---|
| Federal Register / GPO, USTR | US government works |
| SEC EDGAR | public information |
| Natural Earth | public domain |
| Federal Reserve Board H.10 | public domain (cite the Board) |
| World Bank WDI | CC BY 4.0 (cited on every panel) |
| U.S. Bureau of Labor Statistics (PPI, import price indexes) | public domain: "You are free to use our public domain material without specific permission" (bls.gov/opub/copyright-information.htm, read 2026-12-21); cite BLS. The API terms ask for the access date and the statement "BLS.gov cannot vouch for the data or analyses derived from these data", both in the extract header and on the pages; values are not modified |

**Restored with public data (2026-12-21).** The industry impact page, the company price panel and the what-if
simulator now run on the BLS indexes with an independent calculation (`src/tariffstudy/pricestudy.py`). No Ken
French, FRED, WITS or Comtrade value or estimate is in the public build; `scripts/make_public_export.py` refuses to
run otherwise, and `scripts/licence_check.py` passes on the export (no file of a source marked no is tracked there). The US Census trade API was considered
for partner trade shares and not used: it now requires a registered key, and no explicit reuse statement was found.

Not used anywhere in the site: Yahoo Finance (its terms forbid redistribution).

**Judgment noted.** Company records still carry the name of the Fama-French industry group a company's SIC code
falls in (for example "Steel Works Etc"). This is a classification label, not return data. The SIC-range file
itself is excluded from the public repository.

## 6. Test results (2026-12-21)

| Suite | Private development repository | Public export |
|---|---|---|
| Python | 635 passed, 20 skipped, 0 failed | see the public repository's GitHub Actions run (tests that need restricted data or a private-study document are skipped with the reason) |
| JavaScript unit | 11/11 (full build); 10 passed, 1 skipped (public build: the stock-model golden test needs the full build) | 10 passed, 1 skipped |
| Browser (Playwright) | full build 30/30, public build 34/34 (desktop and mobile, including a no-horizontal-scroll check on every page), both also with every data file delayed (`--slow`) | public build 34/34 normal and slow, plus the anonymous check of the live site |
| Search quality (`web/tests/eval_search.mjs`) | 53/59 answerable answered, 36/50 unanswerable declined | same |
| Licence register check | passes (restricted files allowed only because of the private marker) | passes strictly |

## 7. Remaining limitations

- The public industry, company and what-if pages measure **prices** (monthly BLS indexes), not stock returns. Monthly
  changes mix the tariff with everything else in the same months; most 95% intervals include zero, and the what-if
  rests on six past China actions, so its prediction ranges are wide. No daily industry return series with confirmed
  redistribution permission was found.
- Company-to-industry links are a manual SIC-based choice per company (Best Buy is a retailer linked to the
  manufacturing index of what it sells, noted on the page).
- Rebuilding `web/data` from a fresh public clone needs the restricted downloads. That full path has not been tested
  end to end.
- WDI tariff data end in 2022 for most economies, and they do not include Section 232/301 or IEEPA duties.
- Not legal advice: verdicts are read from each provider's published terms on the date above.
