"""Command line: `tariffstudy fetch`, `tariffstudy build`, `tariffstudy results`, `tariffstudy site`, `tariffstudy preview`,
`tariffstudy ask`, `tariffstudy web`, `tariffstudy scenario`, `tariffstudy demo`, `tariffstudy check-data`, `tariffstudy sql`."""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
import threading
from pathlib import Path

import duckdb
import pandas as pd

from . import __version__
from . import (assistant, comtrade, companies, demo, edgar, events, exposure, extract, federal_register, fetch, fred, fsn, naturalearth,
               outofsample, partner_page, partners, paths, pipeline, placebo, pooled, preview, quality, quarto_site, regression,
               results, robustness, scenario, spread, stocks, stockstudy, warehouse, webapp, wits)


def cmd_fetch(args: argparse.Namespace) -> int:
    agent = edgar.user_agent() if args.edgar and args.force else None  # refuse before downloading anything
    for source in ([] if args.no_french else fetch.SOURCES.values()):
        path = fetch.fetch(source, force=args.force)
        print(f"fetched {source.key}: {path.relative_to(paths.ROOT)}")
    if args.extract:
        for p in extract.build():
            print(f"wrote extract {p.relative_to(paths.ROOT)}")
        numbers = [d for e in events.load() for d in e.fr_documents]
        docs = federal_register.fetch_documents(numbers)
        federal_register.save(docs)
        entries = fetch.load_manifest()
        fetch.record(entries, "federal_register_documents", federal_register.API.format(number="{number}"),
                     federal_register.CACHE, federal_register.LICENCE)
        fetch.save_manifest(entries)
        print(f"wrote {len(docs)} Federal Register documents to {federal_register.CACHE.relative_to(paths.ROOT)}")
    if args.comtrade:
        hs2, totals, _ = comtrade.load_or_fetch(force=args.force)
        print(f"UN Comtrade: {len(hs2)} partner-chapter rows, {len(totals)} partner totals "
              f"in {comtrade.DIR.relative_to(paths.ROOT)} (not committed)")
    if args.wits:
        t = wits.load_or_fetch(force=args.force)
        print(f"WITS/TRAINS extract: {len(t)} year-partner-chapter rows, MFN {t.year.min()}-{t.year.max()}, "
              f"preferences to {t[t.partner_code != 0].year.max()}")
    if args.fred:
        d = fred.load_or_fetch(force=args.force)
        print(f"FRED {fred.SERIES}: {len(d)} daily values, {d.date.iloc[0].date()} to {d.date.iloc[-1].date()}")
    if args.naturalearth:
        c = naturalearth.load_or_fetch(force=args.force)
        print(f"Natural Earth 1:110m: {len(c)} country polygons in {paths.EXTRACT.relative_to(paths.ROOT)}")
    if args.stocks:
        f = stocks.load_or_fetch(force=args.force)
        print(f"Company stock returns (Yahoo Finance chart endpoint): {f.shape[1]} companies, {len(f)} trading days, "
              f"{f.index.min().date()} to {f.index.max().date()} in {stocks.RAW_DIR.relative_to(paths.ROOT)} (not committed)")
    if args.federal_register_text:
        docs = federal_register.load()
        texts = federal_register.fetch_texts(docs, force=args.force)
        words = sum(len(federal_register.load_text(n).split()) for n in texts)
        print(f"Federal Register full text: {len(texts)} documents, {words:,} words in "
              f"{federal_register.TEXT_DIR.relative_to(paths.ROOT)}")
    if args.edgar:
        if args.force:
            client = edgar.SecClient(agent)
            filings = edgar.fetch_filings(client)
            geo = fsn.build(filings, getter=client.get)
        else:
            filings, geo = edgar.load_filings(), fsn.load()
        print(f"SEC EDGAR: {len(filings)} companies, 10-Ks filed {filings.filing_date.min()} to "
              f"{filings.filing_date.max()}; geographic revenue rows for {geo.ticker.nunique()} of them")
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    written = pipeline.build(out=args.out, prefer_full=not args.extract_only, lead=args.lead,
                             measure=args.exposure)
    for p in written:
        print(f"wrote {p}")
    sp = pd.read_csv(args.out / "spread_results.csv")
    window = pd.read_csv(args.out / "car_results.csv", nrows=1)["window"].iloc[0]
    print(f"High-minus-low exposure spread (exposure: {args.exposure}, top vs bottom third):")
    for _, row in sp.iterrows():
        print("  " + spread.summary_line(row, window))
    sl = pd.read_csv(args.out / "slope_results.csv")
    print(f"Slope of CAR on exposure (exposure: {args.exposure}, all industries with trade):")
    for _, row in sl.iterrows():
        print("  " + regression.summary_line(row, window))
    pc = pd.read_csv(args.out / "placebo_results.csv")
    print(f"Placebo dates (random non-event days, {placebo.EXCLUDE} trading days clear of every event):")
    for _, row in pc.iterrows():
        print("  " + placebo.summary_line(row, window))
    pt = pd.read_csv(args.out / "pooled_test_results.csv")
    print("Pooled test (BMP standardized CARs, Kolari-Pynnonen adjustment for correlated industries):")
    for _, row in pt[pt.event_id == "pooled"].iterrows():
        print("  " + pooled.summary_line(row, window))
    rob = pd.read_csv(args.out / "robustness_results.csv")
    print("Robustness (4 windows, flagged events dropped, each event left out in turn):")
    for line in robustness.summary_lines(rob):
        print("  " + line)
    oos = pd.read_csv(args.out / "outofsample_results.csv")
    print("Out-of-sample: do 2018-2019 industry CARs rank the 2025 CARs? (de-escalations sign-flipped)")
    for _, row in oos.iterrows():
        print("  " + outofsample.summary_line(row))
    db = next(p for p in written if p.suffix == ".duckdb")
    n = warehouse.query("SELECT (SELECT count(*) FROM cars) AS c, (SELECT count(*) FROM car_windows) AS w", db).iloc[0]
    print(f"DuckDB warehouse {db}: {n.c} SQL CARs over {n.w} windows; alpha, beta, CAR and its interval match the "
          f"Python event study to {warehouse.TOLERANCE:g}; query it with python -m tariffstudy sql \"SELECT ...\"")
    dq = pd.read_csv(args.out / quality.CSV)
    ran = dq[dq.status != "skipped"]
    print(f"Data quality ({len(ran)} SQL checks on the committed extract and the Comtrade download): "
          f"{int((ran.failures > 0).sum())} failed; details: python -m tariffstudy check-data")
    print("HS-to-industry crosswalk coverage (UN Comtrade, US trade with the World):")
    for c in pipeline.trade_coverage():
        print("  " + c.line())
    path, scores = pipeline.write_exposure(args.out)
    print(f"wrote {path}")
    print("Industry trade exposure (UN Comtrade, last full year before each event):")
    for line in exposure.summary_lines(scores):
        print("  " + line)
    tr = pd.read_csv(args.out / "tariff_trend.csv", index_col="year")
    print("US simple average tariff, all goods (WITS/TRAINS; Section 232/301 and IEEPA duties not included):")
    for yr in (tr.index.min(), 2017, tr.index.max()):
        print(f"  {yr}: " + ", ".join(f"{c} {v:.2f}%" for c, v in tr.loc[yr].dropna().items()))
    mv = pd.read_csv(args.out / "dollar_event_moves.csv")
    print("Dollar index (FRED DTWEXBGS) from day -1 to day +1:")
    print("  " + ", ".join(f"{r.event_id} {r.change * 100:+.2f}%" for r in mv.itertuples()))
    view = partner_page.build()
    st = view.join.status.value_counts()
    print(f"Partner map join (UN Comtrade partners to Natural Earth polygons): {st.get('matched', 0)} matched, "
          f"{st.get('matched via alias', 0)} via alias, {st.get('no polygon at 1:110m', 0)} without a polygon, "
          f"{st.get('aggregate', 0)} aggregate; {len(view.spare)} polygons without a partner")
    y0, y1 = partners.YEARS
    print(f"  partners on the map: {partner_page.matched_share(view.table, y0) * 100:.1f}% of US trade in {y0}, "
          f"{partner_page.matched_share(view.table, y1) * 100:.1f}% in {y1}")
    prof = pd.read_csv(args.out / "company_profiles.csv")
    ev = companies.REACTION_EVENT
    print(f"Company profiles (SEC EDGAR 10-Ks; industry CAR = industry portfolio, own CAR = the company's stock):")
    for r in prof.itertuples():
        car = getattr(r, f"industry_car_{ev}")
        own = getattr(r, f"own_car_{ev}")
        us = r.us_revenue_share if r.us_revenue_share == companies.NOT_DISCLOSED else f"{float(r.us_revenue_share) * 100:.1f}%"
        print(f"  {r.ticker:<5} SIC {r.sic} -> {r.industry:<6} US revenue {us:<14} tariff sentences {r.tariff_sentences:>3}, "
              f"quantified quotes {r.quantified_tariff_quotes}; {ev} industry CAR {car * 100:+.2f}%, own CAR "
              f"{'not run' if pd.isna(own) else f'{own * 100:+.2f}%'}")
    if (args.out / "company_cars.csv").exists():
        sm = stockstudy.summary(pd.read_csv(args.out / "company_cars.csv"))
        print(f"Own stock vs industry portfolio, {sm['n']} company-events: {sm['own_sig']} own CARs significant at 5% "
              f"(about {sm['chance']:.0f} by chance), {sm['industry_events_sig']} of {sm['industry_events']} "
              f"industry-events, {sm['diff_sig']} company-minus-industry; own and industry CARs correlate "
              f"{sm['corr_cars']:.2f}")
    else:
        print(f"Own stock vs industry portfolio: not run, {stocks.MISSING}")
    sc = pd.read_csv(args.out / "scenario_results.csv")
    print("What-if scenarios (hypothetical, not estimates or forecasts; see scenario.html):")
    for sid, g in sc.groupby("scenario_id", sort=True):
        top = g.iloc[0]
        print(f"  [hypothetical scenario] {sid} {top.label}: most exposed {top.industry} ({top.exposure * 100:.1f}% of its "
              f"imports covered), projected CAR {top.central * 100:+.2f}%, range {top.low * 100:+.2f}% to "
              f"{top.high * 100:+.2f}% from {top.n_events} past actions")
    return 0


def cmd_results(args: argparse.Namespace) -> int:
    try:
        path = results.write(out=args.out, static=args.static, extract_only=args.extract_only)
    except results.MissingFullData as exc:
        print(f"tariffstudy results: {exc}", file=sys.stderr)
        return 2
    text = path.read_text()
    print(f"wrote {path} ({text.count(chr(10))} lines, {text.count(chr(10) + '## ')} sections) and the report in "
          f"{args.static}")
    return 0


def cmd_site(args: argparse.Namespace) -> int:
    written = quarto_site.write_project(static=args.static, project=args.project)
    pages = [p for p in written if p.suffix == ".qmd"]
    print(f"wrote the Quarto project in {args.project}: {len(pages)} pages, Plotly charts in place of the SVGs")
    if args.no_render:
        return 0
    out = quarto_site.render(args.project)
    print(f"rendered {len(list(out.glob('*.html')))} HTML pages to {out}")
    return 0


def cmd_preview(args: argparse.Namespace) -> int:
    if not args.no_build:
        for step in (["build", "--extract-only"], ["site"]):
            print(f"$ python -m tariffstudy {' '.join(step)}", flush=True)
            if main(step) != 0:
                return 1
    try:
        server = preview.serve(args.dir, port=0 if args.check else args.port, quiet=args.check)
    except FileNotFoundError as exc:
        print(f"tariffstudy preview: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:  # port in use
        print(f"tariffstudy preview: cannot listen on {preview.HOST}:{args.port} ({exc}); try --port", file=sys.stderr)
        return 2
    url = preview.base_url(server)
    if args.check:
        with server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            pages, linked = preview.check(url, args.dir)
            server.shutdown()
        lines, ok = preview.check_lines(pages, linked, url)
        print(f"checked {url} serving {args.dir}")
        for line in lines:
            print("  " + line)
        return 0 if ok else 1
    print(f"serving {args.dir} at {url} (this machine only; Ctrl-C stops it)", flush=True)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("stopped")
    return 0


def cmd_scenario(args: argparse.Namespace) -> int:
    _, _, chapters = comtrade.load()
    try:
        prop = scenario.Proposal(scenario.resolve_partner(args.partner),
                                 scenario.parse_chapters(args.chapters, list(chapters["hs_chapter"])),
                                 args.rate, label="command line")
        ids = [e.strip() for e in args.events.split(",") if e.strip()] if args.events else None
        p = scenario.run(prop, pipeline.event_cars(prefer_full=not args.extract_only),
                         pipeline.exposure_scores(), event_ids=ids)
    except scenario.ScenarioError as exc:
        print(f"tariffstudy scenario: {exc}", file=sys.stderr)
        return 2
    if args.csv:
        scenario.frame(p).to_csv(args.csv, index=False, float_format="%.6f")
    for line in scenario.summary_lines(p, n=args.top):
        print(line)
    if args.csv:
        print(f"[hypothetical scenario] wrote {args.csv} (every row tagged scenario)")
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    question = " ".join(args.question).strip()
    index = assistant.Index()
    answer = index.ask(question, k=args.k)
    if args.json:
        print(json.dumps(assistant.as_dict(answer), indent=2))
    else:
        print(assistant.render(answer))
    if args.summary and not answer.refused:
        print()
        try:
            text = assistant.summarize(answer, model=args.ollama_model, url=args.ollama_url)
        except Exception as exc:  # Ollama not installed, not running or model not pulled
            hint = (f"; is the model pulled? (ollama pull {args.ollama_model})"
                    if getattr(exc, "code", None) == 404 else "")
            print(f"No summary from Ollama at {args.ollama_url}: {exc}{hint}. The passages above are the answer.")
        else:
            print(f"Summary by the local model {args.ollama_model} (model text, not a quote; check it against "
                  "the numbered passages):")
            print(textwrap.fill(text, 100, initial_indent="  ", subsequent_indent="  "))
    return 0


def cmd_web(args: argparse.Namespace) -> int:
    index = assistant.Index()
    try:
        server = webapp.AssistantServer(index, port=0 if args.check else args.port, quiet=args.check)
    except OSError as exc:  # port in use
        print(f"tariffstudy web: cannot listen on {webapp.HOST}:{args.port} ({exc}); try --port", file=sys.stderr)
        return 2
    if args.check:
        questions = (list(assistant.load_questions().question) + list(assistant.load_questions(assistant.HOLDOUT).question)
                     + webapp.EXAMPLES)
        with server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            checked = webapp.check(server.url, questions)
            server.shutdown()
        lines, ok = webapp.check_lines(checked)
        print(f"checked {server.url}: the tuning and hold-out questions and the page's example questions")
        for line in lines:
            print("  " + line)
        return 0 if ok else 1
    print(f"research assistant at {server.url} ({len(index):,} passages; this machine only; Ctrl-C stops it)",
          flush=True)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("stopped")
    return 0


def cmd_check_data(args: argparse.Namespace) -> int:
    checks = quality.run(quality.load_inputs())
    for line in quality.report_lines(checks):
        print(line)
    return 1 if quality.failed(checks) else 0


def cmd_sql(args: argparse.Namespace) -> int:
    try:
        frame = warehouse.query(args.query, args.db)
    except FileNotFoundError as exc:
        print(f"tariffstudy sql: {exc}", file=sys.stderr)
        return 2
    except duckdb.Error as exc:
        # Writes land here too: the file is opened read-only, without access to any other file.
        print(f"tariffstudy sql: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.csv, index=False)
        print(f"wrote {len(frame)} rows to {args.csv}")
        return 0
    with pd.option_context("display.max_rows", args.max_rows, "display.max_columns", None, "display.width", 200):
        print(frame.to_string(index=False, max_rows=args.max_rows) if len(frame) else "(no rows)")
    print(f"({len(frame)} rows)")
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    for line in demo.lines():
        print(line)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tariffstudy")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fetch", help="download the public sources into data/raw")
    p.add_argument("--force", action="store_true", help="download again even if cached")
    p.add_argument("--extract", action="store_true",
                   help="also rebuild the committed extract and Federal Register metadata")
    p.add_argument("--no-french", action="store_true",
                   help="skip the full French Data Library files (CI uses this to get only the UN Comtrade data)")
    p.add_argument("--comtrade", action="store_true",
                   help="UN Comtrade US trade by partner and HS chapter into data/raw/comtrade, not committed "
                        "(licence); cached unless --force; a fresh pull takes about 5 minutes")
    p.add_argument("--wits", action="store_true",
                   help="US MFN and FTA-partner tariff rates by HS chapter from WITS/TRAINS (cached extract "
                        "unless --force; a fresh pull is about 50 calls)")
    p.add_argument("--fred", action="store_true",
                   help="the DTWEXBGS trade-weighted dollar index from FRED (cached extract unless --force)")
    p.add_argument("--naturalearth", action="store_true",
                   help="Natural Earth 1:110m country boundaries for the partner map (cached extract unless --force)")
    p.add_argument("--stocks", action="store_true",
                   help="daily total returns of the 15 profiled companies from Yahoo Finance's public chart endpoint "
                        "into data/raw/stocks, not committed (licence); cached unless --force; 15 small downloads, no key")
    p.add_argument("--federal-register-text", action="store_true",
                   help="full text of every Federal Register document in the event table, for the research "
                        "assistant (cached extract unless --force; 16 small downloads)")
    p.add_argument("--edgar", action="store_true",
                   help="SEC EDGAR SIC codes, latest 10-K text and geographic revenue for the fixed company list "
                        "(cached extract unless --force; a fresh pull needs SEC_USER_AGENT='Name email' and "
                        "downloads about 1.2 GB of Financial Statement and Notes data sets)")
    p.set_defaults(func=cmd_fetch)
    b = sub.add_parser("build", help="run the event study and write the static site")
    b.add_argument("--out", type=Path, default=paths.SITE)
    b.add_argument("--lead", default=pipeline.LEAD_EVENT, help="event shown on the first screen")
    b.add_argument("--exposure", default=spread.DEFAULT_MEASURE,
                   choices=[c for c in exposure.SCORE_COLUMNS if c.endswith("share")],
                   help="exposure score used to split industries into thirds")
    b.add_argument("--extract-only", action="store_true",
                   help="use the committed extract even if full files are in data/raw (US trade still comes from "
                        "the UN Comtrade download in data/raw/comtrade, which is never committed)")
    b.set_defaults(func=cmd_build)
    r = sub.add_parser("results", help="run the whole pipeline on the full data and write results.md")
    r.add_argument("--out", type=Path, default=results.OUT, help="where to write the Markdown file")
    r.add_argument("--static", type=Path, default=paths.SITE, help="where the report and its CSV files go")
    r.add_argument("--extract-only", action="store_true",
                   help="measure on the committed extract instead of the full French files (the file says so)")
    r.set_defaults(func=cmd_results)
    q = sub.add_parser("site", help="the Quarto website with Plotly charts, from the output of build")
    q.add_argument("--static", type=Path, default=paths.SITE, help="the directory `tariffstudy build` wrote")
    q.add_argument("--project", type=Path, default=quarto_site.PROJECT,
                   help="Quarto project to write; the website goes to its _site folder")
    q.add_argument("--no-render", action="store_true", help="write the project but do not run quarto render")
    q.set_defaults(func=cmd_site)
    v = sub.add_parser("preview", help="build the report and Quarto site, then serve it on 127.0.0.1 to read locally")
    v.add_argument("--port", type=int, default=preview.PORT, help="port on 127.0.0.1 (default 8000)")
    v.add_argument("--dir", type=Path, default=preview.SITE, help="the rendered website to serve")
    v.add_argument("--no-build", action="store_true", help="serve what is already rendered, without rebuilding")
    v.add_argument("--check", action="store_true",
                   help="request every page and every local file it links to, print the result and exit "
                        "(1 if any did not answer 200)")
    v.set_defaults(func=cmd_preview)
    a = sub.add_parser("ask", help="cited passages from the Federal Register notices and 10-K filings, or a refusal")
    a.add_argument("question", nargs="+", help="the question, in plain words")
    a.add_argument("-k", type=int, default=assistant.TOP_K, help="passages to return")
    a.add_argument("--json", action="store_true", help="print the answer as JSON")
    a.add_argument("--summary", action="store_true",
                   help="also ask a local Ollama model for a short cited summary (off by default)")
    a.add_argument("--ollama-model", default=assistant.OLLAMA_MODEL)
    a.add_argument("--ollama-url", default=assistant.OLLAMA_URL)
    a.set_defaults(func=cmd_ask)
    w = sub.add_parser("web", help="the research assistant as a web page on 127.0.0.1, every passage cited with links")
    w.add_argument("--port", type=int, default=webapp.PORT, help=f"port on 127.0.0.1 (default {webapp.PORT})")
    w.add_argument("--check", action="store_true",
                   help="ask the 48 hand-written and the example questions over HTTP, check every citation link "
                        "on the answer pages, print the result and exit (1 on any problem)")
    w.set_defaults(func=cmd_web)
    s = sub.add_parser("scenario", help="what-if CAR range per industry for a proposed tariff (hypothetical scenario, not a forecast)")
    s.add_argument("--partner", required=True,
                   help="partner with chapter data: China, Canada, Mexico, Germany, Japan, Rep. of Korea, India, "
                        "Viet Nam, United Kingdom (name, ISO3 or Comtrade code)")
    s.add_argument("--chapters", default="all", help="HS 2-digit chapters, comma-separated, or all")
    s.add_argument("--rate", type=float, required=True, help="added tariff in percentage points, e.g. 25")
    s.add_argument("--events", default="",
                   help="past events to learn from, comma-separated (default: all in data/scenario_event_rates.csv)")
    s.add_argument("--top", type=int, default=10, help="industries to print")
    s.add_argument("--csv", type=Path, help="also write the full table here")
    s.add_argument("--extract-only", action="store_true",
                   help="use the committed extract even if full files are in data/raw")
    s.set_defaults(func=cmd_scenario)
    d = sub.add_parser("demo", help="five-step walk through the study, the assistant and a what-if, from the committed extract and the "
                         "UN Comtrade download")
    d.set_defaults(func=cmd_demo)
    c = sub.add_parser("check-data", help="SQL data-quality checks on the committed extract, the event table, the manifest "
                         "and the UN Comtrade download; one line per check, exit 1 on any failure")
    c.set_defaults(func=cmd_check_data)
    x = sub.add_parser("sql", help="run one SQL query on the DuckDB warehouse that build writes (read-only); "
                         "tables, models and example queries in docs/SQL.md")
    x.add_argument("query", help='the SQL, in quotes, e.g. "SELECT * FROM exposure_spread_pooled"')
    x.add_argument("--csv", type=Path, help="write the result to this CSV file instead of printing it")
    x.add_argument("--db", type=Path, default=warehouse.PATH, help="warehouse file (default data/warehouse.duckdb)")
    x.add_argument("--max-rows", type=int, default=60, help="rows to print before eliding the middle")
    x.set_defaults(func=cmd_sql)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except comtrade.ComtradeError as exc:
        # The trade data are a local download, never committed; say how to get them instead of a traceback.
        print(f"tariffstudy {args.command}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
