#!/usr/bin/env python3
"""Export the reused tariff event study as licence-labelled JSON for the static web app (web/).

Every dataset carries:
  kind            observed | estimate | scenario-input   (what the numbers are)
  licence         public-domain | open | unclear | no-redistribution   (terms of the underlying source)
  derived         True when the values are statistics computed from the source, not the source's own values
  source, source_url, description

Profiles (docs/LICENSING.md):
  public                 only public-domain / open sources (Federal Register, SEC EDGAR, Natural Earth)
  public --allow-unclear adds Ken French, WITS/TRAINS and FRED values and statistics derived from them
  full                   adds statistics derived from UN Comtrade (shares, never USD values); local use only

UN Comtrade and Yahoo raw values are never written in any profile. Nothing here is a forecast.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from tariffstudy import (assistant, comtrade, companies, crosswalk, events, exposure, extract,  # noqa: E402
                         partners, paths, pipeline, results as results_mod, scenario)

OUT = ROOT / "web" / "data"
FRENCH = ("Kenneth R. French Data Library (49 industry portfolios, Fama-French factors)",
          "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html")
FR = ("Federal Register (GPO) and USTR press releases", "https://www.federalregister.gov/")
WITS = ("World Bank WITS / UNCTAD TRAINS", "https://wits.worldbank.org/")
FRED = ("FRED, series DTWEXBGS (Board of Governors)", "https://fred.stlouisfed.org/series/DTWEXBGS")
FED = ("Federal Reserve Board, H.10 release: Nominal Broad Dollar Index (JRXWTFB_N.B), federalreserve.gov",
       "https://www.federalreserve.gov/releases/h10/")
WDI = ("The World Bank: World Development Indicators, tariff rate, applied, all products (CC BY 4.0)",
       "https://data.worldbank.org/indicator/TM.TAX.MRCH.SM.AR.ZS")
COMTRADE = ("UN Comtrade (public preview API)", "https://comtradeplus.un.org/")
SEC = ("SEC EDGAR filings and XBRL frames", "https://www.sec.gov/edgar")
NE = ("Natural Earth 1:110m countries", "https://www.naturalearthdata.com/")
BLS = ("U.S. Bureau of Labor Statistics: Producer Price Indexes and Import Price Indexes (public domain)",
       "https://www.bls.gov/ppi/")
# Each company's closest BLS industry index, chosen by hand from its SIC code (sec_companies.csv). Best Buy is a
# retailer: linked to the index of the goods it mostly sells, and labelled so.
COMPANY_PRICE_SERIES = {
    "AAPL": ("PCU334111334111", "SIC 3571 electronic computers"),
    "BBY": ("PCU334---334---", "retailer (SIC 5731); index of the electronics it sells, not of its own prices"),
    "NKE": ("PCU316210316210", "SIC 3021 rubber and plastics footwear"),
    "HAS": ("PCU339---339---", "SIC 3944 games and toys (in NAICS 339)"),
    "MAT": ("PCU339---339---", "SIC 3942 dolls and stuffed toys (in NAICS 339)"),
    "WHR": ("PCU33522-33522-", "SIC 3630 household appliances"),
    "NUE": ("PCU331110331110", "SIC 3312 steel works"),
    "AA": ("PCU3313--3313--", "SIC 3334 primary aluminum"),
    "F": ("PCU336110336110", "SIC 3711 motor vehicles"),
    "GM": ("PCU336110336110", "SIC 3711 motor vehicles"),
    "HOG": ("PCU336991336991", "SIC 3751 motorcycles"),
    "CAT": ("PCU333120333120", "SIC 3531 construction machinery"),
    "DE": ("PCU333111333111", "SIC 3523 farm machinery"),
    "BA": ("PCU336411336411", "SIC 3721 aircraft"),
    "TSN": ("PCU311615311615", "SIC 2015 poultry processing"),
}
ALLOWED = {"public": {"public-domain", "open"}, "public+unclear": {"public-domain", "open", "unclear"},
           "full": {"public-domain", "open", "unclear", "no-redistribution"}}


def clean(v):
    """JSON-safe scalar: NaN/inf -> None, numpy -> python, dates -> ISO strings, floats rounded to 6 dp."""
    if v is None:
        return None
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        try:
            v = v.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(v, float):
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 6)
    if hasattr(v, "isoformat"):
        return v.isoformat()[:10]
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return v


def rows(df: pd.DataFrame) -> list[dict]:
    return [{k: clean(v) for k, v in r.items()} for r in df.to_dict("records")]


class Exporter:
    def __init__(self, profile: str):
        self.profile, self.allowed, self.meta, self.skipped = profile, ALLOWED[profile], {}, {}

    def put(self, name, data, *, kind, licence, source, derived=False, description="", date_keys=()):
        if licence not in self.allowed:
            why = ("its source does not permit redistribution" if licence == "no-redistribution"
                   else "redistribution permission is not confirmed")
            self.skipped[name] = f"From {source[0]}: {why}, so it is left out of the {self.profile} build."
            return False
        n = len(data) if isinstance(data, list) else len(data.get("rows", [])) if isinstance(data, dict) else 0
        dates = [str(r[k])[:10] for r in (data if isinstance(data, list) else data.get("rows", []))
                 if isinstance(r, dict) for k in date_keys if r.get(k)]
        meta = {"kind": kind, "licence": licence, "derived": derived, "source": source[0], "source_url": source[1],
                "description": description, "rows": n, "latest_date": max(dates) if dates else None}
        self.meta[name] = meta
        (OUT / f"{name}.json").write_text(json.dumps({"meta": meta, "data": data}, sort_keys=True,
                                                     ensure_ascii=False, separators=(",", ":")) + "\n")
        return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", choices=["public", "full"], default="public")
    ap.add_argument("--allow-unclear", action="store_true", help="public profile: include unclear-licence sources")
    a = ap.parse_args(argv)
    profile = "public+unclear" if a.profile == "public" and a.allow_unclear else a.profile
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    x = Exporter(profile)

    evs = events.load()
    r = pipeline.run()
    names = results_mod.industry_names()
    labels = {e.event_id: e.label for e in evs}
    fr_docs = json.loads((paths.EXTRACT / "federal_register_documents.json").read_text())

    # --- observed, public domain: the event table with official sources -------------------------
    ev_rows = []
    for e in evs:
        docs = [{"number": n, "title": fr_docs.get(n, {}).get("title"), "url": fr_docs.get(n, {}).get("html_url")
                 or f"https://www.federalregister.gov/d/{n}", "published": fr_docs.get(n, {}).get("publication_date")}
                for n in e.fr_documents]
        ev_rows.append({"event_id": e.event_id, "date": e.announce_date.isoformat(), "label": e.label,
                        "direction": e.direction, "scope": e.scope, "date_source": e.date_source,
                        "date_source_url": e.date_source_url, "anticipated": e.anticipated,
                        "confounded": e.confounded, "confounds": e.confounds or "", "documents": docs})
    x.put("events", ev_rows, kind="observed", licence="public-domain", source=FR, date_keys=("date",),
          description="Dated US tariff announcements with the official Federal Register / USTR source of each date.")
    rates = scenario.load_rates()
    x.put("announced_rates", rows(rates), kind="observed", licence="public-domain", source=FR,
          description="Added tariff rate (percentage points) quoted verbatim from the Federal Register document.")

    # --- public domain: cited passages for the retrieval assistant -------------------------------
    corpus = assistant.load_corpus()
    srcs, passages = [], []
    for src, text in corpus:
        srcs.append({"id": src.source_id, "kind": src.kind, "title": src.title, "citation": src.citation,
                     "date": src.date, "url": src.url, "header": src.header})
        for p in assistant.passages(src.source_id, text):
            passages.append({"s": src.source_id, "t": text[p.start:p.end]})
    lic = "public-domain"
    x.put("passages", {"sources": srcs, "rows": passages, "company_names": assistant.COMPANY_NAMES,
                       "rule": {"min_coverage": assistant.MIN_COVERAGE, "header_weight": assistant.HEADER_WEIGHT,
                                "min_terms": assistant.MIN_TERMS, "candidates": assistant.CANDIDATES, "top_k": assistant.TOP_K}}, kind="observed", licence=lic,
          source=("Federal Register full text and SEC 10-K filings", "https://www.federalregister.gov/"),
          description="Verbatim paragraphs (one passage per paragraph piece) used by the cited-passage search.")

    # --- public domain: map geometry + which partners were named in actions ----------------------
    ne = json.loads((paths.EXTRACT / "naturalearth_110m_countries.json").read_text())
    feats = [{"type": "Feature", "properties": {"iso3": c.get("ISO_A3_EH") or c.get("ISO_A3"), "iso_n3": c.get("ISO_N3"),
                                                "name": c.get("NAME"), "continent": c.get("CONTINENT")},
              "geometry": {"type": "MultiPolygon", "coordinates": [[ring] for ring in c["rings"]]}} for c in ne["countries"]]
    (OUT / "world.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats},
                                                  separators=(",", ":")) + "\n")
    x.meta["world.geojson"] = {"kind": "observed", "licence": "public-domain", "derived": False, "source": NE[0],
                               "source_url": NE[1], "description": "Country boundaries (rounded).", "rows": None,
                               "latest_date": None}
    hs2, totals, chapters = comtrade.load()
    codes = sorted(int(c) for c in hs2.partner_code.unique() if int(c) != exposure.WORLD)
    iso = dict(hs2.drop_duplicates("partner_code")[["partner_code", "partner_iso"]].values.tolist())
    act = partners.actions(evs, codes)
    act["iso3"] = act.partner_code.map(iso)
    x.put("partner_actions", rows(act), kind="observed", licence="public-domain", source=FR,
          description="Events that name each partner, and all-partner events (from the event scopes).")
    x.put("hs_chapters", rows(chapters), kind="observed", licence="public-domain",
          source=("Harmonized System chapter titles (WCO nomenclature as published by UN Comtrade)", COMTRADE[1]),
          description="HS 2-digit chapter codes and titles used for product-category filters.")

    # --- SEC (public) + statistics from French returns: company exposure ------------------------
    profiles = companies.build(r.results, pipeline.exposure_scores())
    comp = []
    for p in profiles:
        geo = p.geo if isinstance(p.geo, pd.DataFrame) else pd.DataFrame()
        comp.append({"ticker": p.ticker, "name": p.name, "why": p.why, "sic": p.sic, "sic_description": p.sic_description,
                     "industry": p.industry, "industry_name": p.industry_name, "filing_date": clean(p.filing_date),
                     "filing_url": p.url, "us_share": clean(p.us_share),
                     "geo": rows(geo[[c for c in ("member", "share") if c in geo.columns]]) if len(geo) else [],
                     "tariff_sentences": int(getattr(p.tariff, "sentences", 0) or 0),
                     "quotes": [{"kind": q[0], "text": q[1]} for q in (p.quotes or [])][:6]})
    x.put("companies", comp, kind="observed", licence="public-domain", source=SEC, date_keys=("filing_date",),
          description="15 companies: SEC 10-K revenue by geography and tariff sentences quoted from the 10-K.")
    if "no-redistribution" in x.allowed:
        cc = []
        for p in profiles:
            if isinstance(p.cars, pd.DataFrame) and len(p.cars):
                for rr in rows(p.cars):
                    cc.append({"ticker": p.ticker, **rr})
        x.put("company_industry_cars", cc, kind="estimate", licence="no-redistribution", derived=True, source=FRENCH,
              description="CAR of each company's FF49 industry portfolio (not the company's own stock).")
    else:
        x.skipped["company_industry_cars"] = "derived from Ken French returns (the library forbids redistribution)"

    # --- estimates derived from Ken French returns (licence unclear) -----------------------------
    res = r.results.copy()
    res["industry_name"] = res.industry.map(names)
    res["event_label"] = res.event_id.map(labels)
    x.put("industry_cars", rows(res[["event_id", "industry", "industry_name", "window", "car", "se", "t", "ci_low",
                                     "ci_high", "raw_return", "market_return", "n_est"]]),
          kind="estimate", licence="no-redistribution", derived=True, source=FRENCH,
          description="Cumulative abnormal return (market model) per industry and event, with 95% CI.")
    summ = [{"event_id": s.event.event_id, "day0": clean(s.day0), "window": s.window,
             "market_return": clean(s.market_return), "median_car": clean(s.median_car),
             "n_industries": s.n_industries, "n_sig_neg": s.n_sig_neg, "n_sig_pos": s.n_sig_pos}
            for s in r.summaries]
    x.put("event_summaries", summ, kind="estimate", licence="no-redistribution", derived=True, source=FRENCH, date_keys=("day0",),
          description="Per event: market return, median industry CAR and count of significant industries.")
    x.put("spread", rows(r.spread), kind="estimate", licence="no-redistribution", derived=True, source=FRENCH,
          description="High-minus-low China-import-exposure CAR spread per event, 95% bootstrap CI.")
    x.put("slopes", rows(r.slopes), kind="estimate", licence="no-redistribution", derived=True, source=FRENCH,
          description="Slope of CAR on exposure per event (OLS; HC1 SE).")
    x.put("placebo", rows(r.placebo), kind="estimate", licence="no-redistribution", derived=True, source=FRENCH,
          description="Where each event's spread falls among spreads on random non-event days.")
    paths_df = r.group_paths if isinstance(r.group_paths, pd.DataFrame) else pd.DataFrame()
    x.put("group_paths", {"rows": rows(paths_df), "band": rows(r.placebo_band)}, kind="estimate", licence="no-redistribution",
          derived=True, source=FRENCH, description="Average CAR path of high/low exposure groups, days -5..+5, "
          "with the placebo 95% band.")

    # --- observed, unclear licence: WITS tariffs and FRED dollar -------------------------------
    tar = r.context.tariffs.copy()
    tar.index.name = tar.index.name or "hs_chapter"
    tar = tar.reset_index()
    tar = tar.rename(columns={tar.columns[0]: "year"}).melt(id_vars="year", var_name="partner", value_name="rate_pct")
    x.put("tariff_rates_by_year", rows(tar.dropna(subset=["rate_pct"])), kind="observed", licence="unclear", source=WITS,
          description="US applied tariff, all goods (simple average %), by year: MFN and preferential rates for "
                      "Canada, Mexico and Korea. Coverage is limited to these four series.")
    ch_t = pd.read_csv(paths.EXTRACT / "wits_us_tariff_by_chapter.csv", skiprows=1, dtype={"hs_chapter": str})[["year", "partner", "rate_type", "hs_chapter", "products", "rate"]]
    x.put("tariff_rates_by_chapter", rows(ch_t), kind="observed", licence="unclear", source=WITS,
          description="US applied tariff by HS chapter (simple average % of ad valorem HS6 rates). Excludes Section 232/301 and IEEPA duties.")
    # Dollar index: taken directly from the Federal Reserve Board (public domain, federalreserve.gov/disclaimer.htm),
    # not from FRED, whose terms restrict storing and redistributing its copy. Same H.10 series, same values.
    from tariffstudy import fred
    fed_file = paths.EXTRACT / "fed_h10_broad_dollar.csv"
    if fed_file.exists():
        dol = pd.read_csv(fed_file, skiprows=1, parse_dates=["date"])
        day0 = {s.event.event_id: s.day0 for s in r.summaries}
        x.put("dollar_index", rows(dol), kind="observed", licence="public-domain", source=FED, date_keys=("date",),
              description="Nominal broad trade-weighted US dollar index (H.10, Jan 2006 = 100, daily, from 2017).")
        x.put("dollar_moves", rows(fred.event_moves(dol, day0)), kind="observed", licence="public-domain", source=FED,
              description="Dollar index change over each event window (day -1 close to day +1).")
    else:
        x.skipped["dollar_index"] = "data/extract/fed_h10_broad_dollar.csv missing: run scripts/fetch_open_data.py"
    wdi_file = paths.EXTRACT / "wdi_tariff_rates.csv"
    if wdi_file.exists():
        wdi = pd.read_csv(wdi_file, skiprows=1)
        x.put("wdi_tariff_rates", rows(wdi), kind="observed", licence="open", source=WDI,
              description="Applied tariff rate, all products (%), simple and trade-weighted mean, every economy, "
                          "2010 onward (World Bank staff estimates from WITS/TRAINS and WTO data; CC BY 4.0).")
    else:
        x.skipped["wdi_tariff_rates"] = "data/extract/wdi_tariff_rates.csv missing: run scripts/fetch_open_data.py"

    # --- public-domain replacement analyses: BLS price event study (src/tariffstudy/pricestudy.py) ----------
    from tariffstudy import pricestudy
    bls_file = paths.EXTRACT / "bls_price_indexes.csv"
    if bls_file.exists():
        bls = pd.read_csv(bls_file, skiprows=1)
        cat = bls.drop_duplicates("series_id")[["series_id", "label", "group"]]
        ser = {sid: pricestudy.monthly(g) for sid, g in bls.groupby("series_id")}
        bls_rows = bls.assign(date=bls.year.astype(str) + "-" + bls.month.map("{:02d}".format))
        x.put("price_series", {"series": rows(cat), "rows": rows(bls_rows[["series_id", "date", "value"]])},
              kind="observed", licence="public-domain", source=BLS, date_keys=(),
              description="Monthly price indexes (not seasonally adjusted): PPI by industry and import prices by origin.")
        x.meta["price_series"]["latest_date"] = str(bls_rows.date.max())
        eff = []
        for e in evs:
            mo = pd.Period(e.announce_date, "M")
            for sid, idx in ser.items():
                for k in (3, 6):
                    f = pricestudy.effect(idx, mo, k=k, n=24)
                    if f is None:
                        continue
                    eff.append({"series_id": sid, "event_id": e.event_id, "event_month": str(mo), "window_months": k,
                                "abnormal": f.abnormal, "actual": f.actual, "expected": f.expected, "se": f.se,
                                "t": f.t, "ci_low": f.ci_low, "ci_high": f.ci_high, "n_est": f.n_est})
        x.put("price_effects", eff, kind="estimate", licence="public-domain", derived=True, source=BLS,
              description="Abnormal log price change in the k months from the announcement month, versus the index's "
                          "own drift over the previous 24 months, with a 95% interval (pricestudy.effect).")
        rate_of = {r_.event_id: float(r_.added_rate_pp) for r_ in rates.itertuples()}
        sc = []
        for sid in cat[cat.group != "origin"].series_id:
            for k in (3, 6):
                got = {d["event_id"]: d["abnormal"] for d in eff if d["series_id"] == sid and d["window_months"] == k}
                sv = pricestudy.sensitivities(got, rate_of)
                if sv:
                    sc.append({"series_id": sid, "window_months": k, "n": sv.n, "mean": sv.mean, "sd": sv.sd,
                               "multiplier": sv.multiplier, "per_event": [{"event_id": a, "per_point": b} for a, b in sv.per_event]})
        x.put("price_scenario", {"rows": sc, "rates": [{"event_id": k_, "added_rate_pp": v} for k_, v in sorted(rate_of.items())],
                                 "rate_min": min(rate_of.values()), "rate_max": max(rate_of.values())},
              kind="scenario-input", licence="public-domain", derived=True, source=BLS,
              description="Abnormal price change per tariff point over the past China actions with a quoted added rate; "
                          "95% prediction range for one more action (pricestudy.sensitivities).")
        x.put("company_price_links", [{"ticker": t_, "series_id": s_, "basis": b_} for t_, (s_, b_) in COMPANY_PRICE_SERIES.items()],
              kind="observed", licence="public-domain", source=BLS,
              description="Each company's closest BLS industry price index, chosen by hand from its SIC code.")
    else:
        x.skipped["price_effects"] = "data/extract/bls_price_indexes.csv missing: run scripts/fetch_open_data.py"

    # --- what-if inputs: sensitivity (estimate) and Comtrade-derived exposure shares ------------
    try:
        sens = scenario.sensitivities(r.results, pipeline.exposure_scores(), rates)
        x.put("scenario_sensitivity", {"rows": rows(sens.table), "n": sens.n, "mean": sens.mean, "sd": sens.sd,
                                       "low": sens.low, "high": sens.high, "multiplier": sens.multiplier,
                                       "rate_min": float(sens.table.added_rate_pp.min()),
                                       "rate_max": float(sens.table.added_rate_pp.max()), "china_code": exposure.CHINA},
              kind="scenario-input", licence="no-redistribution", derived=True, source=FRENCH,
              description="CAR change per point of tariff per unit of import share, from past China actions; "
                          "95% prediction range for one more action.")
    except scenario.ScenarioError as e:
        x.skipped["scenario_sensitivity"] = str(e)
    frame = crosswalk.load(paths.CROSSWALK, sic_map=extract.load_sic_map(paths.EXTRACT),
                           chapters=list(chapters["hs_chapter"]))
    year = int(hs2.year.max())
    m = hs2[(hs2.year == year) & (hs2.flow == "M")]
    world = crosswalk.allocate(m[m.partner_code == exposure.WORLD], frame).groupby("industry")["value_usd"].sum()
    world = world[world > 0]
    shares = []
    for code in codes:
        part = m[m.partner_code == code]
        if part.empty:
            continue
        mapped = frame[frame.sic_lo.notna()][["hs_chapter", "industry", "weight"]]
        al = part.merge(mapped, on="hs_chapter", how="inner")   # same weights as crosswalk.allocate, kept by chapter
        al["value_usd"] = al.value_usd * al.weight
        for (ind, ch), v in al.groupby(["industry", "hs_chapter"])["value_usd"].sum().items():
            if ind in world.index and v > 0:
                shares.append({"partner_code": code, "iso3": iso.get(code), "industry": ind, "hs_chapter": ch,
                               "share": float(f"{v / world[ind]:.6g}")})
    x.put("scenario_exposure", {"year": year, "industry_names": names, "rows": shares}, kind="scenario-input",
          licence="no-redistribution", derived=True, source=COMTRADE,
          description="Share of each industry's US imports from a partner in an HS chapter (ratio only; no USD).")
    tot = totals[(totals.flow == "M")] if "flow" in totals.columns else totals
    if {"partner_code", "year", "value_usd"} <= set(tot.columns):
        w = tot[tot.partner_code == exposure.WORLD].set_index("year")["value_usd"]
        ps = tot[tot.partner_code != exposure.WORLD].copy()
        ps["share_of_us_imports"] = ps.apply(lambda q: q.value_usd / w.get(q.year, float("nan")), axis=1)
        ps["iso3"] = ps.partner_code.map(iso)
        x.put("partner_import_shares", rows(ps[["partner_code", "iso3", "year", "share_of_us_imports"]]),
              kind="observed", licence="no-redistribution", derived=True, source=COMTRADE,
              description="Partner share of US goods imports (ratio only; no USD values).")

    manifest = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "profile": profile,
                "datasets": x.meta, "withheld": x.skipped,
                "notice": "Observed = historical data. Estimate = historical statistical estimate with uncertainty. "
                          "Scenario = hypothetical what-if. Nothing here is a forecast."}
    (OUT / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=1) + "\n")
    print(f"profile {profile}: {len(x.meta)} datasets written, {len(x.skipped)} withheld -> {OUT.relative_to(ROOT)}")
    for k, v in sorted(x.skipped.items()):
        print(f"  withheld {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
