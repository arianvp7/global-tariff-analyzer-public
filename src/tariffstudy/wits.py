"""US applied tariff rates by HS chapter and partner from WITS (UNCTAD TRAINS).

Uses the World Bank WITS SDMX API (no key, no sign-in). One call returns every
HS 6-digit product for one reporter, partner and year, with the simple average
of the ad valorem rates over the national tariff lines inside that product:

    OBS_VALUE = SUM_OF_RATES / (TOTALNOOFLINES - NBR_NA_LINES)

`NBR_NA_LINES` are lines with a specific or compound duty (cents per kilo and
the like) that TRAINS "reported" data cannot express as a percentage; they
are left out of the average, as WITS does. The parser checks this identity on
every row and rejects a response that breaks it. Chapter and all-goods
averages are then the simple mean of the 6-digit product rates, the WITS
convention.

Two kinds of call are made:

* partner 000 (World): the MFN rate, the rate the US charges any WTO member
  without a trade agreement. WITS returns no partner record for China,
  Germany, Japan, India, Viet Nam or the UK in 2017, so they paid MFN that
  year; China paid MFN throughout.
* partners with a US free trade agreement (Canada, Mexico, Korea): TRAINS only
  lists the products where a preference exists, so the applied rate is the
  preferential row where there is one and the MFN row for every other
  product.

What TRAINS does *not* contain matters for this study: the Section 232 steel
and aluminium duties, the Section 301 duties on China and the 2025 IEEPA
duties are temporary additional duties in chapter 99 of the US tariff
schedule, and they are not part of the MFN or preferential rates here. The
trend chart therefore shows the statutory schedule the events were layered
on top of, not the duty importers actually paid.
"""

from __future__ import annotations

import datetime as dt
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

from . import fetch, paths

API = ("https://wits.worldbank.org/API/V1/SDMX/V21/datasource/TRN/reporter/{reporter}"
       "/partner/{partner}/product/all/year/{year}/datatype/reported")
LICENCE = (
    "World Bank WITS, UNCTAD TRAINS tariff data; used under the World Bank WITS terms "
    "with attribution to WITS and UNCTAD TRAINS; only chapter averages are redistributed."
)
REPORTER = 840  # United States, ISO numeric code as WITS uses it
MFN = "000"     # WITS partner code for World: the MFN schedule
MFN_YEARS = tuple(range(2010, 2024))   # 2023 was the latest US year in TRAINS on 2026-12-04
PREF_YEARS = tuple(range(2010, 2022))  # partner rows stop after 2021 in TRAINS
PREF_PARTNERS = {124: "Canada", 484: "Mexico", 410: "Rep. of Korea"}
PAUSE_SECONDS = 1.0
TOLERANCE = 1e-4  # rates are stored as 32-bit floats in TRAINS, e.g. 6.80000019073486

FILE = "wits_us_tariff_by_chapter.csv"
COLUMNS = ["year", "partner_code", "partner", "rate_type", "hs_chapter", "nomenclature",
           "products", "av_products", "skipped_products", "lines", "na_lines", "pref_lines",
           "sum_product_rates", "rate"]

NOTE = ("Extract of World Bank WITS / UNCTAD TRAINS tariff data, SDMX API {api}, reporter "
        "United States, datatype reported, retrieved {date}. Simple averages in percent of "
        "the ad valorem HS 6-digit product rates; Section 232/301 and IEEPA duties not "
        "included.\n")


class WitsError(RuntimeError):
    pass


def query_url(year: int, partner: int | str = MFN) -> str:
    p = partner if isinstance(partner, str) else f"{partner:03d}"
    return API.format(reporter=REPORTER, partner=p, year=year)


def http_get(url: str, retries: int = 3, timeout: int = 180) -> bytes:
    """GET with retries; a 404 is WITS saying "NoRecordsFound" and returns b""."""
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": fetch.USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return b""
            last = exc
        except Exception as exc:  # network errors are retried, then re-raised
            last = exc
        time.sleep(2**attempt)
    raise RuntimeError(f"failed to fetch {url}: {last}")


def _int(value: str | None) -> int | None:
    return None if value in (None, "") else int(value)


def parse_response(payload: bytes | str, skipped: list[str] | None = None) -> list[dict]:
    """Parse one SDMX structure-specific response into one record per HS 6-digit product.

    An empty body or WITS's "NoRecordsFound" text gives an empty list. Rows
    with a blank line count or blank sum of rates (TRAINS leaves them blank
    for a handful of products) cannot be checked or averaged; they are left
    out and their product codes appended to `skipped`.
    """
    text = payload.decode() if isinstance(payload, bytes) else payload
    if not text.strip() or "NoRecordsFound" in text[:200]:
        return []
    root = ET.fromstring(text)
    out = []
    for series in root.iter("Series"):
        if series.get("REPORTER") != str(REPORTER):
            raise WitsError(f"unexpected reporter {series.get('REPORTER')}")
        for obs in series.iter("Obs"):
            lines, na = _int(obs.get("TOTALNOOFLINES")), _int(obs.get("NBR_NA_LINES"))
            if lines is None or na is None or "" in (obs.get("SUM_OF_RATES", ""), obs.get("OBS_VALUE", "")):
                if skipped is not None:
                    skipped.append(series.get("PRODUCTCODE"))
                continue
            total = float(obs.get("SUM_OF_RATES"))
            rate = float(obs.get("OBS_VALUE"))
            if lines - na > 0 and abs(total / (lines - na) - rate) > TOLERANCE:
                raise WitsError(f"product {series.get('PRODUCTCODE')}: OBS_VALUE {rate} is not "
                                f"SUM_OF_RATES / ad valorem lines ({total} / {lines - na})")
            out.append({
                "year": int(obs.get("TIME_PERIOD")),
                "partner": series.get("PARTNER"),
                "product": series.get("PRODUCTCODE"),
                "tariff_type": obs.get("TARIFFTYPE"),
                "nomenclature": obs.get("NOMENCODE"),
                "lines": lines,
                "na_lines": na,
                "pref_lines": _int(obs.get("NBR_PREF_LINES")) or 0,
                "sum_of_rates": total,
                "rate": rate,
            })
    products = [r["product"] for r in out]
    if len(products) != len(set(products)):
        raise WitsError("duplicate products in one response")
    return out


def applied(mfn_rows: list[dict], pref_rows: list[dict], pref_skipped=()) -> list[dict]:
    """Applied rates for an FTA partner: the preferential row where TRAINS has one, else MFN.

    Products whose preferential row was blank (`pref_skipped`) are dropped
    rather than filled with MFN, which would overstate the partner's rate.
    """
    pref = {r["product"]: r for r in pref_rows}
    unknown = set(pref) - {r["product"] for r in mfn_rows}
    if unknown:
        raise WitsError(f"preferential products missing from the MFN schedule: {sorted(unknown)[:5]}")
    drop = set(pref_skipped)
    return [pref.get(r["product"], r) for r in mfn_rows if r["product"] not in drop]


def by_chapter(rows: list[dict]) -> pd.DataFrame:
    """Simple average of the 6-digit product rates per HS chapter.

    Each HS 6-digit product with at least one ad valorem line counts once,
    whatever the number of national tariff lines under it, which is how WITS
    defines its simple averages. Products whose lines are all specific duties
    have no ad valorem rate and are left out.
    """
    df = pd.DataFrame(rows)
    df["hs_chapter"] = df["product"].str[:2]
    df["av"] = (df["lines"] - df["na_lines"]) > 0
    df["av_rate"] = df["rate"].where(df["av"], 0.0)
    g = (df.groupby(["year", "hs_chapter"])
         .agg(nomenclature=("nomenclature", "first"), products=("product", "size"),
              av_products=("av", "sum"), lines=("lines", "sum"), na_lines=("na_lines", "sum"),
              pref_lines=("pref_lines", "sum"), sum_product_rates=("av_rate", "sum"))
         .reset_index())
    g["rate"] = (g["sum_product_rates"] / g["av_products"]).where(g["av_products"] > 0)
    return g


def all_goods(table: pd.DataFrame) -> pd.DataFrame:
    """Simple average over every product with an ad valorem rate, per year and partner."""
    g = (table.groupby(["year", "partner_code", "partner", "rate_type"])
         [["products", "av_products", "lines", "na_lines", "pref_lines", "sum_product_rates"]]
         .sum().reset_index())
    g["rate"] = g["sum_product_rates"] / g["av_products"]
    return g


def _with_skipped(table: pd.DataFrame, skipped: list[str]) -> pd.DataFrame:
    """Add the number of products left out of each chapter because TRAINS left them blank."""
    counts = pd.Series([p[:2] for p in set(skipped)], dtype=str).value_counts()
    return table.assign(skipped_products=table["hs_chapter"].map(counts).fillna(0).astype(int))


def fetch_all(getter=http_get, sleep=time.sleep, pause: float = PAUSE_SECONDS,
              mfn_years=MFN_YEARS, pref_years=PREF_YEARS, partners=PREF_PARTNERS) -> pd.DataFrame:
    """Download the MFN schedule and FTA-partner preferences and average them by chapter.

    `getter` and `sleep` are injectable so tests never touch the network or wait.
    """
    frames, calls = [], 0

    def get(url: str, skipped: list[str]) -> list[dict]:
        nonlocal calls
        if calls:
            sleep(pause)
        calls += 1
        return parse_response(getter(url), skipped)

    for year in mfn_years:
        mfn = get(query_url(year), skipped := [])
        if not mfn:
            raise WitsError(f"no MFN rows for {year}")
        if {r["tariff_type"] for r in mfn} != {"MFN"}:
            raise WitsError(f"non-MFN rows in the MFN response for {year}")
        t = by_chapter(mfn).assign(partner_code=0, partner="World (MFN)", rate_type="MFN")
        frames.append(_with_skipped(t, skipped))
        if year not in pref_years:
            continue
        for code, name in partners.items():
            pref = get(query_url(year, code), pref_skipped := [])
            if not pref:
                continue  # no partner record in TRAINS for this year
            t = by_chapter(applied(mfn, pref, pref_skipped)).assign(partner_code=code, partner=name,
                                                                    rate_type="applied")
            frames.append(_with_skipped(t, skipped + pref_skipped))
    out = pd.concat(frames, ignore_index=True)[COLUMNS]
    return out.sort_values(["year", "partner_code", "hs_chapter"]).reset_index(drop=True)


def save(table: pd.DataFrame, out_dir: Path = paths.EXTRACT, retrieved: str | None = None) -> Path:
    retrieved = retrieved or dt.date.today().isoformat()
    path = out_dir / FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        f.write(NOTE.format(api=API.format(reporter=REPORTER, partner="{partner}", year="{year}"),
                            date=retrieved))
        table.to_csv(f, index=False, float_format="%.6f")
    return path


def load(extract_dir: Path = paths.EXTRACT) -> pd.DataFrame:
    return pd.read_csv(extract_dir / FILE, skiprows=1, dtype={"hs_chapter": str})


def load_or_fetch(extract_dir: Path = paths.EXTRACT, force: bool = False, getter=http_get,
                  sleep=time.sleep, manifest: Path = paths.MANIFEST) -> pd.DataFrame:
    """Serve the cached extract when present; otherwise download, save and record it."""
    if not force and (extract_dir / FILE).exists():
        return load(extract_dir)
    path = save(fetch_all(getter=getter, sleep=sleep), extract_dir)
    entries = fetch.load_manifest(manifest)
    fetch.record(entries, "wits_us_tariff_by_chapter",
                 API.format(reporter=REPORTER, partner="{partner}", year="{year}"), path, LICENCE)
    fetch.save_manifest(entries, manifest)
    return load(extract_dir)
