"""Download the two openly licensed sources that replace unclear-licence data in the public build.

1. Federal Reserve Board, H.10 release, Broad Dollar Index (nominal, daily), series H10/H10/JRXWTFB_N.B,
   downloaded directly from the Board's Data Download Program (not from FRED).
   Terms: https://www.federalreserve.gov/disclaimer.htm says information on the Board's website is in the
   public domain and may be copied and distributed without permission; cite the Board as the source.
   Replaces data/extract/fred_dtwexbgs.csv (FRED's own terms restrict storing and redistributing its copy).

2. World Bank World Development Indicators: applied tariff rate, all products, simple mean
   (TM.TAX.MRCH.SM.AR.ZS) and weighted mean (TM.TAX.MRCH.WM.AR.ZS), every economy, 2010 onward.
   Terms: the indicator metadata (api.worldbank.org/v2/sources/2/series/<id>/metadata) gives
   License_Type "CC BY-4.0" for both series. Attribution: "The World Bank: World Development Indicators".
   Replaces the WITS/TRAINS extract for the year-level rates (WITS/TRAINS itself has no confirmed
   redistribution permission).

Usage: python scripts/fetch_open_data.py   (writes data/extract/fed_h10_broad_dollar.csv and
data/extract/wdi_tariff_rates.csv; both files are small and redistributable)."""
from __future__ import annotations

import csv
import io
import json
import sys
import urllib.request
from datetime import date
from pathlib import Path

try:  # macOS Python: use the system trust store instead of disabling verification
    import truststore
    truststore.inject_into_ssl()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parents[1]
EXTRACT = ROOT / "data" / "extract"
UA = {"User-Agent": "global-tariff-analyzer/1.0 (research; contact via GitHub repository)"}
FED_SERIES = "122e3bcb627e8e53f1bf72a1a09cfb81"   # DDP package "H.10 Daily Indexes"
FED_URL = ("https://www.federalreserve.gov/datadownload/Output.aspx?rel=H10&series=" + FED_SERIES +
           "&lastobs=&from=01/01/2017&to=12/31/{y}&filetype=csv&label=include&layout=seriescolumn&type=package")
WDI = {"TM.TAX.MRCH.SM.AR.ZS": "simple_mean", "TM.TAX.MRCH.WM.AR.ZS": "weighted_mean"}
WDI_URL = "https://api.worldbank.org/v2/country/all/indicator/{ind}?format=json&date=2010:{y}&per_page=20000"
META_URL = "https://api.worldbank.org/v2/sources/2/series/{ind}/metadata?format=json"


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def fed(today: date) -> int:
    text = get(FED_URL.format(y=today.year)).decode("utf-8-sig")
    rows = list(csv.reader(io.StringIO(text)))
    head = next(i for i, r in enumerate(rows) if r and r[0] == "Time Period")
    col = rows[head].index("JRXWTFB_N.B")
    out = [(r[0], r[col]) for r in rows[head + 1:] if r and r[col] not in ("", "ND", "NC", "NA")]
    if len(out) < 1000:
        raise SystemExit(f"Fed H.10: only {len(out)} rows; refusing to write")
    with open(EXTRACT / "fed_h10_broad_dollar.csv", "w", newline="") as f:
        f.write("Board of Governors of the Federal Reserve System, H.10 release, Nominal Broad Dollar Index "
                f"(JRXWTFB_N.B, Jan 2006 = 100, daily), downloaded from federalreserve.gov on {today}. "
                "Public domain (federalreserve.gov/disclaimer.htm). Days without a value are dropped.\n")
        w = csv.writer(f)
        w.writerow(["date", "value"])
        w.writerows(out)
    return len(out)


def wdi(today: date) -> int:
    economies = {c["id"]: c for c in json.loads(get("https://api.worldbank.org/v2/country?format=json&per_page=400"))[1]
                 if c["region"]["id"] != "NA"}          # aggregates (regions, income groups) have region "NA"
    out = []
    for ind, label in WDI.items():
        meta = json.loads(get(META_URL.format(ind=ind)))
        lic = {m["id"]: m["value"] for m in meta["source"][0]["concept"][0]["variable"][0]["metatype"]}
        if lic.get("License_Type", "").replace(" ", "") != "CCBY-4.0":
            raise SystemExit(f"{ind}: licence is {lic.get('License_Type')!r}, not CC BY-4.0; refusing to write")
        page = json.loads(get(WDI_URL.format(ind=ind, y=today.year)))
        for r in page[1] or []:
            if r["value"] is None or r["countryiso3code"] not in economies:
                continue
            out.append([r["countryiso3code"], r["country"]["value"], int(r["date"]), label, round(float(r["value"]), 4)])
    out.sort()
    with open(EXTRACT / "wdi_tariff_rates.csv", "w", newline="") as f:
        f.write("The World Bank: World Development Indicators: Tariff rate, applied, all products (%), "
                f"TM.TAX.MRCH.SM.AR.ZS and TM.TAX.MRCH.WM.AR.ZS, downloaded from api.worldbank.org on {today}. "
                "Licence CC BY 4.0 (indicator metadata License_Type).\n")
        w = csv.writer(f)
        w.writerow(["iso3", "country", "year", "measure", "rate_pct"])
        w.writerows(out)
    return len(out)


def main() -> int:
    today = date.today()
    EXTRACT.mkdir(parents=True, exist_ok=True)
    print(f"fed_h10_broad_dollar.csv: {fed(today)} rows")
    print(f"wdi_tariff_rates.csv: {wdi(today)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
