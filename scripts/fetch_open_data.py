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

3. U.S. Bureau of Labor Statistics: Producer Price Indexes by industry (NAICS) and Import Price Indexes by
   locality of origin, monthly, 2016-2025, from the public API v1 (no key; at most 25 series and 10 years a call).
   Terms: https://www.bls.gov/opub/copyright-information.htm says BLS material is in the public domain and may be
   used without permission, citing BLS as the source. The API terms ask for the access date and the disclaimer
   "BLS.gov cannot vouch for the data or analyses derived from these data." Both are written into the file header.
   Replaces, for the public build, the inputs of the industry, company and what-if analyses (Ken French returns).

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


# (series id, label, group). Labels are NAICS / BLS titles typed here; group "industry" = PPI by NAICS industry,
# "commodity" = PPI commodity index, "origin" = import price index by locality of origin.
BLS_SERIES = [
    ("PCU311---311---", "Food manufacturing", "industry"),
    ("PCU312---312---", "Beverage and tobacco product manufacturing", "industry"),
    ("PCU313---313---", "Textile mills", "industry"),
    ("PCU315---315---", "Apparel manufacturing", "industry"),
    ("PCU321---321---", "Wood product manufacturing", "industry"),
    ("PCU322---322---", "Paper manufacturing", "industry"),
    ("PCU325---325---", "Chemical manufacturing", "industry"),
    ("PCU326---326---", "Plastics and rubber products manufacturing", "industry"),
    ("PCU327---327---", "Nonmetallic mineral product manufacturing", "industry"),
    ("PCU331---331---", "Primary metal manufacturing", "industry"),
    ("PCU332---332---", "Fabricated metal product manufacturing", "industry"),
    ("PCU333---333---", "Machinery manufacturing", "industry"),
    ("PCU334---334---", "Computer and electronic product manufacturing", "industry"),
    ("PCU335---335---", "Electrical equipment, appliance and component manufacturing", "industry"),
    ("PCU336---336---", "Transportation equipment manufacturing", "industry"),
    ("PCU337---337---", "Furniture and related product manufacturing", "industry"),
    ("PCU339---339---", "Miscellaneous manufacturing", "industry"),
    ("PCU331110331110", "Iron and steel mills and ferroalloy manufacturing", "industry"),
    ("PCU3313--3313--", "Alumina and aluminum production and processing", "industry"),
    ("PCU336110336110", "Automobile and light duty motor vehicle manufacturing", "industry"),
    ("PCU3363--3363--", "Motor vehicle parts manufacturing", "industry"),
    ("PCU33522-33522-", "Major household appliance manufacturing", "industry"),
    ("PCU333111333111", "Farm machinery and equipment manufacturing", "industry"),
    ("PCU333120333120", "Construction machinery manufacturing", "industry"),
    ("PCU336411336411", "Aircraft manufacturing", "industry"),
    ("PCU336991336991", "Motorcycle, bicycle and parts manufacturing", "industry"),
    ("PCU334111334111", "Electronic computer manufacturing", "industry"),
    ("PCU311615311615", "Poultry processing", "industry"),
    ("PCU316210316210", "Footwear manufacturing", "industry"),
    ("PCU326211326211", "Tire manufacturing (except retreading)", "industry"),
    ("PCU334413334413", "Semiconductor and related device manufacturing", "industry"),
    ("PCU339920339920", "Sporting and athletic goods manufacturing", "industry"),
    ("WPU01830131", "Soybeans (farm products)", "commodity"),
    ("EIUIR", "All imports", "origin"),
    ("EIUCOCHNTOT", "Imports from China", "origin"),
    ("EIUCOCANTOT", "Imports from Canada", "origin"),
    ("EIUCOMEXTOT", "Imports from Mexico", "origin"),
    ("EIUCOJPNTOT", "Imports from Japan", "origin"),
    ("EIUCOEECTOT", "Imports from the European Union", "origin"),
]
BLS_URL = "https://api.bls.gov/publicAPI/v1/timeseries/data/"


def bls(today: date) -> int:
    ids = [s[0] for s in BLS_SERIES]
    meta = {s[0]: s for s in BLS_SERIES}
    out = []
    for i in range(0, len(ids), 25):
        body = json.dumps({"seriesid": ids[i:i + 25], "startyear": "2016", "endyear": "2025"}).encode()
        req = urllib.request.Request(BLS_URL, data=body, headers={**UA, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.load(r)
        if d.get("status") != "REQUEST_SUCCEEDED":
            raise SystemExit(f"BLS API: {d.get('status')} {d.get('message')}")
        for s in d["Results"]["series"]:
            rows = [x for x in s["data"] if x["period"].startswith("M") and x["period"] != "M13" and x["value"] not in ("-", "")]
            if len(rows) < 60:
                raise SystemExit(f"BLS {s['seriesID']}: only {len(rows)} months; refusing to write")
            sid, label, group = meta[s["seriesID"]]
            out += [[sid, label, group, int(x["year"]), int(x["period"][1:]), float(x["value"])] for x in rows]
    out.sort()
    with open(EXTRACT / "bls_price_indexes.csv", "w", newline="") as f:
        f.write("U.S. Bureau of Labor Statistics, Producer Price Indexes and Import/Export Price Indexes (not seasonally "
                f"adjusted), retrieved from api.bls.gov on {today}. Public domain (bls.gov/opub/copyright-information.htm). "
                "BLS.gov cannot vouch for the data or analyses derived from these data.\n")
        w = csv.writer(f)
        w.writerow(["series_id", "label", "group", "year", "month", "value"])
        w.writerows(out)
    return len(out)


def main() -> int:
    today = date.today()
    EXTRACT.mkdir(parents=True, exist_ok=True)
    print(f"fed_h10_broad_dollar.csv: {fed(today)} rows")
    print(f"wdi_tariff_rates.csv: {wdi(today)} rows")
    print(f"bls_price_indexes.csv: {bls(today)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
