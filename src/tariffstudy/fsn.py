"""Geographic revenue from the SEC Financial Statement and Notes data sets.

The SEC's Division of Economic and Risk Analysis publishes every XBRL fact
filed with the financial statements and their notes, including the facts
that carry a dimension. One zip per month (per quarter before October 2025)
holds tab-separated tables; three are read here:

* sub.tsv: one row per filing (adsh = accession number, form, period, fiscal year);
* num.tsv: one row per numeric fact (tag, end date ddate, number of quarters
  qtrs, unit uom, hash of the dimensions dimh, value);
* dim.tsv: the dimensions behind each hash, written "Axis=Member;" with the
  "Axis" and "Member" suffixes and the taxonomy prefix removed.

Revenue by geography is a revenue fact with exactly one dimension on the
srt:StatementGeographicalAxis, which appears here as "Geographical=...". A
member is either an ISO country code ("US", "CN") or a company's own region
("OtherCountries", "EMEA"). The rules:

1. Only the 10-K itself (adsh), annual facts (qtrs 4), US dollars, no
   co-registrant, and the latest fiscal year end in the filing.
2. Revenue tags are tried in the order of REVENUE_TAGS; the first one with
   geographic facts is used, and its total is the fact of the same tag and
   date with no dimension, so shares never mix two revenue definitions.
3. Facts that combine geography with another axis (a business segment, a
   product, export sales) are slices, not a split of the whole company. They
   are used only when the filing has no geography-alone split, and then the
   largest slice is taken and its scope (for example
   "BusinessGroup=Automotive") is kept and shown next to the numbers.
4. When a company tags no geographic revenue in its 10-K, the profile says
   "not disclosed"; nothing is filled in from other sources.

Members are reported as filed. They may overlap (a company can tag both
"US" and "Americas"), so shares are shown member by member and are not
forced to add to 100%.
"""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import pandas as pd

from . import fetch, paths

PAGE = "https://www.sec.gov/data-research/sec-markets-data/financial-statement-notes-data-sets"
BASE = "https://www.sec.gov/files/dera/data/financial-statement-notes-data-sets/{period}_notes.zip"
LICENCE = ("SEC Financial Statement and Notes data sets (Division of Economic and Risk Analysis); "
           "US government publication, free to use; only the rows of the chosen 10-Ks are kept.")
RAW_DIR = paths.RAW / "sec" / "notes"
FILE = "sec_geographic_revenue.csv"
GEO = "Geographical"
REVENUE_TAGS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
]
COLUMNS = ["ticker", "adsh", "period_file", "tag", "ddate", "scope", "member", "value", "total"]
NOTE = ("# SEC Financial Statement and Notes data sets {page}; annual revenue facts of each 10-K with "
        "one dimension on srt:StatementGeographicalAxis, and the undimensioned total of the same tag; "
        "retrieved {date}\n")


def period_for(filing_date: str) -> str:
    """Name of the data set holding a filing: monthly from October 2025, quarterly before."""
    y, m = int(filing_date[:4]), int(filing_date[5:7])
    if (y, m) >= (2025, 10):
        return f"{y}_{m:02d}"
    return f"{y}q{(m - 1) // 3 + 1}"


def _tsv(zf: zipfile.ZipFile, name: str):
    with zf.open(name) as f:
        reader = csv.reader(io.TextIOWrapper(f, "utf-8", newline=""), delimiter="\t",
                            quoting=csv.QUOTE_NONE)
        header = next(reader)
        for row in reader:
            yield dict(zip(header, row))


def read_facts(zip_path: Path, adshs: set[str], tags: list[str] = REVENUE_TAGS) -> pd.DataFrame:
    """Annual USD facts of the given filings and tags, with their dimension text."""
    facts = []
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open("num.tsv") as f:
            text = io.TextIOWrapper(f, "utf-8", newline="")
            header = text.readline().rstrip("\n").split("\t")
            for line in text:
                if line[:20] not in adshs:  # adsh is the first, fixed-width field
                    continue
                x = dict(zip(header, line.rstrip("\n").split("\t")))
                if (x["adsh"] in adshs and x["tag"] in tags and x["qtrs"] == "4" and x["uom"] == "USD"
                        and x["coreg"] == "" and x.get("iprx", "0") == "0" and x["value"] != ""):
                    facts.append(x)
        hashes = {x["dimh"] for x in facts}
        dims = {d["dimhash"]: d["segments"] for d in _tsv(zf, "dim.tsv") if d["dimhash"] in hashes}
    out = pd.DataFrame(facts, columns=["adsh", "tag", "ddate", "dimh", "value"])
    out["segments"] = out["dimh"].map(dims).fillna("")
    out["value"] = out["value"].astype(float)
    return out.drop(columns="dimh")


def axes(segments: str) -> dict[str, str]:
    """'Geographical=US;' -> {'Geographical': 'US'}."""
    return dict(p.split("=", 1) for p in segments.split(";") if p)


EMPTY = ["adsh", "tag", "ddate", "scope", "member", "value", "total"]


def _slices(t: pd.DataFrame) -> dict[str, list[tuple[str, float]]]:
    """Geographic facts of one tag grouped by their other dimensions ('' = geography alone)."""
    out: dict[str, list[tuple[str, float]]] = {}
    for seg, v in zip(t["segments"], t["value"]):
        a = axes(seg)
        if GEO not in a:
            continue
        other = {k: m for k, m in a.items() if k != GEO}
        if len(other) > 1 and set(other) != {"BusinessSegments", "ConsolidationItems"}:
            continue
        scope = ";".join(f"{k}={m}" for k, m in sorted(other.items()))
        out.setdefault(scope, []).append((a[GEO], v))
    return out


def geographic_revenue(facts: pd.DataFrame) -> pd.DataFrame:
    """Apply the rules to the facts of one filing; empty when nothing is tagged.

    First choice: geography alone (scope ""), trying the tags in order. Only
    when no tag has that, the largest single slice is used, for example the
    Automotive business group or export sales, and its scope is kept so the
    page can say which part of revenue the split covers.
    """
    if facts.empty:
        return pd.DataFrame(columns=EMPTY)
    latest = facts["ddate"].max()
    f = facts[facts["ddate"] == latest]
    candidates = []
    for tag in REVENUE_TAGS:
        t = f[f["tag"] == tag]
        if t.empty:
            continue
        total = t.loc[t["segments"] == "", "value"]
        for scope, geo in _slices(t).items():
            candidates.append((scope != "", -sum(abs(v) for _, v in geo), REVENUE_TAGS.index(tag), tag, scope,
                               geo, float(total.iloc[0]) if len(total) else float("nan")))
    whole = [c for c in candidates if not c[0] and c[6] == c[6]]  # geography alone, with a total
    pick = min(whole, key=lambda c: c[2]) if whole else (min(candidates) if candidates else None)
    if pick is None:
        return pd.DataFrame(columns=EMPTY)
    _, _, _, tag, scope, geo, total = pick
    rows = pd.DataFrame(geo, columns=["member", "value"]).drop_duplicates("member")
    rows.insert(0, "scope", scope)
    rows.insert(0, "ddate", latest)
    rows.insert(0, "tag", tag)
    rows.insert(0, "adsh", f["adsh"].iloc[0])
    rows["total"] = total
    return rows[EMPTY]


def build(filings: pd.DataFrame, raw_dir: Path = RAW_DIR, getter=None, extract_dir: Path = paths.EXTRACT,
          manifest: Path = paths.MANIFEST, retrieved: str | None = None) -> pd.DataFrame:
    """Download the data sets that hold the chosen 10-Ks and write the geographic extract.

    `getter(url) -> bytes` is only called for a data set not already in raw_dir.
    """
    import datetime as dt

    entries = fetch.load_manifest(manifest)
    parts = []
    filings = filings.assign(period_file=filings["filing_date"].map(period_for))
    for period, group in filings.groupby("period_file"):
        url = BASE.format(period=period)
        zpath = raw_dir / f"{period}_notes.zip"
        if not zpath.exists():
            if getter is None:
                raise FileNotFoundError(f"{zpath} is missing; run tariffstudy fetch --edgar")
            raw_dir.mkdir(parents=True, exist_ok=True)
            zpath.write_bytes(getter(url))
        fetch.record(entries, f"sec_notes_{period}", url, zpath, LICENCE, retrieved)
        facts = read_facts(zpath, set(group["accession"]))
        for row in group.itertuples():
            geo = geographic_revenue(facts[facts["adsh"] == row.accession])
            if len(geo):
                geo.insert(0, "ticker", row.ticker)
                geo.insert(2, "period_file", period)
                parts.append(geo)
    table = pd.concat(parts, ignore_index=True)[COLUMNS] if parts else pd.DataFrame(columns=COLUMNS)
    path = extract_dir / FILE
    with open(path, "w", newline="") as f:
        f.write(NOTE.format(page=PAGE, date=retrieved or dt.date.today().isoformat()))
        table.to_csv(f, index=False, float_format="%.0f")
    fetch.record(entries, "sec_geographic_revenue", PAGE, path, LICENCE, retrieved)
    fetch.save_manifest(entries, manifest)
    return load(extract_dir)


def load(extract_dir: Path = paths.EXTRACT) -> pd.DataFrame:
    g = pd.read_csv(extract_dir / FILE, comment="#", dtype={"ddate": str, "member": str, "scope": str},
                    keep_default_na=False)  # "NA" would otherwise turn a Namibia member into a missing value
    g["total"] = pd.to_numeric(g["total"]).astype(float)  # blank where the tag has no undimensioned total
    return g
