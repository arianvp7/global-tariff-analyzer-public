"""UN Comtrade: annual US imports and exports by partner and HS chapter.

Uses the public preview API (no key, no sign-in). The preview returns at most
500 records per call, so every call is kept well under that: one call per
year, flow and partner for the 2-digit chapters (about 97 rows), and one call
per year and flow for the all-partner totals (about 225 rows). A response
that reaches the limit is treated as truncated and rejected. Calls are spaced
by a pause so the shared public service is not hammered.

Two years are fetched: 2017, the last full year before the 2018-2019 tariff
events, and 2024, the last full year before the 2025 events. Exposure must be
measured on data dated before each event, so these are the only years needed.

Values are in current US dollars as reported by the United States. US imports
are valued CIF (cost, insurance and freight to the US border) and US exports
FOB (free on board at the US port); `value_usd` is Comtrade's `primaryValue`,
which is the CIF value for imports and the FOB value for exports.

Nothing from Comtrade is committed. Section 5 of the UN Comtrade licence
agreement (https://comtrade.un.org/en/license-agreement) prohibits
redistribution or publication without the prior written permission of the
United Nations, so the three files are written to data/raw/comtrade/
(git-ignored) by `python -m tariffstudy fetch --comtrade`, and CI downloads
them before the tests. docs/LICENSING.md has the details.
"""

from __future__ import annotations

import json
import time
import urllib.parse
from pathlib import Path

import pandas as pd

from . import fetch, paths

API = "https://comtradeapi.un.org/public/v1/preview/C/A/HS"
LICENCE = (
    "UN Comtrade Database, United Nations Statistics Division; public preview "
    "API. Licence agreement section 5 prohibits redistribution without the UN's "
    "prior written permission: kept in data/raw/comtrade, never committed "
    "(docs/LICENSING.md)."
)
DIR = paths.RAW / "comtrade"   # git-ignored
MISSING = ("no UN Comtrade data in data/raw/comtrade: it is not committed because the UN Comtrade "
           "licence agreement prohibits redistribution; run `python -m tariffstudy fetch --no-french "
           "--comtrade` to download it (about 44 calls, 5 minutes, no key)")
# Where everything built from these files says its trade data came from (demo, report, results.md).
DATA_NOTE = "US trade by partner and HS chapter from the UN Comtrade download in data/raw/comtrade (not committed)"
REPORTER = 842  # United States in the UN M49-based Comtrade reporter list
YEARS = (2017, 2024)
FLOWS = {"M": "import", "X": "export"}

# Partners with chapter detail. World (0) gives total US trade by chapter; the
# others are the largest US trading partners and the countries named in the
# 2018-2019 and 2025 actions (China under Section 301, Canada and Mexico in the
# steel and aluminium retaliation and the 2025 orders). Codes are Comtrade's.
PARTNERS = {
    0: "World",
    124: "Canada",
    156: "China",
    276: "Germany",
    392: "Japan",
    410: "Rep. of Korea",
    484: "Mexico",
    699: "India",
    704: "Viet Nam",
    826: "United Kingdom",
}

ROW_LIMIT = 500
PAUSE_SECONDS = 2.0

HS2_FILE = "comtrade_us_hs2_by_partner.csv"
TOTALS_FILE = "comtrade_us_totals_by_partner.csv"
CHAPTERS_FILE = "comtrade_hs_chapters.csv"

HS2_COLUMNS = ["year", "flow", "partner_code", "partner_iso", "hs_chapter",
               "classification", "value_usd"]
TOTALS_COLUMNS = ["year", "flow", "partner_code", "partner_iso", "partner", "value_usd"]

NOTE = ("Extract of the UN Comtrade Database (United Nations Statistics Division), "
        "public preview API {api}, reporter United States, retrieved {date}. "
        "Values in current US dollars (imports CIF, exports FOB).\n")


class ComtradeError(RuntimeError):
    pass


def query_url(year: int, flow: str, cmd: str, partner: int | None = None) -> str:
    """URL for one preview call. `partner=None` asks for every partner.

    customsCode C00, motCode 0 and partner2Code 0 select the totals over
    customs procedure, transport mode and second partner, so each
    (partner, commodity) pair appears exactly once.
    """
    if flow not in FLOWS:
        raise ValueError(f"flow must be one of {sorted(FLOWS)}, got {flow!r}")
    params = {
        "reporterCode": REPORTER,
        "period": year,
        "flowCode": flow,
        "cmdCode": cmd,
        "customsCode": "C00",
        "motCode": 0,
        "partner2Code": 0,
        "includeDesc": "true",
    }
    if partner is not None:
        params["partnerCode"] = partner
    return API + "?" + urllib.parse.urlencode(params)


def parse_response(payload: bytes | str) -> list[dict]:
    """Parse one preview response into tidy records.

    Raises ComtradeError when the API reports an error or when the response
    hits the row limit (the data would be silently cut off).
    """
    doc = json.loads(payload)
    if doc.get("error"):
        raise ComtradeError(f"Comtrade error: {doc['error']}")
    data = doc.get("data") or []
    if len(data) >= ROW_LIMIT or (doc.get("count") or 0) >= ROW_LIMIT:
        raise ComtradeError(f"response has {len(data)} rows, at the {ROW_LIMIT}-row preview limit; "
                            "split the query")
    out = []
    for r in data:
        if r.get("customsCode") != "C00" or r.get("motCode") != 0 or r.get("partner2Code") != 0:
            continue  # breakdowns, not totals
        if r["reporterCode"] != REPORTER:
            raise ComtradeError(f"unexpected reporter {r['reporterCode']}")
        out.append({
            "year": int(r["refYear"]),
            "flow": r["flowCode"],
            "partner_code": int(r["partnerCode"]),
            "partner_iso": r.get("partnerISO"),
            "partner": r.get("partnerDesc"),
            "cmd_code": str(r["cmdCode"]),
            "cmd_desc": r.get("cmdDesc"),
            "classification": r.get("classificationCode"),
            "value_usd": float(r["primaryValue"]),
        })
    keys = [(o["year"], o["flow"], o["partner_code"], o["cmd_code"]) for o in out]
    if len(keys) != len(set(keys)):
        raise ComtradeError("duplicate (year, flow, partner, commodity) rows in response")
    return out


# A download stopped by a network fault is resumed this many times in all, this far apart.
ROUNDS = 3
ROUND_WAIT_SECONDS = 120.0
# When the preview API answers "Out of call volume quota" (HTTP 403 with Retry-After, raised by
# fetch.http_get as QuotaExceeded), the download waits the time the API gives plus a margin and
# resumes; such waits do not use up the rounds above. It gives up when the waits would add up to
# more than QUOTA_WAIT_LIMIT_SECONDS, well inside the 6-hour limit of a GitHub Actions job.
QUOTA_MARGIN_SECONDS = 15.0
QUOTA_WAIT_LIMIT_SECONDS = 2 * 3600.0


def call_file(url: str, calls_dir: Path) -> Path:
    """Where the response to one call is kept: the query string, made safe as a file name."""
    query = urllib.parse.urlparse(url).query
    return calls_dir / (query.replace("&", "_").replace("=", "-") + ".json")


def call_list(years=YEARS, partners=PARTNERS) -> list[tuple[str, str]]:
    """The (kind, url) of every call, in order: per year and flow, the all-partner totals and
    then the chapter detail for each partner (2 years x 2 flows x (1 + 10) = 44 calls)."""
    calls = []
    for year in years:
        for flow in FLOWS:
            calls.append(("total", query_url(year, flow, "TOTAL")))
            for p in partners:
                calls.append(("hs2", query_url(year, flow, "AG2", p)))
    return calls


# Raise when the three files change for the same calls (new columns, other parsing), so CI
# does not reuse files in the old layout.
FILE_FORMAT = 1


def cache_key(years=YEARS, partners=PARTNERS) -> str:
    """Key for the CI cache of data/raw/comtrade: a hash of the calls made and the layout of
    the files written. It changes only when the download would give different files, not on
    every edit to this module, so CI does not call the shared preview API again for nothing."""
    import hashlib

    parts = [f"format {FILE_FORMAT}", NOTE, ",".join(HS2_COLUMNS), ",".join(TOTALS_COLUMNS),
             *(f"{kind} {url}" for kind, url in call_list(years, partners))]
    return "comtrade-" + hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def fetch_all(getter=fetch.http_get, sleep=time.sleep, pause: float = PAUSE_SECONDS,
              years=YEARS, partners=PARTNERS, calls_dir: Path | None = None,
              ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Download chapter detail for `partners` and all-partner totals.

    Returns (hs2, totals, chapters) data frames. `getter` and `sleep` are
    injectable so tests never touch the network or wait. With `calls_dir`,
    each response that parses is written there and a call whose file is
    already there is read from disk, so a run stopped by a network fault
    (after `fetch.http_get` has given up) starts again at the call that
    failed instead of repeating the ones that worked.
    """
    calls = call_list(years, partners)
    hs2, totals = [], []
    fetched = 0
    for kind, url in calls:
        kept = call_file(url, calls_dir) if calls_dir is not None else None
        if kept is not None and kept.exists():
            payload = kept.read_bytes()
        else:
            if fetched:
                sleep(pause)
            payload = getter(url)
            fetched += 1
        rows = parse_response(payload)
        if kept is not None and not kept.exists():
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_bytes(payload)
        if not rows:
            raise ComtradeError(f"no rows returned for {url}")
        (hs2 if kind == "hs2" else totals).extend(rows)

    hs2_df = pd.DataFrame(hs2).rename(columns={"cmd_code": "hs_chapter"})
    bad = hs2_df[~hs2_df["hs_chapter"].str.fullmatch(r"\d{2}")]
    if len(bad):
        raise ComtradeError(f"non-chapter codes in AG2 response: {sorted(bad['hs_chapter'].unique())}")
    chapters = (hs2_df.sort_values("year", kind="stable")
                .drop_duplicates("hs_chapter", keep="last")[["hs_chapter", "cmd_desc"]]
                .rename(columns={"cmd_desc": "description"})
                .sort_values("hs_chapter").reset_index(drop=True))
    hs2_df = hs2_df[HS2_COLUMNS].sort_values(["year", "flow", "partner_code", "hs_chapter"])
    tot_df = pd.DataFrame(totals)
    if set(tot_df["cmd_code"]) != {"TOTAL"}:
        raise ComtradeError("totals response contains commodity rows")
    tot_df = tot_df[TOTALS_COLUMNS].sort_values(["year", "flow", "partner_code"])
    return hs2_df.reset_index(drop=True), tot_df.reset_index(drop=True), chapters


def _write(frame: pd.DataFrame, path: Path, retrieved: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        f.write(NOTE.format(api=API, date=retrieved))
        frame.to_csv(f, index=False, float_format="%.0f")


def save(hs2: pd.DataFrame, totals: pd.DataFrame, chapters: pd.DataFrame,
         out_dir: Path = DIR, retrieved: str | None = None) -> list[Path]:
    import datetime as dt

    retrieved = retrieved or dt.date.today().isoformat()
    written = []
    for frame, name in [(hs2, HS2_FILE), (totals, TOTALS_FILE), (chapters, CHAPTERS_FILE)]:
        _write(frame, out_dir / name, retrieved)
        written.append(out_dir / name)
    return written


def _read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, skiprows=1, dtype={"hs_chapter": str, "flow": str,
                                                "partner_iso": str},
                       keep_default_na=False, na_values=[""])


def available(data_dir: Path = DIR) -> bool:
    """True when all three files have been downloaded on this machine."""
    return all((data_dir / n).exists() for n in (HS2_FILE, TOTALS_FILE, CHAPTERS_FILE))


def load(data_dir: Path = DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Read (hs2, totals, chapters) from the local download."""
    if not available(data_dir):
        raise ComtradeError(MISSING)
    return (_read(data_dir / HS2_FILE), _read(data_dir / TOTALS_FILE),
            _read(data_dir / CHAPTERS_FILE))


def load_or_fetch(data_dir: Path = DIR, force: bool = False, getter=fetch.http_get,
                  sleep=time.sleep, manifest: Path = paths.MANIFEST, rounds: int = ROUNDS,
                  round_wait: float = ROUND_WAIT_SECONDS,
                  quota_wait_limit: float = QUOTA_WAIT_LIMIT_SECONDS):
    """Serve the local download when present; otherwise download, save and record it.

    The response to each call is kept in data_dir/calls until the three files
    are written. When a call still fails after the retries in `fetch.http_get`
    (about a minute), the download waits `round_wait` seconds and resumes at
    that call, up to `rounds` times in all, so a network fault of several
    minutes does not fail CI and no call that worked is made twice. When the
    API says its call quota is used up, the download waits the time the API
    gives (plus QUOTA_MARGIN_SECONDS) and resumes, until those waits would pass
    `quota_wait_limit` seconds. `force` discards kept responses and downloads
    everything again.
    """
    if not force and available(data_dir):
        return load(data_dir)
    calls_dir = data_dir / "calls"
    if force and calls_dir.exists():
        for old in calls_dir.glob("*.json"):
            old.unlink()
    attempt, quota_waited = 1, 0.0
    while True:
        try:
            hs2, totals, chapters = fetch_all(getter=getter, sleep=sleep, calls_dir=calls_dir)
            break
        except fetch.QuotaExceeded as exc:
            wait = exc.wait + QUOTA_MARGIN_SECONDS
            if quota_waited + wait > quota_wait_limit:
                raise
            kept = len(list(calls_dir.glob("*.json"))) if calls_dir.exists() else 0
            print(f"UN Comtrade call quota used up after {kept} of {len(call_list())} calls "
                  f"({exc}); resuming in {wait:.0f} seconds", flush=True)
            sleep(wait)
            quota_waited += wait
        except RuntimeError as exc:  # http_get gave up; a bad response (ComtradeError) is not retried
            if isinstance(exc, ComtradeError) or attempt == rounds:
                raise
            attempt += 1
            print(f"UN Comtrade download stopped ({exc}); resuming in {round_wait:.0f} seconds "
                  f"(round {attempt} of {rounds})", flush=True)
            sleep(round_wait)
    written = save(hs2, totals, chapters, data_dir)
    entries = fetch.load_manifest(manifest)
    for key, path in zip(["comtrade_us_hs2_by_partner", "comtrade_us_totals_by_partner",
                          "comtrade_hs_chapters"], written):
        fetch.record(entries, key, API, path, LICENCE)
    fetch.save_manifest(entries, manifest)
    if calls_dir.exists():
        for done in calls_dir.glob("*.json"):
            done.unlink()
        calls_dir.rmdir()
    return load(data_dir)
