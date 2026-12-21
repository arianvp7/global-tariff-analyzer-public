"""Cached, checksummed downloads with a manifest of URL, licence and retrieval date.

Every public source the project uses is listed in SOURCES. A download is
skipped when the file is already on disk, and every file that is downloaded
is recorded in data/manifest.json with its SHA-256 so a later rebuild can show
exactly which bytes it used.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

from . import paths

USER_AGENT = "tariff-event-study research script (github.com/arianvp7)"
FRENCH_FTP = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_LICENCE = (
    "Kenneth R. French Data Library; free to download, copyright Eugene F. Fama "
    "and Kenneth R. French. Cited; raw files are fetched at build time and not "
    "redistributed."
)


@dataclass(frozen=True)
class Source:
    key: str
    url: str
    filename: str
    licence: str
    unzip: bool = False


SOURCES: dict[str, Source] = {
    s.key: s
    for s in [
        Source(
            "french_49_daily",
            FRENCH_FTP + "49_Industry_Portfolios_daily_CSV.zip",
            "49_Industry_Portfolios_daily_CSV.zip",
            FRENCH_LICENCE,
            unzip=True,
        ),
        Source(
            "french_factors_daily",
            FRENCH_FTP + "F-F_Research_Data_Factors_daily_CSV.zip",
            "F-F_Research_Data_Factors_daily_CSV.zip",
            FRENCH_LICENCE,
            unzip=True,
        ),
        Source(
            "french_siccodes49",
            FRENCH_FTP + "Siccodes49.zip",
            "Siccodes49.zip",
            FRENCH_LICENCE,
            unzip=True,
        ),
    ]
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(manifest: Path = paths.MANIFEST) -> dict:
    if manifest.exists():
        return json.loads(manifest.read_text())
    return {}


def save_manifest(entries: dict, manifest: Path = paths.MANIFEST) -> None:
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(entries, indent=2, sort_keys=True) + "\n")


class QuotaExceeded(RuntimeError):
    """The server refused the call for a while (HTTP 403 or 429 with a Retry-After header).

    `wait` is the number of seconds the server asked for. Asking again sooner is
    refused too, so the caller should wait that long instead of retrying.
    """

    def __init__(self, url: str, wait: float, message: str):
        super().__init__(f"{url} refused for {wait:.0f} seconds: {message}")
        self.url = url
        self.wait = wait


# A Retry-After up to this long is waited out inside http_get; a longer one is raised as QuotaExceeded.
SHORT_RETRY_AFTER = 60.0


def retry_after_seconds(value: str | None, now: dt.datetime | None = None) -> float | None:
    """Seconds in a Retry-After header: a number of seconds or an HTTP date. None when absent or unreadable."""
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    from email.utils import parsedate_to_datetime

    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=dt.timezone.utc)
    now = now or dt.datetime.now(dt.timezone.utc)
    return max(0.0, (when - now).total_seconds())


def http_get(url: str, retries: int = 6, timeout: int = 60, sleep=time.sleep) -> bytes:
    """GET a URL with a descriptive User-Agent, retrying with doubling waits.

    Six attempts wait 2, 4, 8, 16 and 32 seconds between them (62 seconds in
    all, no wait after the last), so a short network fault such as a failed DNS
    lookup partway through the 44 UN Comtrade calls in CI does not end the run.

    A refusal with a Retry-After header (HTTP 403 or 429, as the UN Comtrade
    preview API sends with "Out of call volume quota") is different: asking
    again before that time is refused as well. A wait of up to a minute is
    taken here in place of the doubling wait; a longer one raises
    QuotaExceeded at once, so the caller can decide whether to wait that long.
    """
    last: Exception | None = None
    wait = 0.0
    for attempt in range(retries):
        if attempt:
            sleep(wait or 2**attempt)
        wait = 0.0
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last = exc
            after = retry_after_seconds(exc.headers.get("Retry-After")) if exc.headers else None
            if exc.code in (403, 429) and after is not None:
                if after > SHORT_RETRY_AFTER:
                    try:
                        body = exc.read().decode("utf-8", "replace").strip()
                    except Exception:  # the body only adds detail to the message
                        body = ""
                    raise QuotaExceeded(url, after, body or f"HTTP {exc.code} {exc.reason}") from exc
                wait = max(after, 1.0)
        except Exception as exc:  # network errors are retried, then re-raised
            last = exc
    raise RuntimeError(f"failed to fetch {url} after {retries} attempts: {last}")


def record(entries: dict, key: str, url: str, path: Path, licence: str,
           retrieved: str | None = None) -> dict:
    """Add or update one manifest entry for a file now on disk."""
    entries[key] = {
        "url": url,
        "file": path.name,
        "sha256": sha256(path),
        "bytes": path.stat().st_size,
        "licence": licence,
        "retrieved": retrieved or dt.date.today().isoformat(),
    }
    return entries[key]


def fetch(source: Source, raw_dir: Path = paths.RAW, force: bool = False,
          getter=http_get, manifest: Path = paths.MANIFEST) -> Path:
    """Download one source into raw_dir (unless cached) and update the manifest.

    Returns the path of the downloaded file. Zip archives are extracted next to
    it. `getter` is injectable so tests never touch the network.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    target = raw_dir / source.filename
    entries = load_manifest(manifest)
    if force or not target.exists():
        target.write_bytes(getter(source.url))
        record(entries, source.key, source.url, target, source.licence)
        save_manifest(entries, manifest)
    elif source.key not in entries:
        record(entries, source.key, source.url, target, source.licence)
        save_manifest(entries, manifest)
    if source.unzip:
        with zipfile.ZipFile(target) as zf:
            zf.extractall(raw_dir)
    return target


def verify(source: Source, raw_dir: Path = paths.RAW,
           manifest: Path = paths.MANIFEST) -> bool:
    """True when the cached file still matches the checksum in the manifest."""
    entry = load_manifest(manifest).get(source.key)
    target = raw_dir / source.filename
    return bool(entry) and target.exists() and sha256(target) == entry["sha256"]
