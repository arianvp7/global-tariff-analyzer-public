"""Filesystem locations used by every module, resolved from the repo root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"            # full downloads, git-ignored
EXTRACT = DATA / "extract"    # small committed extract so tests run offline
MANIFEST = DATA / "manifest.json"
EVENTS_CSV = DATA / "events.csv"
SITE = ROOT / "site"
CROSSWALK = DATA / "hs2_ff49_crosswalk.csv"  # hand-written HS chapter -> SIC -> FF49 table
