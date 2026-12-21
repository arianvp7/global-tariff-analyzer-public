"""Check the licence register, data/licences.csv, against the files git tracks and the download manifest.

The register has one row per data source.

Each row gives the source's licence or terms, the URL they were read from,
whether committed copies may be redistributed (`yes`, `no` or `unclear`), and
which committed files and manifest entries belong to it. docs/LICENSING.md
explains every verdict.

`problems` checks the register against the files git tracks and the
download manifest: every tracked file under data/ and tests/fixtures/ must
belong to exactly one source, no file of a `no` source may be tracked, and
every manifest entry must belong to a source.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REGISTER = ROOT / "data" / "licences.csv"
MANIFEST = ROOT / "data" / "manifest.json"
VERDICTS = ("yes", "no", "unclear")
COLUMNS = ["source_id", "source", "tracked_files", "manifest_keys", "licence", "terms_url", "redistribute", "basis"]
# The tree the register has to account for: data and the test fixtures copied from sources.
SCOPE = ("data/", "tests/fixtures/")


@dataclass(frozen=True)
class Source:
    source_id: str
    source: str
    tracked_files: tuple[str, ...]   # glob patterns, relative to the repository root
    manifest_keys: tuple[str, ...]   # prefixes of data/manifest.json keys
    licence: str
    terms_url: str
    redistribute: str
    basis: str

    def owns(self, path: str) -> bool:
        return any(fnmatch.fnmatchcase(path, p) for p in self.tracked_files)


def load(path: Path = REGISTER) -> list[Source]:
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise ValueError(f"{path.name}: columns {reader.fieldnames}, expected {COLUMNS}")
        return [Source(r["source_id"], r["source"], tuple(r["tracked_files"].split()),
                       tuple(r["manifest_keys"].split()), r["licence"], r["terms_url"],
                       r["redistribute"], r["basis"]) for r in reader]


def tracked(root: Path = ROOT) -> list[str]:
    """Files git tracks in the working tree (deleted-but-staged files excluded)."""
    out = subprocess.run(["git", "ls-files", "-z", "--", *SCOPE], cwd=root, capture_output=True, check=True).stdout
    return [p for p in out.decode().split("\0") if p and (root / p).exists()]


def problems(sources: list[Source], files: list[str], manifest: dict) -> list[str]:
    """Everything wrong with the register, as sentences; empty when it is complete and consistent."""
    out = []
    ids = [s.source_id for s in sources]
    if len(set(ids)) != len(ids):
        out.append("duplicate source_id")
    for s in sources:
        if s.redistribute not in VERDICTS:
            out.append(f"{s.source_id}: redistribute is {s.redistribute!r}, not one of {VERDICTS}")
        if not s.terms_url.startswith("https://"):
            out.append(f"{s.source_id}: terms_url is not an https URL")
        if not s.licence.strip() or not s.basis.strip():
            out.append(f"{s.source_id}: licence or basis is empty")
        if s.redistribute == "no" and s.tracked_files:
            out.append(f"{s.source_id}: may not be redistributed but lists tracked files")
    for f in files:
        if not f.startswith(SCOPE):
            continue
        owners = [s.source_id for s in sources if s.owns(f)]
        if len(owners) != 1:
            out.append(f"{f}: belongs to {owners or 'no source'}, expected exactly one")
        elif next(s for s in sources if s.source_id == owners[0]).redistribute == "no":
            out.append(f"{f}: tracked, but {owners[0]} may not be redistributed")
    banned = {e.get("file") for k, e in manifest.items()
              for s in sources if s.redistribute == "no" and k.startswith(s.manifest_keys)}
    for f in files:
        if Path(f).name in banned:
            out.append(f"{f}: has the name of a downloaded file of a source that may not be redistributed")
    for key in manifest:
        owners = [s.source_id for s in sources if s.manifest_keys and key.startswith(s.manifest_keys)]
        if len(owners) != 1:
            out.append(f"manifest entry {key}: belongs to {owners or 'no source'}, expected exactly one")
    return out


def summary_markdown(sources: list[Source], found: list[str]) -> str:
    lines = ["## Data licences (data/licences.csv, docs/LICENSING.md)", "",
             "| Source | Redistribute committed copies | Terms |", "|---|---|---|"]
    lines += [f"| {s.source_id} | {s.redistribute} | {s.terms_url} |" for s in sources]
    lines.append("")
    lines += ([f"Problems ({len(found)}):", ""] + [f"- {p}" for p in found]) if found else \
        ["Every tracked file under data/ and tests/fixtures/ and every manifest entry belongs to one source; "
         "no file of a source marked no is tracked."]
    return "\n".join(lines) + "\n"


def check(repo: Path = ROOT, sources: list[Source] | None = None) -> tuple[list[str], list[str]]:
    """(problems, held). In a repository marked PRIVATE_REPOSITORY, files of sources that may not be redistributed
    are allowed (they serve offline tests) and returned as `held`; such a repository must never be made public.
    The public export (scripts/make_public_export.py) has no marker, so there every such file is a problem."""
    sources = sources if sources is not None else load(repo / "data" / "licences.csv")
    found = problems(sources, tracked(repo), json.loads((repo / "data" / "manifest.json").read_text()))
    if not (repo / "PRIVATE_REPOSITORY").exists():
        return found, []
    held = [p for p in found if "may not be redistributed" in p]
    return [p for p in found if p not in held], held


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo", type=Path, default=ROOT, help="repository to check (default: this one)")
    args = ap.parse_args(argv)
    sources = load(args.repo / "data" / "licences.csv")
    found, held = check(args.repo, sources)
    for p in held:
        print(f"private repository only: {p}")
    print(summary_markdown(sources, found), end="")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
