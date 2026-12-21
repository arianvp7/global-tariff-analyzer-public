"""Scan the repository and its whole git history for secrets and personal information.

    python scripts/security_scan.py                 # Markdown summary on stdout
    python scripts/security_scan.py --json          # every finding as JSON
    python scripts/security_scan.py --show-values   # print matched values (they stay masked otherwise)

What is read:

- every blob reachable from any ref (all branches, remote branches, tags), under
  every path it had, so a file deleted or changed later is still scanned;
- the tracked working tree and untracked files that .gitignore does not hide;
- every commit message and tag message, and the author, committer and tagger
  identities of every commit and tag.

Each text is matched against the rules below. Values are masked in the output
by default, so running this does not copy a found secret into a log. Only the
standard library and the `git` command are used. Nothing is sent anywhere and
nothing is changed: history is read, never rewritten.

The rules are regular expressions for well-known credential formats and for
personal data. They find what has a recognisable shape; a password written
as an ordinary word, or a secret split over two lines, would be missed.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# (rule, category, pattern). Category "secret" means a credential; "personal"
# means personal information; both are listed for the owner, neither is fixed
# in history by this script.
RULES: list[tuple[str, str, re.Pattern]] = [
    ("private-key", "secret", re.compile(r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY(?: BLOCK)?-----")),
    ("aws-access-key-id", "secret", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("github-token", "secret", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{22,})")),
    ("slack-token", "secret", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}")),
    ("google-api-key", "secret", re.compile(r"\bAIza[0-9A-Za-z_-]{35}")),
    ("openai-or-anthropic-key", "secret", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}")),
    ("stripe-live-key", "secret", re.compile(r"\b[rs]k_live_[0-9A-Za-z]{20,}")),
    ("jwt", "secret", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}")),
    ("credentials-in-url", "secret", re.compile(r"\b[a-z][a-z0-9+.-]*://[^/\s:@\"'<>]+:[^/\s@\"'<>]+@[\w.-]+")),
    ("key-in-query-string", "secret",
     re.compile(r"(?i)[?&](?:api_?key|apikey|access_token|auth_token|token|subscription-key|client_secret)"
                r"=(?!\{|<|\$|\.\.\.)[A-Za-z0-9_\-]{12,}")),
    ("secret-assignment", "secret",
     re.compile(r"(?i)\b(?:api[_-]?key|apikey|secret(?:[_-]?key)?|access[_-]?key|auth[_-]?token|token|"
                r"password|passwd|pwd)\b[\"']?\s*[:=]\s*[\"']([^\"'\s]{12,})[\"']")),
    ("email-address", "personal", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")),
    ("home-directory-path", "personal", re.compile(r"(?:/Users/|/home/|[A-Za-z]:\\Users\\)([A-Za-z0-9._-]+)")),
]

# Values that are shaped like a finding but are documentation placeholders.
PLACEHOLDER_EMAIL_DOMAINS = ("example.com", "example.org", "example.net")
PLACEHOLDER_HOME_NAMES = {"runner", "you", "me", "user", "username", "name", "example", "shared"}

# File names that should not be in a repository at all, whatever they contain.
SENSITIVE_NAMES = re.compile(
    r"(?i)(?:^|/)(?:\.env(?:\..+)?|.*\.pem|.*\.key|.*\.p12|.*\.pfx|id_[rd]sa.*|id_ecdsa.*|id_ed25519.*|"
    r"\.netrc|\.pypirc|credentials(?:\.json)?|.*\.kdbx|settings\.local\.json|\.jobmax_pr\.json)$")
# Generated or local-only files: not secret, but a sign the .gitignore missed something.
GENERATED_NAMES = re.compile(r"(?:^|/)(?:[^/]+\.egg-info/|__pycache__/|\.DS_Store$|.*\.duckdb$|.*\.sqlite3?$)")

LARGE_BLOB = 1_000_000  # bytes


@dataclass(frozen=True)
class Finding:
    rule: str
    category: str
    where: str      # "blob", "worktree", "commit-message", "identity", "file-name"
    path: str       # file path, or commit/tag id for messages and identities
    value: str

    def masked(self) -> str:
        return mask(self.value, self.rule) if self.category in ("secret", "personal") else self.value


def mask(value: str, rule: str = "") -> str:
    """Keep enough to recognise a value without reproducing it: 'AKIA...MPLE' (20 chars)."""
    if rule == "email-address" and "@" in value:
        local, domain = value.split("@", 1)
        return f"{local[:3]}...@{domain}"
    if rule in ("home-directory-path", "image-metadata", "sensitive-file-name"):
        return value
    if len(value) <= 8:
        return value[:2] + "..." + f" ({len(value)} chars)"
    return f"{value[:4]}...{value[-4:]} ({len(value)} chars)"


def is_placeholder(rule: str, value: str, groups: tuple) -> bool:
    if rule == "email-address":
        domain = value.rsplit("@", 1)[1].lower()
        return domain.endswith(PLACEHOLDER_EMAIL_DOMAINS)
    if rule == "home-directory-path":
        return groups[0].lower() in PLACEHOLDER_HOME_NAMES
    return False


def scan_text(text: str, where: str, path: str) -> list[Finding]:
    found = []
    for rule, category, pattern in RULES:
        for m in pattern.finditer(text):
            if is_placeholder(rule, m.group(0), m.groups()):
                continue
            found.append(Finding(rule, category, where, path, m.group(0)))
    return found


def scan_name(path: str, where: str) -> list[Finding]:
    found = []
    if SENSITIVE_NAMES.search(path):
        found.append(Finding("sensitive-file-name", "secret", where, path, Path(path).name))
    if GENERATED_NAMES.search(path):
        found.append(Finding("generated-file", "hygiene", where, path, path))
    return found


def _git(*args: str, cwd: Path = ROOT, data: bytes | None = None) -> bytes:
    return subprocess.run(["git", *args], cwd=cwd, input=data, capture_output=True, check=True).stdout


IMAGE_MAGIC = {b"\x89PNG\r\n\x1a\n": "png", b"GIF87a": "gif", b"GIF89a": "gif", b"\xff\xd8\xff": "jpeg"}


def image_kind(data: bytes) -> str | None:
    for magic, kind in IMAGE_MAGIC.items():
        if data.startswith(magic):
            return kind
    return None


def image_metadata(data: bytes) -> list[str]:
    """Metadata blocks that can carry personal data: PNG text/EXIF/time chunks, JPEG APP1 (EXIF, XMP),
    GIF comment and non-looping application extensions. Pixels are not read."""
    found = []
    kind = image_kind(data)
    if kind == "png":
        i = 8
        while i + 8 <= len(data):
            n = int.from_bytes(data[i:i + 4], "big")
            chunk = data[i + 4:i + 8].decode("latin-1")
            if chunk in ("tEXt", "iTXt", "zTXt", "eXIf", "tIME"):
                found.append(f"png {chunk}")
            i += 12 + n
    elif kind == "jpeg":
        if b"Exif\0\0" in data[:65536] or b"http://ns.adobe.com/xap" in data[:65536]:
            found.append("jpeg EXIF/XMP")
    elif kind == "gif":
        found += _gif_extensions(data)
    return found


def _gif_extensions(data: bytes) -> list[str]:
    """Walk the GIF block structure (not a byte search, which matches inside compressed pixels)."""
    found = []
    flags = data[10]
    i = 13 + (3 * 2 ** ((flags & 7) + 1) if flags & 0x80 else 0)
    while i < len(data):
        block = data[i]
        if block == 0x3B:          # trailer
            break
        if block == 0x21:          # extension: label, then sub-blocks
            label = data[i + 1]
            j = i + 2
            first = data[j + 1:j + 1 + data[j]] if j < len(data) else b""
            while j < len(data) and data[j]:
                j += data[j] + 1
            if label == 0xFE:
                found.append("gif comment")
            elif label == 0xFF and not first.startswith(b"NETSCAPE2.0"):
                found.append("gif application " + first[:11].decode("latin-1"))
            i = j + 1
        elif block == 0x2C:        # image: descriptor, optional local table, LZW size, sub-blocks
            flags = data[i + 9]
            j = i + 10 + (3 * 2 ** ((flags & 7) + 1) if flags & 0x80 else 0) + 1
            while j < len(data) and data[j]:
                j += data[j] + 1
            i = j + 1
        else:
            found.append("gif unreadable block")
            break
    return found


def blob_text(data: bytes) -> tuple[str | None, str]:
    """(text to match, how it was read): gzip is decompressed, images are not matched, anything
    else is read as UTF-8 with undecodable bytes replaced (a NUL byte does not stop the scan)."""
    if data[:2] == b"\x1f\x8b":
        try:
            return gzip.decompress(data).decode("utf-8", errors="replace"), "gzip"
        except (OSError, EOFError):
            return None, "unreadable gzip"
    if image_kind(data):
        return None, "image"
    return data.decode("utf-8", errors="replace"), "text"


def unreachable(cwd: Path = ROOT) -> dict[str, list[str]]:
    """{type: [ids]} of objects no ref reaches (amended or rebased commits kept only by the reflog,
    dangling blobs from `git add`). They are local: a push never sends them, but a copy of this
    .git directory would carry them until `git gc` prunes them."""
    out = subprocess.run(["git", "fsck", "--unreachable", "--no-reflogs", "--no-progress"], cwd=cwd,
                         capture_output=True, text=True).stdout
    found: dict[str, list[str]] = {}
    for line in out.splitlines():
        parts = line.split()
        if len(parts) == 3 and parts[0] == "unreachable":
            found.setdefault(parts[1], []).append(parts[2])
    return found


def history_blobs(cwd: Path = ROOT, extra_commits: list[str] = (), extra_blobs: list[str] = ()) -> dict[str, set[str]]:
    """{blob id: every path it had} for all blobs reachable from any ref, from `extra_commits`
    and the `extra_blobs` themselves (path "(unreachable blob)")."""
    listing = _git("rev-list", "--objects", "--all", *extra_commits, cwd=cwd).decode()
    candidates = {}
    for line in listing.splitlines():
        sha, _, path = line.partition(" ")
        if path:
            candidates.setdefault(sha, set()).add(path)
    for sha in extra_blobs:
        candidates.setdefault(sha, {"(unreachable blob)"})
    if not candidates:
        return {}
    kinds = _git("cat-file", "--batch-check=%(objectname) %(objecttype)", cwd=cwd,
                 data="".join(s + "\n" for s in candidates).encode()).decode()
    blobs = {line.split()[0] for line in kinds.splitlines() if line.endswith(" blob")}
    return {s: p for s, p in candidates.items() if s in blobs}


def read_blobs(shas: list[str], cwd: Path = ROOT) -> dict[str, bytes]:
    out = _git("cat-file", "--batch", cwd=cwd, data="".join(s + "\n" for s in shas).encode())
    blobs, i = {}, 0
    while i < len(out):
        header_end = out.index(b"\n", i)
        sha, _, size = out[i:header_end].decode().split()
        start = header_end + 1
        blobs[sha] = out[start:start + int(size)]
        i = start + int(size) + 1
    return blobs


def scan(cwd: Path = ROOT) -> dict:
    """Everything this script measures, as plain data."""
    findings: list[Finding] = []
    stats = Counter()

    # 1. every blob in the history, including objects only the reflog or nothing still holds
    lost = unreachable(cwd)
    stats["unreachable_commits"] = len(lost.get("commit", []))
    stats["unreachable_blobs"] = len(lost.get("blob", []))
    blobs = history_blobs(cwd, lost.get("commit", []), lost.get("blob", []))
    contents = read_blobs(sorted(blobs), cwd)
    large, images = [], []
    for sha, paths_ in blobs.items():
        data = contents[sha]
        stats["blobs"] += 1
        stats["blob_bytes"] += len(data)
        name = sorted(paths_)[0]
        if len(data) > LARGE_BLOB:
            large.append((name, len(data)))
        text, how = blob_text(data)
        stats[f"blobs_{how.replace(' ', '_')}"] += 1
        if how == "image":
            meta = image_metadata(data)
            images.append((name, meta))
            findings.extend(Finding("image-metadata", "personal", "blob", p, m) for m in meta for p in sorted(paths_))
        if text is None:
            continue
        for f in scan_text(text, "blob", name):
            findings.extend(Finding(f.rule, f.category, f.where, p, f.value) for p in sorted(paths_))
    history_paths = sorted({p for ps in blobs.values() for p in ps})
    stats["history_paths"] = len(history_paths)
    for p in history_paths:
        findings.extend(scan_name(p, "history-path"))

    # 2. the working tree: tracked files and untracked files .gitignore does not hide
    tree = _git("ls-files", "--cached", "--others", "--exclude-standard", cwd=cwd).decode().splitlines()
    for p in tree:
        stats["worktree_files"] += 1
        findings.extend(scan_name(p, "worktree-path"))
        f = cwd / p
        if not f.is_file():
            continue
        text, _ = blob_text(f.read_bytes())
        if text is not None:
            findings.extend(scan_text(text, "worktree", p))

    # 3. commit and tag messages, and every identity
    log = _git("log", "--all", *lost.get("commit", []), "--format=%H%x00%an%x00%ae%x00%cn%x00%ce%x00%B%x1e", cwd=cwd).decode()
    identities = Counter()
    for record in log.split("\x1e"):
        record = record.strip("\n")
        if not record:
            continue
        sha, an, ae, cn, ce, body = record.split("\x00", 5)
        stats["commits"] += 1
        identities[f"author {an} <{ae}>"] += 1
        identities[f"committer {cn} <{ce}>"] += 1
        findings.extend(scan_text(body, "commit-message", sha[:7]))
    tags = _git("for-each-ref", "refs/tags", "--format=%(objectname:short)%00%(taggername)%00%(taggeremail)"
                "%00%(contents)%1e", cwd=cwd).decode()
    for record in tags.split("\x1e"):
        record = record.strip("\n")
        if not record:
            continue
        sha, tn, te, body = record.split("\x00", 3)
        stats["tags"] += 1
        if tn:
            identities[f"tagger {tn} {te}"] += 1
        findings.extend(scan_text(body, "tag-message", sha))
    for ident, n in identities.items():
        for f in scan_text(ident, "identity", ident.split(" ", 1)[0]):
            if f.rule == "email-address":
                findings.append(f)

    return {"stats": dict(stats), "findings": findings, "identities": dict(identities),
            "large_blobs": sorted(large, key=lambda x: -x[1]), "images": sorted(images)}


def summary_markdown(result: dict, show_values: bool = False) -> str:
    s = result["stats"]
    lines = ["### Security scan", "",
             f"{s.get('commits', 0)} commits, {s.get('tags', 0)} tags, {s.get('blobs', 0)} distinct blobs "
             f"({s.get('blob_bytes', 0):,} bytes: {s.get('blobs_text', 0)} read as text, "
             f"{s.get('blobs_gzip', 0)} decompressed from gzip, {s.get('blobs_image', 0)} images checked "
             f"for metadata only) under "
             f"{s.get('history_paths', 0)} paths in the history, and {s.get('worktree_files', 0)} files "
             "in the working tree. Of these, "
             f"{s.get('unreachable_commits', 0)} commits and {s.get('unreachable_blobs', 0)} loose blobs are "
             "reached by no branch or tag (amended commits, dangling blobs); a push does not send these.", "",
             "| Category | Rule | Where | Distinct values | Hits | Paths |", "|---|---|---|---:|---:|---:|"]
    groups = defaultdict(list)
    for f in result["findings"]:
        groups[(f.category, f.rule, f.where)].append(f)
    if not groups:
        lines.append("| - | none | - | 0 | 0 | 0 |")
    for (cat, rule, where), fs in sorted(groups.items()):
        lines.append(f"| {cat} | {rule} | {where} | {len({f.value for f in fs})} | {len(fs)} | "
                     f"{len({f.path for f in fs})} |")
    lines += ["", "#### Distinct values (masked unless --show-values)", ""]
    by_value = defaultdict(set)
    for f in result["findings"]:
        by_value[(f.rule, f.value if show_values else f.masked())].add(f.path)
    for (rule, value), paths_ in sorted(by_value.items()):
        shown = ", ".join(sorted(paths_)[:3]) + (f" and {len(paths_) - 3} more" if len(paths_) > 3 else "")
        lines.append(f"- {rule}: `{value}` in {shown}")
    lines += ["", "#### Identities in commits and tags", ""]
    for ident, n in sorted(result["identities"].items()):
        if not show_values:
            ident = re.sub(RULES[-2][2], lambda m: mask(m.group(0), "email-address"), ident)
        lines.append(f"- {ident}: {n}")
    lines += ["", f"#### Blobs over {LARGE_BLOB:,} bytes", ""]
    lines += [f"- {p}: {n:,} bytes" for p, n in result["large_blobs"]] or ["- none"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true", help="every finding as JSON")
    ap.add_argument("--show-values", action="store_true", help="print matched values unmasked")
    ap.add_argument("--repo", type=Path, default=ROOT, help="repository to scan (default: this one)")
    args = ap.parse_args(argv)
    result = scan(args.repo)
    if args.json:
        out = dict(result, findings=[dict(asdict(f), value=f.value if args.show_values else f.masked())
                                     for f in result["findings"]])
        print(json.dumps(out, indent=2))
    else:
        print(summary_markdown(result, args.show_values), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
