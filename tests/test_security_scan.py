"""scripts/security_scan.py finds what it claims to find, in files, in deleted files,
in amended commits, in gzip files and in image metadata, and this repository has
no credential anywhere in its history.

Every fake credential below is assembled from pieces at run time, so this file
itself contains no string the scanner would flag.
"""

import gzip
import importlib.util
import os
import subprocess
import sys
import zlib

import pytest

from tariffstudy import paths

SPEC = importlib.util.spec_from_file_location("security_scan", paths.ROOT / "scripts" / "security_scan.py")
SS = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = SS  # dataclasses look the module up by name
SPEC.loader.exec_module(SS)

FAKE = {
    "aws-access-key-id": "AK" + "IA" + "ABCDEFGHIJKLMNOP",
    "github-token": "gh" + "p_" + "a1B2" * 9,
    "slack-token": "xo" + "xb-" + "123456789012-abcdefABCDEF",
    "google-api-key": "AI" + "za" + "Sy" + "A" * 33,
    "openai-or-anthropic-key": "sk" + "-ant-" + "api03-" + "Z" * 30,
    "stripe-live-key": "sk" + "_live_" + "4" * 24,
    "private-key": "-----BEGIN " + "RSA PRIVATE KEY-----",
    "jwt": "ey" + "J" + "hbGciOiJIUzI1NiJ9" + ".ey" + "J" + "zdWIiOiIxMjM0NTY3ODkwIn0" + "." + "abcdefghijklmnop",
    "credentials-in-url": "https://" + "alice:" + "hunter2hunter2" + "@db.internal.test",
    "key-in-query-string": "https://api.test/v1?series=X&" + "api_key=" + "0123456789abcdef0123",
    "secret-assignment": 'API' + '_KEY = "' + "q" * 20 + '"',
    "email-address": "jane.roe" + "@" + "mail.test.org",
    "home-directory-path": "/" + "Users/" + "jroe/project",
}


def _rules(text):
    return {f.rule for f in SS.scan_text(text, "blob", "x")}


@pytest.mark.parametrize("rule", sorted(FAKE))
def test_each_rule_finds_its_own_fake_value(rule):
    assert rule in _rules(f"some text before {FAKE[rule]} and after\n")


def test_ordinary_text_and_placeholders_are_not_flagged():
    text = ("The Secretary shall publish a notice. tokenize='porter unicode61'. "
            'SEC_USER_AGENT="Your Name your.email' + '@example.com". '
            "id-token: write. Slovakia,SVK,703. /" + "Users/you/project and /" + "home/runner/work. "
            "password = input()\n")
    assert SS.scan_text(text, "blob", "x") == []


def test_masking_keeps_the_value_out_of_the_output():
    key = FAKE["aws-access-key-id"]
    shown = SS.mask(key, "aws-access-key-id")
    assert shown == key[:4] + "..." + key[-4:] + " (20 chars)"
    assert key not in shown
    assert SS.mask(FAKE["email-address"], "email-address") == "jan...@" + "mail.test.org"


def test_sensitive_and_generated_file_names():
    flagged = {p: {f.rule for f in SS.scan_name(p, "history-path")}
               for p in [".env", "config/.env.production", "deploy/server.pem", "home/id_rsa", ".jobmax_pr.json",
                         "pkg.egg-info/PKG-INFO", "data/warehouse.duckdb", "src/tariffstudy/env.py", "README.md"]}
    assert flagged[".env"] == flagged["config/.env.production"] == {"sensitive-file-name"}
    assert flagged["deploy/server.pem"] == flagged["home/id_rsa"] == flagged[".jobmax_pr.json"] == {"sensitive-file-name"}
    assert flagged["pkg.egg-info/PKG-INFO"] == flagged["data/warehouse.duckdb"] == {"generated-file"}
    assert flagged["src/tariffstudy/env.py"] == flagged["README.md"] == set()


def _png(chunks):
    def chunk(kind, data):
        return len(data).to_bytes(4, "big") + kind + data + zlib.crc32(kind + data).to_bytes(4, "big")
    ihdr = (1).to_bytes(4, "big") * 2 + bytes([8, 0, 0, 0, 0])
    body = chunk(b"IHDR", ihdr) + b"".join(chunk(k, d) for k, d in chunks)
    return b"\x89PNG\r\n\x1a\n" + body + chunk(b"IDAT", zlib.compress(b"\0\0")) + chunk(b"IEND", b"")


def _gif(comment=None):
    # 1x1 GIF, 2-colour global table, a looping NETSCAPE block, optional comment, one image
    head = b"GIF89a" + (1).to_bytes(2, "little") * 2 + bytes([0x80, 0, 0]) + b"\0\0\0\xff\xff\xff"
    loop = b"\x21\xff\x0bNETSCAPE2.0\x03\x01\0\0\0"
    note = b"\x21\xfe" + bytes([len(comment)]) + comment + b"\0" if comment else b""
    image = b"\x2c" + b"\0\0\0\0" + (1).to_bytes(2, "little") * 2 + b"\0" + b"\x02\x02\x44\x01\0"
    return head + loop + note + image + b"\x3b"


def test_image_metadata_by_hand():
    assert SS.image_metadata(_png([])) == []
    assert SS.image_metadata(_png([(b"tEXt", b"Author\0Jane Roe"), (b"tIME", b"\x07\xea\x0c\x05\0\0\0")])) \
        == ["png tEXt", "png tIME"]
    assert SS.image_metadata(_gif()) == []
    assert SS.image_metadata(_gif(b"taken on jroe's laptop")) == ["gif comment"]
    # a comment-extension byte pair inside the compressed pixels is not a comment
    assert SS.image_metadata(_gif()[:-1].replace(b"\x44\x01", b"\x21\xfe") + b"\x3b") == []


def test_blob_text_reads_gzip_and_skips_images():
    assert SS.blob_text(gzip.compress(b"key " + FAKE["github-token"].encode())) == ("key " + FAKE["github-token"], "gzip")
    assert SS.blob_text(_png([])) == (None, "image")
    assert SS.blob_text(b"<html>\0" + FAKE["email-address"].encode())[1] == "text"


def _git(repo, *args, env=None):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True,
                   env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_SYSTEM": os.devnull, **(env or {})})


def test_a_small_repository_by_hand(tmp_path):
    """Five places a secret can hide after it seems gone: all are found, with where they were."""
    repo = tmp_path / "r"
    repo.mkdir()
    who = ["-c", "user.name=Jane Roe", "-c", "user.email=jane" + "@" + "roe.test"]
    _git(repo, "init", "-q", "-b", "main")
    # 1. a key committed and deleted in the next commit
    (repo / "settings.py").write_text(f'TOKEN = "{FAKE["github-token"]}"\n')
    _git(repo, "add", ".")
    _git(repo, *who, "commit", "-q", "-m", "add settings")
    (repo / "settings.py").unlink()
    # 2. a key in a gzip file, 3. a key in a commit message
    (repo / "data.txt.gz").write_bytes(gzip.compress(FAKE["aws-access-key-id"].encode()))
    _git(repo, "add", "-A")
    _git(repo, *who, "commit", "-q", "-m", "remove settings; was " + FAKE["slack-token"])
    # 4. a commit amended away: only the reflog still holds it
    (repo / "notes.md").write_text(FAKE["credentials-in-url"] + "\n")
    _git(repo, "add", ".")
    _git(repo, *who, "commit", "-q", "-m", "notes")
    (repo / "notes.md").write_text("nothing here\n")
    _git(repo, "add", ".")
    _git(repo, *who, "commit", "-q", "--amend", "-m", "notes")
    # 5. an untracked file that .gitignore does not hide
    (repo / "scratch.txt").write_text(FAKE["google-api-key"])

    r = SS.scan(repo)
    got = {(f.rule, f.where, f.path) for f in r["findings"]}
    assert ("github-token", "blob", "settings.py") in got
    assert ("secret-assignment", "blob", "settings.py") in got
    assert ("aws-access-key-id", "blob", "data.txt.gz") in got
    assert any(rule == "slack-token" and where == "commit-message" for rule, where, _ in got)
    assert ("credentials-in-url", "blob", "notes.md") in got
    assert ("google-api-key", "worktree", "scratch.txt") in got
    assert ("email-address", "identity", "author") in got and ("email-address", "identity", "committer") in got
    # 3 reachable commits plus the one amended away; the deleted file is not in the working tree
    assert r["stats"]["commits"] == 4 and r["stats"]["unreachable_commits"] == 1
    assert not any(f.where == "worktree" and f.path == "settings.py" for f in r["findings"])
    assert r["stats"]["blobs_gzip"] == 1
    # the Markdown summary never prints a value unmasked
    md = SS.summary_markdown(r)
    for value in FAKE.values():
        assert value not in md


@pytest.fixture(scope="module")
def this_repo():
    try:
        return SS.scan(paths.ROOT)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git history not available")


def test_no_credential_anywhere_in_this_repository_or_its_history(this_repo):
    secrets = [(f.rule, f.where, f.path, f.masked()) for f in this_repo["findings"] if f.category == "secret"]
    assert secrets == []
    assert this_repo["stats"]["blobs"] > 0 and this_repo["stats"]["commits"] >= 1


def test_personal_data_in_files_is_only_the_known_public_addresses(this_repo):
    """The only e-mail addresses in files are two published by organisations (World Bank WITS support,
    in two test fixtures; Whirlpool investor relations, in its 10-K) and the GitHub no-reply address named in
    docs/SECURITY_AUDIT.md, and no home directory appears.
    Commit identities are reported, not asserted: CI checks out a merge commit GitHub makes."""
    in_files = {f.value.rsplit("@", 1)[1] for f in this_repo["findings"]
                if f.rule == "email-address" and f.where in ("blob", "worktree")}
    # this page's own mention of the owner's GitHub no-reply address is the only other one
    assert in_files <= {"worldbank.org", "whirlpool.com", "users.noreply.github.com"}
    assert not [f for f in this_repo["findings"] if f.rule in ("home-directory-path", "image-metadata")]


def test_gitignore_keeps_credential_files_out():
    names = [".env", ".env.local", "server.pem", "deploy.key", "id_rsa", "id_ed25519", "credentials.json",
             ".jobmax_pr.json", ".netrc", "data/warehouse.duckdb", "data/raw/x.csv"]
    out = subprocess.run(["git", "check-ignore", "--no-index", *names], cwd=paths.ROOT,
                         capture_output=True, text=True).stdout.split()
    assert out == names


def test_ci_token_is_read_only_and_ci_runs_the_scan():
    ci = (paths.ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "\npermissions:\n  contents: read\n" in ci
    assert 'python scripts/security_scan.py >> "${GITHUB_STEP_SUMMARY:-/dev/stdout}"' in ci


def test_audit_document_names_the_method_and_the_limits():
    doc = (paths.ROOT / "docs" / "SECURITY_AUDIT.md").read_text()
    for needed in ("python scripts/security_scan.py", "git fsck --unreachable --no-reflogs",
                   "History was not rewritten", "Not done here"):
        assert needed in doc, needed
