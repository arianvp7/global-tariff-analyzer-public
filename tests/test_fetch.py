import io
import json
import zipfile

from tariffstudy import fetch


def _zip_bytes(name: str, text: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(name, text)
    return buf.getvalue()


def test_fetch_downloads_once_and_records_checksum(tmp_path):
    calls = []
    payload = _zip_bytes("hello.csv", "a,b\n1,2\n")

    def getter(url):
        calls.append(url)
        return payload

    src = fetch.Source("demo", "https://example.org/demo.zip", "demo.zip", "test licence", unzip=True)
    manifest = tmp_path / "manifest.json"
    raw = tmp_path / "raw"
    fetch.fetch(src, raw_dir=raw, getter=getter, manifest=manifest)
    fetch.fetch(src, raw_dir=raw, getter=getter, manifest=manifest)

    assert calls == ["https://example.org/demo.zip"]  # second call is served from cache
    assert (raw / "hello.csv").read_text() == "a,b\n1,2\n"
    entry = json.loads(manifest.read_text())["demo"]
    assert entry["url"] == src.url
    assert entry["licence"] == "test licence"
    assert entry["bytes"] == len(payload)
    assert len(entry["sha256"]) == 64
    assert fetch.verify(src, raw_dir=raw, manifest=manifest)


def test_verify_detects_changed_file(tmp_path):
    src = fetch.Source("demo", "https://example.org/x.txt", "x.txt", "l")
    manifest = tmp_path / "m.json"
    fetch.fetch(src, raw_dir=tmp_path, getter=lambda u: b"original", manifest=manifest)
    (tmp_path / "x.txt").write_bytes(b"tampered")
    assert not fetch.verify(src, raw_dir=tmp_path, manifest=manifest)


def test_sha256_of_known_bytes(tmp_path):
    p = tmp_path / "abc.txt"
    p.write_bytes(b"abc")
    # SHA-256("abc") from FIPS 180-2 appendix B.1
    assert fetch.sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_every_source_has_https_url_and_licence():
    for s in fetch.SOURCES.values():
        assert s.url.startswith("https://")
        assert s.licence


def test_http_get_outlasts_a_dns_failure_then_gives_up_after_six_attempts(monkeypatch):
    # The CI log of the pull request #88 merge: "[Errno 8] nodename nor servname provided" on one of the
    # UN Comtrade calls. Two failed lookups then a reply: the reply is returned after
    # waits of 2 and 4 seconds. Always failing: 6 attempts, waits 2+4+8+16+32 = 62 s.
    import urllib.error

    import pytest

    outcomes = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"ok"

    def urlopen(req, timeout):
        outcomes.append(req.full_url)
        if len(outcomes) <= fails:
            raise urllib.error.URLError(OSError(8, "nodename nor servname provided"))
        return Reply()

    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)

    waits = []
    fails = 2
    assert fetch.http_get("https://example.org/a", sleep=waits.append) == b"ok"
    assert len(outcomes) == 3
    assert waits == [2, 4]

    outcomes.clear()
    waits.clear()
    fails = 99
    with pytest.raises(RuntimeError, match="after 6 attempts"):
        fetch.http_get("https://example.org/a", sleep=waits.append)
    assert len(outcomes) == 6
    assert waits == [2, 4, 8, 16, 32]
    assert sum(waits) == 62


def _refusal(code, retry_after, body=b""):
    import email.message
    import io
    import urllib.error

    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = retry_after
    return urllib.error.HTTPError("https://example.org/a", code, "Quota Exceeded", headers, io.BytesIO(body))


def test_http_get_raises_a_long_quota_refusal_at_once_with_the_wait_asked_for(monkeypatch):
    # The reply the UN Comtrade preview API gave on 2026-12-10 once its call quota was used up:
    # HTTP 403 with "Retry-After: 1063" (17 min 43 s). Retrying every few seconds is refused too,
    # so http_get makes the one call and raises QuotaExceeded carrying the 1063 seconds.
    import pytest

    body = b'{ "statusCode": 403, "message": "Out of call volume quota. Quota will be replenished in 00:17:43." }'
    calls = []

    def urlopen(req, timeout):
        calls.append(req.full_url)
        raise _refusal(403, "1063", body)

    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    waits = []
    with pytest.raises(fetch.QuotaExceeded, match="Out of call volume quota") as info:
        fetch.http_get("https://example.org/a", sleep=waits.append)
    assert info.value.wait == 1063.0
    assert isinstance(info.value, RuntimeError)
    assert len(calls) == 1 and waits == []


def test_http_get_waits_out_a_short_retry_after_then_gets_the_reply(monkeypatch):
    # A 429 with "Retry-After: 5" then a reply: one wait of 5 s in place of the doubling wait of 2 s.
    calls = []

    class Reply:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"ok"

    def urlopen(req, timeout):
        calls.append(req.full_url)
        if len(calls) == 1:
            raise _refusal(429, "5")
        return Reply()

    monkeypatch.setattr(fetch.urllib.request, "urlopen", urlopen)
    waits = []
    assert fetch.http_get("https://example.org/a", sleep=waits.append) == b"ok"
    assert waits == [5.0]


def test_http_get_retries_a_403_without_retry_after_as_before(monkeypatch):
    # No Retry-After: the usual 6 attempts and 2+4+8+16+32 = 62 s of waits, then RuntimeError.
    import pytest

    monkeypatch.setattr(fetch.urllib.request, "urlopen", lambda req, timeout: (_ for _ in ()).throw(_refusal(403, None)))
    waits = []
    with pytest.raises(RuntimeError, match="after 6 attempts") as info:
        fetch.http_get("https://example.org/a", sleep=waits.append)
    assert not isinstance(info.value, fetch.QuotaExceeded)
    assert waits == [2, 4, 8, 16, 32]


def test_retry_after_reads_seconds_and_http_dates():
    import datetime as dt

    now = dt.datetime(2026, 12, 10, 2, 42, 16, tzinfo=dt.timezone.utc)
    assert fetch.retry_after_seconds("1063", now) == 1063.0
    # 02:42:16 to 03:00:00 is 17 min 44 s = 1064 s
    assert fetch.retry_after_seconds("Thu, 10 Dec 2026 03:00:00 GMT", now) == 1064.0
    assert fetch.retry_after_seconds("Thu, 10 Dec 2026 02:00:00 GMT", now) == 0.0
    assert fetch.retry_after_seconds(None, now) is None
    assert fetch.retry_after_seconds("soon", now) is None
