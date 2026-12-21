import copy
import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest

from tariffstudy import comtrade, paths

# Synthetic: the layout of a real preview response with invented values (Comtrade data may not be committed).
FIXTURE = Path(__file__).parent / "fixtures" / "comtrade_preview_synthetic.json"
needs_data = pytest.mark.skipif(not comtrade.available(), reason=comtrade.MISSING)


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text())


def test_parser_reads_a_response_in_the_api_layout():
    rows = comtrade.parse_response(FIXTURE.read_bytes())
    assert [r["cmd_code"] for r in rows] == ["49", "61", "95"]
    last = rows[2]
    # Values typed from the synthetic JSON.
    assert last["year"] == 2017
    assert last["flow"] == "M"
    assert last["partner_code"] == 156
    assert last["partner_iso"] == "CHN"
    assert last["classification"] == "H5"
    assert last["value_usd"] == 3_333_000_000
    assert rows[1]["value_usd"] == 2_222_000_000
    assert rows[0]["value_usd"] == 1_111_000_000


def test_data_is_local_only_and_missing_data_says_how_to_get_it(tmp_path):
    assert comtrade.DIR.is_relative_to(paths.RAW)
    for name in (comtrade.HS2_FILE, comtrade.TOTALS_FILE, comtrade.CHAPTERS_FILE):
        assert not (paths.EXTRACT / name).exists()
    assert not comtrade.available(tmp_path)
    with pytest.raises(comtrade.ComtradeError, match="fetch --no-french --comtrade"):
        comtrade.load(tmp_path)


def test_parser_drops_breakdown_rows_and_rejects_errors():
    doc = _fixture()
    extra = copy.deepcopy(doc["data"][0])
    extra["motCode"] = 2100  # a transport-mode breakdown, not the total
    doc["data"].append(extra)
    assert len(comtrade.parse_response(json.dumps(doc))) == 3

    doc = _fixture()
    doc["error"] = "Too many requests"
    with pytest.raises(comtrade.ComtradeError, match="Too many requests"):
        comtrade.parse_response(json.dumps(doc))


def test_parser_rejects_response_at_row_limit():
    doc = _fixture()
    doc["data"] = [dict(doc["data"][0], cmdCode=f"{i:03d}") for i in range(comtrade.ROW_LIMIT)]
    doc["count"] = comtrade.ROW_LIMIT
    with pytest.raises(comtrade.ComtradeError, match="row"):
        comtrade.parse_response(json.dumps(doc))


def test_query_url_selects_totals_and_partner():
    url = comtrade.query_url(2024, "X", "AG2", 124)
    q = parse_qs(urlparse(url).query)
    assert url.startswith(comtrade.API + "?")
    assert q["reporterCode"] == ["842"] and q["period"] == ["2024"] and q["flowCode"] == ["X"]
    assert q["cmdCode"] == ["AG2"] and q["partnerCode"] == ["124"]
    assert q["customsCode"] == ["C00"] and q["motCode"] == ["0"] and q["partner2Code"] == ["0"]
    assert "partnerCode" not in parse_qs(urlparse(comtrade.query_url(2017, "M", "TOTAL")).query)
    with pytest.raises(ValueError):
        comtrade.query_url(2017, "imports", "AG2")


def test_fetch_all_pauses_between_calls_and_stays_under_row_limit():
    calls, pauses = [], []

    def getter(url):
        calls.append(url)
        q = parse_qs(urlparse(url).query)
        doc = _fixture()
        for r in doc["data"]:
            r["refYear"] = int(q["period"][0])
            r["flowCode"] = q["flowCode"][0]
            r["partnerCode"] = int(q.get("partnerCode", ["156"])[0])
            if q["cmdCode"] == ["TOTAL"]:
                r["cmdCode"] = "TOTAL"
        if q["cmdCode"] == ["TOTAL"]:
            doc["data"] = doc["data"][:1]
        return json.dumps(doc).encode()

    hs2, totals, chapters = comtrade.fetch_all(getter=getter, sleep=pauses.append, pause=2.0,
                                               years=(2017,), partners={0: "World", 156: "China"})
    # 1 year x 2 flows x (1 totals call + 2 partner calls) = 6 calls, 5 pauses
    assert len(calls) == 6
    assert pauses == [2.0] * 5
    assert len(hs2) == 2 * 2 * 3
    assert list(chapters["hs_chapter"]) == ["49", "61", "95"]
    assert set(totals["flow"]) == {"M", "X"}


@needs_data
def test_fetch_runs_offline_from_the_local_download(tmp_path):
    def no_network(url):
        raise AssertionError(f"network used: {url}")

    manifest = tmp_path / "manifest.json"
    hs2, totals, chapters = comtrade.load_or_fetch(getter=no_network, manifest=manifest)
    assert not manifest.exists()  # nothing downloaded, nothing recorded
    assert set(hs2["year"]) == set(comtrade.YEARS) == set(totals["year"])
    assert set(hs2["partner_code"]) == set(comtrade.PARTNERS)
    assert hs2["hs_chapter"].str.fullmatch(r"\d{2}").all()
    assert len(chapters) == hs2["hs_chapter"].nunique()
    # Imports from China, 2017, chapter 95 (toys), CIF, as read off the API response on 2026-12-03.
    cell = hs2.query("year == 2017 and flow == 'M' and partner_code == 156 and hs_chapter == '95'")
    assert cell["value_usd"].tolist() == [26_723_812_652]


@needs_data
def test_extract_chapters_add_up_to_partner_totals():
    hs2, totals, _ = comtrade.load()
    keys = ["year", "flow", "partner_code"]
    summed = hs2.groupby(keys)["value_usd"].sum()
    reported = totals.set_index(keys)["value_usd"].reindex(summed.index)
    assert (summed - reported).abs().max() == 0
    # Partner totals add up to the World row.
    world = totals[totals.partner_code == 0].set_index(["year", "flow"])["value_usd"]
    rest = totals[totals.partner_code != 0].groupby(["year", "flow"])["value_usd"].sum()
    assert (world - rest).abs().max() == 0


@needs_data
def test_extract_has_one_row_per_cell():
    hs2, totals, _ = comtrade.load()
    assert not hs2.duplicated(["year", "flow", "partner_code", "hs_chapter"]).any()
    assert not totals.duplicated(["year", "flow", "partner_code"]).any()


def _reply(url):
    """The fixture answered as the API would answer `url` (one totals row, or the chapter rows)."""
    q = parse_qs(urlparse(url).query)
    doc = _fixture()
    for r in doc["data"]:
        r["refYear"] = int(q["period"][0])
        r["flowCode"] = q["flowCode"][0]
        r["partnerCode"] = int(q.get("partnerCode", ["156"])[0])
        if q["cmdCode"] == ["TOTAL"]:
            r["cmdCode"] = "TOTAL"
    if q["cmdCode"] == ["TOTAL"]:
        doc["data"] = doc["data"][:1]
    return json.dumps(doc).encode()


def test_fetch_resumes_at_the_failed_call_after_a_network_fault(tmp_path):
    # Hand-checked: 1 year x 2 flows x (1 totals call + 1 partner call) = 4 calls. The first run gets
    # calls 1 and 2, then the network fails on call 3. The second run must not repeat calls 1 and 2:
    # it reads them from data_dir/calls and asks only for calls 3 and 4, with one pause between them.
    asked = []

    def down_after_two(url):
        if len(asked) == 2:
            raise RuntimeError("failed to fetch: [Errno 8] nodename nor servname provided")
        asked.append(url)
        return _reply(url)

    calls_dir = tmp_path / "calls"
    kwargs = dict(sleep=lambda s: None, years=(2017,), partners={156: "China"}, calls_dir=calls_dir)
    with pytest.raises(RuntimeError):
        comtrade.fetch_all(getter=down_after_two, **kwargs)
    assert len(list(calls_dir.glob("*.json"))) == 2

    first_run = list(asked)
    asked.clear()
    pauses = []
    kwargs["sleep"] = pauses.append

    def up(url):
        asked.append(url)
        return _reply(url)

    hs2, totals, _ = comtrade.fetch_all(getter=up, pause=2.0, **kwargs)
    assert len(asked) == 2 and not set(asked) & set(first_run)
    assert pauses == [2.0]
    # Same frames as one uninterrupted run without kept responses.
    hs2_once, totals_once, _ = comtrade.fetch_all(getter=_reply, sleep=lambda s: None, years=(2017,),
                                                  partners={156: "China"})
    assert hs2.equals(hs2_once) and totals.equals(totals_once)


def _small_fetch_all(monkeypatch):
    """fetch_all limited to 1 year and 1 partner: 4 calls (2 flows x (totals + China))."""
    monkeypatch.setattr(comtrade, "fetch_all",
                        lambda getter, sleep, calls_dir, _f=comtrade.fetch_all:
                        _f(getter=getter, sleep=sleep, years=(2017,), partners={156: "China"},
                           calls_dir=calls_dir))


def test_load_or_fetch_clears_kept_responses_once_the_files_are_written(tmp_path, monkeypatch):
    _small_fetch_all(monkeypatch)

    data_dir = tmp_path / "comtrade"
    hs2, totals, _ = comtrade.load_or_fetch(data_dir=data_dir, getter=_reply, sleep=lambda s: None,
                                            manifest=tmp_path / "manifest.json")
    assert comtrade.available(data_dir)
    assert not (data_dir / "calls").exists()
    assert len(hs2) == 2 * 3 and len(totals) == 2


def test_load_or_fetch_outlasts_a_long_fault_by_resuming_then_gives_up(tmp_path, monkeypatch):
    _small_fetch_all(monkeypatch)
    # Call 3 fails twice (two rounds in which http_get gave up), then works. With 3 rounds 120 s
    # apart the download ends with every call made once, after two waits of 120 s.
    failures, asked, waits = [2], [], []

    def flaky(url):
        if len(asked) == 2 and failures[0]:
            failures[0] -= 1
            raise RuntimeError("failed to fetch after 6 attempts: [Errno 8] nodename nor servname provided")
        asked.append(url)
        return _reply(url)

    data_dir = tmp_path / "comtrade"
    hs2, totals, _ = comtrade.load_or_fetch(data_dir=data_dir, getter=flaky, sleep=waits.append,
                                            manifest=tmp_path / "manifest.json")
    assert len(asked) == len(set(asked)) == 4
    assert [w for w in waits if w == 120.0] == [120.0, 120.0]
    assert len(hs2) == 2 * 3 and len(totals) == 2

    # A fault that outlasts all 3 rounds fails the step, with the calls that worked kept.
    def down(url):
        raise RuntimeError("failed to fetch after 6 attempts: [Errno 8] nodename nor servname provided")

    waits.clear()
    with pytest.raises(RuntimeError, match="Errno 8"):
        comtrade.load_or_fetch(data_dir=tmp_path / "other", getter=down, sleep=waits.append,
                               manifest=tmp_path / "manifest.json")
    assert waits == [120.0, 120.0]


def test_load_or_fetch_does_not_retry_a_bad_response(tmp_path, monkeypatch):
    _small_fetch_all(monkeypatch)
    waits = []

    def error_reply(url):
        return json.dumps({"error": "invalid parameter", "data": []}).encode()

    with pytest.raises(comtrade.ComtradeError):
        comtrade.load_or_fetch(data_dir=tmp_path / "comtrade", getter=error_reply, sleep=waits.append,
                               manifest=tmp_path / "manifest.json")
    assert waits == []


def test_load_or_fetch_waits_out_the_call_quota_then_gives_up_past_the_limit(tmp_path, monkeypatch):
    _small_fetch_all(monkeypatch)
    from tariffstudy import fetch as fetchmod

    # Call 3 is refused once with the API's 1063-second Retry-After. The download waits
    # 1063 + 15 = 1078 s, resumes at call 3 without repeating calls 1 and 2, and uses no
    # network-fault round (no 120 s wait).
    refused, asked, waits = [1], [], []

    def quota_once(url):
        if len(asked) == 2 and refused[0]:
            refused[0] -= 1
            raise fetchmod.QuotaExceeded(url, 1063.0, "Out of call volume quota.")
        asked.append(url)
        return _reply(url)

    hs2, totals, _ = comtrade.load_or_fetch(data_dir=tmp_path / "comtrade", getter=quota_once,
                                            sleep=waits.append, manifest=tmp_path / "manifest.json")
    assert len(asked) == len(set(asked)) == 4
    assert [w for w in waits if w > comtrade.PAUSE_SECONDS] == [1078.0]
    assert len(hs2) == 2 * 3 and len(totals) == 2

    # Always refused for 1063 s, with a 3600 s limit: 1078 x 3 = 3234 s waited, a fourth wait
    # would make 4312 s > 3600 s, so the fourth refusal is raised.
    refusals, waits = [], []

    def quota_always(url):
        refusals.append(url)
        raise fetchmod.QuotaExceeded(url, 1063.0, "Out of call volume quota.")

    with pytest.raises(fetchmod.QuotaExceeded):
        comtrade.load_or_fetch(data_dir=tmp_path / "other", getter=quota_always, sleep=waits.append,
                               manifest=tmp_path / "manifest.json", quota_wait_limit=3600.0)
    assert waits == [1078.0, 1078.0, 1078.0] and len(refusals) == 4
    # The default limit, two hours, leaves room for six such waits (6 x 1078 = 6468 s).
    assert comtrade.QUOTA_WAIT_LIMIT_SECONDS == 7200.0


def test_call_list_is_the_44_calls():
    calls = comtrade.call_list()
    # 2 years x 2 flows, each with 1 all-partner totals call and 10 partner chapter calls
    assert len(calls) == 2 * 2 * (1 + 10) == 44
    assert [k for k, _ in calls].count("total") == 4
    first = parse_qs(urlparse(calls[0][1]).query)
    assert first["period"] == ["2017"] and first["flowCode"] == ["M"] and first["cmdCode"] == ["TOTAL"]
    assert "partnerCode" not in first
    last = parse_qs(urlparse(calls[-1][1]).query)
    assert last["period"] == ["2024"] and last["flowCode"] == ["X"] and last["partnerCode"] == ["826"]
    assert len({url for _, url in calls}) == 44


def test_cache_key_changes_only_when_the_download_would(monkeypatch):
    key = comtrade.cache_key()
    assert key.startswith("comtrade-") and len(key) == len("comtrade-") + 16
    # the retry timing is not part of the download's result
    monkeypatch.setattr(comtrade, "ROUND_WAIT_SECONDS", 1.0)
    monkeypatch.setattr(comtrade, "PAUSE_SECONDS", 0.0)
    assert comtrade.cache_key() == key
    # another year, one partner fewer, or a new file layout gives different files
    assert comtrade.cache_key(years=(2017, 2023)) != key
    assert comtrade.cache_key(partners={p: n for p, n in comtrade.PARTNERS.items() if p != 704}) != key
    monkeypatch.setattr(comtrade, "FILE_FORMAT", comtrade.FILE_FORMAT + 1)
    assert comtrade.cache_key() != key


def test_ci_downloads_once_and_the_test_jobs_only_restore():
    ci = (paths.ROOT / ".github" / "workflows" / "ci.yml").read_text()
    download = ci[ci.index("  comtrade:\n"):ci.index("  test:\n")]
    tests = ci[ci.index("  test:\n"):]
    assert 'python scripts/comtrade_cache_key.py >> "$GITHUB_OUTPUT"' in download
    assert "key: ${{ steps.key.outputs.key }}" in download and "actions/cache@v4" in download
    assert "python -m tariffstudy fetch --no-french --comtrade" in download
    assert "needs: comtrade" in tests and "actions/cache/restore@v4" in tests
    assert "key: ${{ needs.comtrade.outputs.key }}" in tests and "fail-on-cache-miss: true" in tests
    assert "tariffstudy fetch" not in tests and "hashFiles" not in ci
    # The quota waits (up to 2 hours) fit in the job's time limit, and a failed download keeps its
    # calls under a partial key that the next run restores but the test jobs never take.
    assert "timeout-minutes: 150" in download and 150 * 60 > comtrade.QUOTA_WAIT_LIMIT_SECONDS
    assert "restore-keys: ${{ steps.key.outputs.key }}-partial-" in download
    assert "actions/cache/save@v4" in download and "if: failure()" in download
    assert "restore-keys" not in tests
