from pathlib import Path

import pandas as pd
import pytest

from tariffstudy import fred

FIXTURE = Path(__file__).parent / "fixtures" / "fred_dtwexbgs_excerpt.csv"  # rows copied from the real CSV


def test_parser_reads_hand_copied_csv_and_drops_blank_days():
    s = fred.parse_csv(FIXTURE.read_bytes())
    assert len(s) == 16  # 17 rows in the file, 2018-03-02 is blank
    assert pd.Timestamp("2018-03-02") not in set(s["date"])
    first = s.iloc[0]
    assert first["date"] == pd.Timestamp("2006-01-02") and first["value"] == 101.4155
    assert s.set_index("date").loc["2025-04-03", "value"] == 124.7316


def test_parser_reads_old_format_with_dots_and_rejects_wrong_series():
    old = "DATE,DTWEXBGS\n2018-03-01,108.5358\n2018-03-02,.\n2018-03-05,108.3614\n"
    s = fred.parse_csv(old)
    assert s["value"].tolist() == [108.5358, 108.3614]
    with pytest.raises(fred.FredError):
        fred.parse_csv("observation_date,DTWEXAFEGS\n2018-03-01,1\n")
    with pytest.raises(fred.FredError, match="order"):
        fred.parse_csv("DATE,DTWEXBGS\n2018-03-05,1\n2018-03-01,2\n")


def test_event_move_by_hand():
    s = fred.parse_csv(FIXTURE.read_bytes())
    moves = fred.event_moves(s, {"E11": pd.Timestamp("2025-04-02"),
                                 "E01": pd.Timestamp("2018-03-09")}).set_index("event_id")
    # E11: day 0 is 2025-04-02 (order signed that afternoon). Start is the day -1 value
    # on 04-01, 126.4338; end is the day +1 value on 04-03, 124.7316:
    # 124.7316 / 126.4338 - 1 = -1.3463%, the dollar fell.
    e11 = moves.loc["E11"]
    assert e11["start_date"] == pd.Timestamp("2025-04-01") and e11["end_date"] == pd.Timestamp("2025-04-03")
    assert e11["change"] == pytest.approx(124.7316 / 126.4338 - 1)
    assert round(e11["change"] * 100, 4) == -1.3463
    # E01: the excerpt ends on day 0 (2018-03-09), so there is no day +1 and no row.
    assert "E01" not in moves.index


def test_committed_extract_is_served_offline(tmp_path):
    def no_network(url):
        raise AssertionError(f"network used: {url}")

    manifest = tmp_path / "manifest.json"
    s = fred.load_or_fetch(getter=no_network, manifest=manifest)
    assert not manifest.exists()
    assert s["date"].iloc[0] == pd.Timestamp("2006-01-02")
    assert s["date"].is_monotonic_increasing and s["value"].notna().all()
    # Same values as the hand-copied rows.
    ref = fred.parse_csv(FIXTURE.read_bytes()).set_index("date")["value"]
    assert s.set_index("date")["value"].reindex(ref.index).tolist() == ref.tolist()
