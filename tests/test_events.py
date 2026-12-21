import datetime as dt

import pandas as pd
import pytest

from tariffstudy import events

# NYSE trading days around two real cases: the weekend of 2025-02-01 and the
# Independence Day holiday on Wednesday 2018-07-04.
CAL = pd.DatetimeIndex(
    [
        "2018-07-02", "2018-07-03", "2018-07-05", "2018-07-06",
        "2025-01-30", "2025-01-31", "2025-02-03", "2025-02-04",
    ]
)


def test_trading_day_stays_put():
    assert events.to_trading_day("2025-01-31", CAL) == pd.Timestamp("2025-01-31")


def test_saturday_rolls_to_monday():
    assert events.to_trading_day(dt.date(2025, 2, 1), CAL) == pd.Timestamp("2025-02-03")


def test_holiday_rolls_to_next_trading_day():
    assert events.to_trading_day("2018-07-04", CAL) == pd.Timestamp("2018-07-05")


def test_after_close_moves_to_next_trading_day():
    assert events.to_trading_day("2018-07-03", CAL, after_close=True) == pd.Timestamp("2018-07-05")
    # after the close on a Friday -> Monday
    assert events.to_trading_day("2025-01-31", CAL, after_close=True) == pd.Timestamp("2025-02-03")


def test_after_close_on_weekend_is_still_next_trading_day():
    assert events.to_trading_day("2025-02-01", CAL, after_close=True) == pd.Timestamp("2025-02-03")


def test_date_beyond_data_raises():
    with pytest.raises(ValueError):
        events.to_trading_day("2025-02-05", CAL)


def test_event_table_loads_and_is_well_formed():
    evs = events.load()
    assert len(evs) >= 10
    for e in evs:
        assert e.fr_documents, e.event_id
        assert e.date_source_url.startswith("https://")
        if e.date_source.startswith("fr_"):
            assert "federalregister.gov" in e.date_source_url
        else:
            assert e.date_source_url.startswith("https://ustr.gov/")


def test_bad_direction_rejected(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text(
        "event_id,announce_date,label,direction,scope,fr_documents,date_source,"
        "date_source_url,anticipated,confounds,confounded\n"
        "X,2018-01-01,x,sideways,x,1,fr_signing_date,https://x,no,,no\n"
    )
    with pytest.raises(ValueError, match="direction"):
        events.load(p)


def test_bad_flag_rejected(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text(
        "event_id,announce_date,label,direction,scope,fr_documents,date_source,"
        "date_source_url,anticipated,confounds,confounded\n"
        "X,2018-01-01,x,escalation,x,1,fr_signing_date,https://x,no,,maybe\n"
    )
    with pytest.raises(ValueError, match="confounded"):
        events.load(p)


def test_confounded_flags_match_the_hand_review():
    """Confounded = other trade news on day 0 or +1 (see the confounds notes).

    E02: China's retaliation lists on 2018-04-04 (day +1). E08: day 0 is
    Monday 2025-02-03, the day the Mexico and Canada pauses were announced.
    E12: the same order that paused most rates raised the China rate. E11's
    China retaliation on 2025-04-04 is day +2, outside the default window.
    """
    evs = {e.event_id: e for e in events.load()}
    assert {k for k, e in evs.items() if e.confounded} == {"E02", "E08", "E12"}
    assert {k for k, e in evs.items() if e.anticipated} == {"E01", "E03", "E05", "E06", "E09"}
    for e in evs.values():
        if e.confounded:
            assert e.confounds, e.event_id
