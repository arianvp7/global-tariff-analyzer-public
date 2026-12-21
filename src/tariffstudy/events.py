"""Hand-reviewed table of tariff announcements and the trading-day calendar.

data/events.csv lists each announcement with the official document(s) behind
it and where the announcement date comes from:

* fr_signing_date    - the signing date the Federal Register records for a
                       presidential document;
* fr_publication_date - the Federal Register publication date, used when the
                       official notice appeared before any press release;
* ustr_press_release - the date printed on the USTR press release page.

Neither source states a time of day, so an announcement may have come after
the market closed. The event window therefore starts on day 0 and includes
day +1 by default, and to_trading_day() moves a date that is not a trading
day (weekend or market holiday) to the next trading day.

Two hand-set flags mark events to treat with care:

* anticipated - the action had been publicly signalled before the dated
                document, so part of the reaction may come before day 0;
* confounded  - other market-moving trade news (retaliation, a pause, a
                change for another partner) falls inside the default event
                window, days 0 to +1, so the CAR mixes two pieces of news.
                The free-text `confounds` column says what that news was; it
                also holds timing and anticipation notes that are not
                confounds, which is why the flag is a separate column.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import paths

DATE_SOURCES = {"fr_signing_date", "fr_publication_date", "ustr_press_release"}
DIRECTIONS = {"escalation", "de-escalation"}
FLAGS = {"yes", "no"}


@dataclass(frozen=True)
class Event:
    event_id: str
    announce_date: dt.date
    label: str
    direction: str
    scope: str
    fr_documents: tuple[str, ...]
    date_source: str
    date_source_url: str
    anticipated: bool
    confounds: str
    confounded: bool = False


def load(path: Path = paths.EVENTS_CSV) -> list[Event]:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    events = []
    for row in frame.to_dict("records"):
        if row["date_source"] not in DATE_SOURCES:
            raise ValueError(f"{row['event_id']}: unknown date_source {row['date_source']!r}")
        if row["direction"] not in DIRECTIONS:
            raise ValueError(f"{row['event_id']}: unknown direction {row['direction']!r}")
        for flag in ("anticipated", "confounded"):
            if row[flag] not in FLAGS:
                raise ValueError(f"{row['event_id']}: {flag} must be yes or no, not {row[flag]!r}")
        events.append(
            Event(
                event_id=row["event_id"],
                announce_date=dt.date.fromisoformat(row["announce_date"]),
                label=row["label"],
                direction=row["direction"],
                scope=row["scope"],
                fr_documents=tuple(d for d in row["fr_documents"].split(";") if d),
                date_source=row["date_source"],
                date_source_url=row["date_source_url"],
                anticipated=row["anticipated"] == "yes",
                confounds=row["confounds"],
                confounded=row["confounded"] == "yes",
            )
        )
    ids = [e.event_id for e in events]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate event_id")
    return events


def to_trading_day(day: dt.date | str | pd.Timestamp, calendar: pd.DatetimeIndex,
                   after_close: bool = False) -> pd.Timestamp:
    """First trading day on or after `day` (strictly after it if after_close).

    `calendar` is the sorted index of dates that have returns, so market
    holidays are handled without a holiday list: a date simply is not in it.
    """
    ts = pd.Timestamp(day)
    pos = calendar.searchsorted(ts, side="right" if after_close else "left")
    if pos >= len(calendar):
        raise ValueError(f"{ts.date()} is after the last trading day in the data")
    return calendar[pos]
