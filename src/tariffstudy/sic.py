"""SIC code to Fama-French 49-industry mapping, read from French's Siccodes49.txt.

Each industry lists inclusive four-digit SIC ranges. sic_to_industry() returns
the short industry name (for example "Steel") or None when the code is not
listed. Unlisted codes are not forced into "Other": French's own "Other"
industry is a short explicit list, and the report marks unmapped companies as
unmapped rather than guessing.
"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from pathlib import Path

_INDUSTRY = re.compile(r"^\s*(\d{1,2})\s+(\S+)\s+(.+?)\s*$")
_RANGE = re.compile(r"^\s+(\d{4})-(\d{4})\s*(.*?)\s*$")


@dataclass(frozen=True)
class Industry:
    number: int
    short: str
    name: str


@dataclass(frozen=True)
class SicRange:
    lo: int
    hi: int
    industry: Industry
    label: str


class SicMap:
    def __init__(self, ranges: list[SicRange]):
        self.ranges = sorted(ranges, key=lambda r: (r.lo, r.hi))
        for a, b in zip(self.ranges, self.ranges[1:]):
            if b.lo <= a.hi:
                raise ValueError(
                    f"overlapping SIC ranges {a.lo}-{a.hi} ({a.industry.short}) "
                    f"and {b.lo}-{b.hi} ({b.industry.short})"
                )
        self._los = [r.lo for r in self.ranges]

    @property
    def industries(self) -> list[Industry]:
        seen = {r.industry.number: r.industry for r in self.ranges}
        return [seen[k] for k in sorted(seen)]

    def lookup(self, sic: int) -> SicRange | None:
        i = bisect.bisect_right(self._los, sic) - 1
        if i >= 0 and self.ranges[i].lo <= sic <= self.ranges[i].hi:
            return self.ranges[i]
        return None

    def sic_to_industry(self, sic: int | str | None) -> str | None:
        if sic is None or str(sic).strip() == "":
            return None
        hit = self.lookup(int(sic))
        return hit.industry.short if hit else None


def parse_siccodes(text: str) -> SicMap:
    ranges: list[SicRange] = []
    current: Industry | None = None
    for line in text.replace("\r\n", "\n").split("\n"):
        m = _RANGE.match(line)
        if m and current is not None:
            ranges.append(SicRange(int(m.group(1)), int(m.group(2)), current, m.group(3)))
            continue
        m = _INDUSTRY.match(line)
        if m:
            current = Industry(int(m.group(1)), m.group(2), m.group(3))
    if not ranges:
        raise ValueError("no SIC ranges found")
    return SicMap(ranges)


def load(path: Path) -> SicMap:
    return parse_siccodes(Path(path).read_text(encoding="utf-8"))
