"""Trade-partner view: US trade per partner, the tariff actions covering it, and the map join.

Three pieces, all built from reported data (nothing here is estimated):

* `join` matches every partner in the UN Comtrade totals file to a Natural
  Earth country polygon. Comtrade and Natural Earth both use ISO 3166 alpha-3
  codes, with three known differences handled by hand (see ALIASES and
  AGGREGATES). Every partner ends up either matched or in the unmatched list
  with a reason, and every polygon without a partner is listed too.
* `actions` reads the `scope` column of data/events.csv and decides which
  partners each action covers: named countries, "all partners" or "all
  partners except X". Product words in the scope (steel and aluminum, autos)
  limit what goods are hit, not which partners.
* `table` puts US imports, exports and the trade balance with each partner for
  2017 and 2024 side by side, with each partner's share of US imports and the
  actions that name it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import pandas as pd

from .events import Event

YEARS = (2017, 2024)

# Comtrade partner ISO code -> Natural Earth ISO_A3_EH, where the two differ.
# Comtrade reports Taiwan as "Other Asia, nes" (partner 490, code S19), the UN
# convention; the US import and export figures under it are Taiwan's.
ALIASES = {"S19": "TWN"}
# Comtrade rows that are not one territory and so have no polygon.
AGGREGATES = {"W00": "World total, not a country"}

# Country names as they appear in the events.csv scope column -> Comtrade partner code.
SCOPE_NAMES = {"China": 156, "Canada": 124, "Mexico": 484}
# Scope words that limit the goods covered, not the partners.
PRODUCT_SCOPES = {"steel and aluminum", "autos"}


@dataclass(frozen=True)
class Coverage:
    """Which partners an action covers: everyone (minus `excluded`) or only `named`."""
    all_partners: bool
    named: frozenset[int] = frozenset()
    excluded: frozenset[int] = frozenset()

    def covers(self, code: int) -> bool:
        if self.all_partners:
            return code not in self.excluded
        return code in self.named


def parse_scope(scope: str) -> Coverage:
    """Read one events.csv scope string, e.g. "steel and aluminum; all partners"."""
    named, excluded, everyone = set(), set(), False
    for part in (p.strip() for p in scope.split(";")):
        if not part or part in PRODUCT_SCOPES:
            continue
        if part == "all partners":
            everyone = True
        elif part.startswith("all partners except "):
            everyone = True
            for name in part[len("all partners except "):].split(" and "):
                if name.strip() not in SCOPE_NAMES:
                    raise ValueError(f"unknown country {name!r} in scope {scope!r}")
                excluded.add(SCOPE_NAMES[name.strip()])
        elif part in SCOPE_NAMES:
            named.add(SCOPE_NAMES[part])
        else:
            raise ValueError(f"cannot read scope part {part!r} in {scope!r}")
    if everyone and named:
        raise ValueError(f"scope {scope!r} names countries and all partners")
    if not everyone and not named:
        raise ValueError(f"scope {scope!r} covers no partner")
    return Coverage(everyone, frozenset(named), frozenset(excluded))


def actions(evs: list[Event], codes: list[int]) -> pd.DataFrame:
    """Per partner: the actions that name it, and the all-partner actions that cover it."""
    cov = [(e.event_id, parse_scope(e.scope)) for e in evs]
    rows = []
    for code in codes:
        named = [eid for eid, c in cov if not c.all_partners and c.covers(code)]
        broad = [eid for eid, c in cov if c.all_partners and c.covers(code)]
        rows.append({"partner_code": code, "named_actions": ";".join(named), "n_named": len(named),
                     "all_partner_actions": ";".join(broad), "n_all_partner": len(broad)})
    return pd.DataFrame(rows)


def join(totals: pd.DataFrame, countries: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Match Comtrade partners to Natural Earth polygons.

    Returns (partners, shapes_without_partner). `partners` has one row per
    partner with `map_iso` (the polygon's ISO_A3_EH, empty when unmatched) and
    `status`: matched, matched via alias, aggregate, or no polygon at 1:110m.
    """
    keys = {c["ISO_A3_EH"]: c for c in countries if c["ISO_A3_EH"] != "-99"}
    p = (totals[["partner_code", "partner_iso", "partner"]].drop_duplicates("partner_code")
         .sort_values("partner_code").reset_index(drop=True))
    if p["partner_iso"].duplicated().any():
        raise ValueError("a partner ISO code appears under two partner codes")
    iso, status = [], []
    for code in p["partner_iso"]:
        if code in AGGREGATES:
            iso.append("")
            status.append("aggregate")
        elif code in keys:
            iso.append(code)
            status.append("matched")
        elif ALIASES.get(code) in keys:
            iso.append(ALIASES[code])
            status.append("matched via alias")
        else:
            iso.append("")
            status.append("no polygon at 1:110m")
    p["map_iso"], p["status"] = iso, status
    used = set(p["map_iso"])
    spare = pd.DataFrame([{"adm0_a3": c["ADM0_A3"], "iso_a3_eh": c["ISO_A3_EH"], "name": c["NAME"]}
                          for c in countries if c["ISO_A3_EH"] not in used],
                         columns=["adm0_a3", "iso_a3_eh", "name"])
    return p, spare.sort_values("adm0_a3").reset_index(drop=True)


def table(totals: pd.DataFrame, evs: list[Event], years: tuple[int, int] = YEARS) -> pd.DataFrame:
    """US imports, exports and balance per partner for both years, with import shares and actions."""
    y0, y1 = years
    t = totals[totals.year.isin(years)]
    wide = t.pivot_table(index="partner_code", columns=["flow", "year"], values="value_usd", aggfunc="sum")
    out = pd.DataFrame(index=wide.index)
    for flow, name in (("M", "imports"), ("X", "exports")):
        for y in years:
            out[f"{name}_{y}"] = wide.get((flow, y))
    world = out.loc[0]
    for y in years:
        out[f"total_{y}"] = out[f"imports_{y}"].fillna(0) + out[f"exports_{y}"].fillna(0)
        out[f"balance_{y}"] = out[f"exports_{y}"] - out[f"imports_{y}"]
        out[f"import_share_{y}"] = out[f"imports_{y}"] / world[f"imports_{y}"]
    out["import_change"] = out[f"imports_{y1}"] / out[f"imports_{y0}"] - 1
    out = out.drop(index=0).reset_index()
    names = totals.drop_duplicates("partner_code").set_index("partner_code")[["partner_iso", "partner"]]
    out = out.join(names, on="partner_code")
    out = out.merge(actions(evs, list(out["partner_code"])), on="partner_code")
    first = ["partner_code", "partner_iso", "partner"]
    return (out[first + [c for c in out.columns if c not in first]]
            .sort_values(f"total_{y1}", ascending=False).reset_index(drop=True))


# --- map projection ---------------------------------------------------------------------------

# Equal Earth (Savric, Patterson and Jenny 2018): an equal-area projection, so a
# country's area on the map is proportional to its real area and large
# high-latitude countries do not dominate the colours.
A1, A2, A3, A4 = 1.340264, -0.081106, 0.000893, 0.003796
M = math.sqrt(3) / 2


def equal_earth(lon: float, lat: float) -> tuple[float, float]:
    """Project degrees to Equal Earth plane units (x up to about 2.7066, y up to about 1.3174)."""
    lam, phi = math.radians(lon), math.radians(lat)
    th = math.asin(M * math.sin(phi))
    t2 = th * th
    t6 = t2 * t2 * t2
    x = lam * math.cos(th) / (M * (A1 + 3 * A2 * t2 + t6 * (7 * A3 + 9 * A4 * t2)))
    y = th * (A1 + A2 * t2 + t6 * (A3 + A4 * t2))
    return x, y
