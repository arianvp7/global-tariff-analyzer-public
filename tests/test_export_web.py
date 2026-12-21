"""scripts/export_web.py: licence profiles, labelling, and numbers equal to the reused pipeline."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tariffstudy import comtrade, pipeline

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "data"
pytestmark = pytest.mark.skipif(not comtrade.available(), reason="needs the UN Comtrade download (data/raw/comtrade)")


def export(*args):
    subprocess.run([sys.executable, str(ROOT / "scripts" / "export_web.py"), *args], check=True, cwd=ROOT,
                   capture_output=True, text=True)
    return json.loads((OUT / "manifest.json").read_text())


def load(name):
    return json.loads((OUT / f"{name}.json").read_text())


@pytest.fixture(scope="module")
def public():
    return export("--profile", "public")


@pytest.fixture(scope="module")
def full(public):  # runs after `public`, leaves the full build in web/data for the JS tests
    return export("--profile", "full")


def test_public_profile_has_only_public_domain_or_open_sources(public):
    assert public["profile"] == "public"
    assert {d["licence"] for d in public["datasets"].values()} <= {"public-domain", "open"}
    for name in ("industry_cars", "tariff_rates_by_chapter", "tariff_rates_by_year", "scenario_exposure",
                 "scenario_sensitivity", "partner_import_shares", "spread", "group_paths"):
        assert name not in public["datasets"] and name in public["withheld"], name


def test_public_profile_uses_the_licence_confirmed_replacements(public):
    """The dollar index comes from the Federal Reserve Board (public domain), not FRED; tariff rates from WDI (CC BY)."""
    d = public["datasets"]
    assert d["dollar_index"]["licence"] == "public-domain" and "federalreserve.gov" in d["dollar_index"]["source_url"]
    assert d["dollar_moves"]["licence"] == "public-domain"
    assert d["wdi_tariff_rates"]["licence"] == "open" and "worldbank.org" in d["wdi_tariff_rates"]["source_url"]
    assert not any("fred.stlouisfed.org" in m["source_url"] or "wits.worldbank.org" in m["source_url"]
                   or "ken.french" in m["source_url"] for m in d.values())


def test_full_profile_labels_every_dataset(full):
    assert full["profile"] == "full"
    for name, m in full["datasets"].items():
        assert m["kind"] in {"observed", "estimate", "scenario-input"}, name
        assert m["licence"] in {"public-domain", "open", "unclear", "no-redistribution"}, name
        assert m["source_url"].startswith("https://"), name
        if m["licence"] == "no-redistribution":
            assert m["derived"] is True, f"{name}: only statistics derived from no-redistribution sources"


def test_no_raw_comtrade_or_yahoo_values_in_any_file(full):
    for f in OUT.iterdir():
        text = f.read_text()
        assert '"value_usd"' not in text, f.name
        assert '"adjclose"' not in text and '"close":' not in text, f.name


def test_industry_cars_equal_the_pipeline(full):
    r = pipeline.run(with_spread=False)
    got = {(x["event_id"], x["industry"]): x["car"] for x in load("industry_cars")["data"]}
    assert len(got) == len(r.results)
    for row in r.results.itertuples():
        assert got[(row.event_id, row.industry)] == pytest.approx(row.car, abs=1e-6)


def test_events_have_official_sources(full):
    ev = load("events")["data"]
    assert len(ev) >= 10
    for e in ev:
        assert e["date_source_url"].startswith("https://")
        assert all(d["url"].startswith("https://www.federalregister.gov/") for d in e["documents"])


def test_scenario_exposure_shares_are_ratios(full):
    rows = load("scenario_exposure")["data"]["rows"]
    assert rows and all(0 < x["share"] <= 1 + 1e-9 for x in rows)
    by = {}
    for x in rows:
        by[(x["partner_code"], x["industry"])] = by.get((x["partner_code"], x["industry"]), 0) + x["share"]
    assert max(by.values()) <= 1 + 1e-6, "a partner cannot supply more than all of an industry's imports"


def test_world_map_is_geojson(full):
    g = json.loads((OUT / "world.geojson").read_text())
    assert g["type"] == "FeatureCollection" and len(g["features"]) > 150
    assert all(f["geometry"]["type"] == "MultiPolygon" for f in g["features"])
