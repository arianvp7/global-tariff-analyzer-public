from pathlib import Path

import pandas as pd
import pytest

from tariffstudy import wits

FIX = Path(__file__).parent / "fixtures"
MFN = FIX / "wits_us_mfn_2021.xml"            # six products copied from the real 2021 MFN response
CAN = FIX / "wits_us_pref_canada_2021.xml"    # the same products from the real Canada response


def _mfn():
    return wits.parse_response(MFN.read_bytes())


def test_parser_reads_hand_copied_mfn_response():
    skipped = []
    rows = {r["product"]: r for r in wits.parse_response(MFN.read_bytes(), skipped)}
    assert skipped == ["271000"]
    # 271000 (petroleum oils) has blank line counts in TRAINS and is skipped.
    assert sorted(rows) == ["010130", "020130", "610910", "640419", "950300"]
    shoes = rows["640419"]
    # Typed from the XML: 22 lines, 2 with specific duties, rates summing to 350,
    # so the product average is 350 / (22 - 2) = 17.5%.
    assert (shoes["lines"], shoes["na_lines"], shoes["sum_of_rates"]) == (22, 2, 350.0)
    assert shoes["rate"] == 17.5
    assert shoes["tariff_type"] == "MFN" and shoes["nomenclature"] == "H5"
    assert shoes["year"] == 2021 and shoes["partner"] == "000"
    assert rows["610910"]["rate"] == 16.5   # cotton T-shirts
    assert rows["950300"]["rate"] == 0.0    # toys: duty free under MFN
    assert rows["020130"]["rate"] == pytest.approx(54.4 / 5)  # 7 lines, 2 specific


def test_parser_checks_the_average_identity_and_handles_no_records():
    bad = MFN.read_text().replace('OBS_VALUE="16.5"', 'OBS_VALUE="15.5"')
    with pytest.raises(wits.WitsError, match="610910"):
        wits.parse_response(bad)
    assert wits.parse_response(b"") == []
    assert wits.parse_response("Not Found - NoRecordsFound") == []
    other = MFN.read_text().replace('REPORTER="840"', 'REPORTER="124"')
    with pytest.raises(wits.WitsError, match="reporter"):
        wits.parse_response(other)


def test_chapter_and_all_goods_averages_by_hand():
    table = wits.by_chapter(_mfn()).assign(partner_code=0, partner="World (MFN)", rate_type="MFN")
    rate = table.set_index("hs_chapter")["rate"]
    assert rate["01"] == pytest.approx(6.8, abs=1e-6)
    assert rate["02"] == pytest.approx(10.88, abs=1e-6)
    assert rate["64"] == 17.5 and rate["61"] == 16.5 and rate["95"] == 0.0
    total = wits.all_goods(table).iloc[0]
    # Simple mean of the five product rates: (6.8 + 10.88 + 16.5 + 17.5 + 0) / 5 = 10.336.
    # Weighting by tariff lines would give (6.8 + 54.4 + 16.5 + 350 + 0) / 28 = 15.275.
    assert total["rate"] == pytest.approx(10.336, abs=1e-6)
    assert total["av_products"] == 5 and total["lines"] == 32 and total["na_lines"] == 4


def test_canada_applied_rate_uses_preference_where_listed_and_mfn_elsewhere():
    mfn, can = _mfn(), wits.parse_response(CAN.read_bytes())
    assert {r["tariff_type"] for r in can} == {"PREF"} and len(can) == 4
    rows = {r["product"]: r for r in wits.applied(mfn, can)}
    assert rows["640419"]["tariff_type"] == "PREF" and rows["640419"]["rate"] == 0.0
    assert rows["950300"]["tariff_type"] == "MFN"   # no Canada row: MFN applies (0%)
    table = wits.by_chapter(list(rows.values()))
    assert (table["rate"] == 0).all()
    # Preferential lines typed from the XML: 1 + 7 + 1 + 22 = 31.
    assert table["pref_lines"].sum() == 31
    with pytest.raises(wits.WitsError, match="missing from the MFN"):
        wits.applied(mfn[:2], can)


def test_fetch_all_skips_partner_years_without_records(tmp_path):
    calls, pauses = [], []
    mfn, can = MFN.read_bytes(), CAN.read_bytes()

    def getter(url):
        calls.append(url)
        if "/partner/000/" in url:
            return mfn
        return can if "/partner/124/" in url else b""   # Mexico: 404, no records

    out = wits.fetch_all(getter=getter, sleep=pauses.append, pause=1.0, mfn_years=(2021,),
                         pref_years=(2021,), partners={124: "Canada", 484: "Mexico"})
    assert len(calls) == 3 and pauses == [1.0, 1.0]
    assert calls[0] == wits.query_url(2021) and "/partner/484/" in calls[2]
    assert list(out.columns) == wits.COLUMNS
    assert sorted(out["partner_code"].unique()) == [0, 124]
    path = wits.save(out, tmp_path, retrieved="2026-12-04")
    assert path.read_text().splitlines()[0].startswith("Extract of World Bank WITS")
    back = wits.load(tmp_path)
    assert back["hs_chapter"].tolist() == out["hs_chapter"].tolist()
    assert back["rate"].tolist() == pytest.approx(out["rate"].tolist())


def test_committed_extract_is_served_offline_and_consistent(tmp_path):
    def no_network(url):
        raise AssertionError(f"network used: {url}")

    manifest = tmp_path / "manifest.json"
    t = wits.load_or_fetch(getter=no_network, manifest=manifest)
    assert not manifest.exists()
    assert set(t["year"]) == set(wits.MFN_YEARS)
    assert t["hs_chapter"].str.fullmatch(r"\d{2}").all()
    assert not t.duplicated(["year", "partner_code", "hs_chapter"]).any()
    assert (t["rate"].dropna() >= 0).all()
    # The only chapter averaging above 100% is tobacco (24): its over-quota lines carry
    # the 350% rate of the US tariff-rate quota on tobacco.
    assert set(t.loc[t["rate"] > 100, "hs_chapter"]) == {"24"}
    # Every chapter rate is the stored sum over the stored product count.
    ok = t["av_products"] > 0
    assert (t.loc[ok, "sum_product_rates"] / t.loc[ok, "av_products"]
            - t.loc[ok, "rate"]).abs().max() < 1e-4
    # A preference can only lower the rate: where an FTA partner's chapter average covers
    # the same number of ad valorem products as MFN, it is never above MFN. (Where a
    # specific MFN duty becomes a free preference the product sets differ; 2021 chapter 99
    # for Canada is the one case where that puts the partner average above MFN.)
    mfn = t[t.partner_code == 0][["year", "hs_chapter", "rate", "av_products"]]
    fta = t[t.partner_code != 0].merge(mfn, on=["year", "hs_chapter"], suffixes=("", "_mfn"))
    same = fta[fta["av_products"] == fta["av_products_mfn"]].dropna(subset=["rate", "rate_mfn"])
    assert len(same) > 1500
    assert (same["rate"] <= same["rate_mfn"] + 1e-6).all()
