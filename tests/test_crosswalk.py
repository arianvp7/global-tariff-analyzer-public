import pandas as pd
import pytest

from tariffstudy import comtrade, crosswalk, extract


@pytest.fixture(scope="module")
def sic_map():
    return extract.load_sic_map()


@pytest.fixture(scope="module")
def table(sic_map):
    _, _, chapters = comtrade.load()
    return crosswalk.load(sic_map=sic_map, chapters=list(chapters["hs_chapter"]))


# Boundary cases checked by hand against Siccodes49.txt and the HS chapter
# headings. Several follow French's definitions rather than intuition: tyres
# sit in Autos, aluminium and copper in Steel Works Etc, cosmetics and soap in
# Consumer Goods, cocoa in Candy & Soda, animal feed in Agriculture, and most
# fabricated metal (structures, fasteners, tools) in Construction Materials.
@pytest.mark.parametrize(
    "chapter, expected",
    [
        ("72", {"Steel": 1.0}),                    # iron and steel, SIC 3312
        ("87", {"Autos": 1.0}),                    # vehicles and parts, SIC 3711-3714
        ("95", {"Toys": 1.0}),                     # toys, games, sporting goods, SIC 394
        ("30", {"Drugs": 1.0}),                    # pharmaceutical preparations, SIC 2834
        ("76", {"Steel": 1.0}),                    # aluminium rolling, SIC 3353
        ("74", {"Steel": 1.0}),                    # copper smelting, SIC 3331
        ("73", {"BldMt": 1.0}),                    # misc fabricated metal, SIC 3499, not FabPr
        ("82", {"BldMt": 1.0}),                    # hand tools and cutlery, SIC 342
        ("40", {"Autos": 0.5, "Rubbr": 0.5}),      # tyres SIC 3011 / other rubber SIC 306
        ("39", {"Chems": 0.5, "Rubbr": 0.5}),      # resins SIC 2821 / plastic products SIC 308
        ("84", {"Mach": 0.5, "Hardw": 0.5}),       # machinery / computers SIC 357
        ("85", {"ElcEq": 0.5, "Chips": 0.5}),      # motors SIC 3621 / chips, phones SIC 367, 366
        ("52", {"Agric": 0.5, "Txtls": 0.5}),      # raw cotton SIC 0131 / cotton fabric SIC 221
        ("12", {"Agric": 1.0}),                    # soybeans, SIC 0116
        ("17", {"Food": 1.0}),                     # sugar SIC 2061-2063, not Candy & Soda
        ("18", {"Soda": 1.0}),                     # chocolate and cocoa, SIC 2066
        ("22", {"Beer": 1.0}),                     # beer, wine, spirits, SIC 2082-2085
        ("23", {"Agric": 1.0}),                    # animal feed, SIC 2048
        ("33", {"Hshld": 1.0}),                    # cosmetics, SIC 2844
        ("61", {"Clths": 1.0}),                    # knitted apparel
        ("64", {"Clths": 1.0}),                    # footwear, SIC 314
        ("88", {"Aero": 1.0}),                     # aircraft, SIC 372
        ("86", {"Ships": 1.0}),                    # railway equipment, SIC 3743
        ("93", {"Guns": 1.0}),                     # small arms and ammunition, SIC 348
        ("27", {"Oil": 1.0}),                      # crude oil and refined products
        ("71", {"Gold": 0.5, "Hshld": 0.5}),       # gold / jewellery SIC 3911
    ],
)
def test_hand_checked_chapters(table, chapter, expected):
    assert crosswalk.industries_for(table, chapter) == expected


@pytest.mark.parametrize("chapter", ["66", "67", "97", "99"])
def test_chapters_no_industry_produces_are_unmapped(table, chapter):
    assert crosswalk.industries_for(table, chapter) == {}


def test_every_chapter_in_trade_data_is_listed(table):
    _, _, chapters = comtrade.load()
    assert set(table["hs_chapter"]) == set(chapters["hs_chapter"])
    assert len(set(table["hs_chapter"])) == 97


def _row(chapter, lo, hi, weight, industry):
    return {"hs_chapter": chapter, "sic_lo": lo, "sic_hi": hi, "weight": weight,
            "industry": industry, "note": ""}


def test_typed_industry_must_match_french_definitions(sic_map):
    # SIC 3011 (tyres) is Autos in French's file; typing Rubbr is caught.
    bad = pd.DataFrame([_row("40", 3010, 3011, 1.0, "Rubbr")])
    with pytest.raises(crosswalk.CrosswalkError, match="is Autos"):
        crosswalk.validate(bad, sic_map)


def test_range_spanning_two_industries_is_rejected(sic_map):
    # 3620-3629 includes 3622 (Chips) and 3623-3629 (ElcEq).
    bad = pd.DataFrame([_row("85", 3620, 3629, 1.0, "ElcEq")])
    with pytest.raises(crosswalk.CrosswalkError, match="not inside one French industry"):
        crosswalk.validate(bad, sic_map)


def test_split_weights_must_add_up_to_one(sic_map):
    bad = pd.DataFrame([_row("39", 2820, 2829, 0.5, "Chems"), _row("39", 3080, 3089, 0.4, "Rubbr")])
    with pytest.raises(crosswalk.CrosswalkError, match="add up to 0.9"):
        crosswalk.validate(bad, sic_map)


def test_missing_chapter_is_reported(sic_map):
    ok = pd.DataFrame([_row("72", 3310, 3317, 1.0, "Steel")])
    crosswalk.validate(ok, sic_map, chapters=["72"])
    with pytest.raises(crosswalk.CrosswalkError, match="chapter 95"):
        crosswalk.validate(ok, sic_map, chapters=["72", "95"])


def _toy_trade():
    return pd.DataFrame({
        "year": [2017] * 4,
        "flow": ["M"] * 4,
        "partner_code": [0] * 4,
        "hs_chapter": ["72", "84", "99", "95"],
        "value_usd": [100.0, 60.0, 30.0, 10.0],
    })


def test_coverage_and_allocation_by_hand(table):
    cov = crosswalk.coverage(_toy_trade(), table)
    assert len(cov) == 1
    c = cov[0]
    # 72, 84 and 95 are mapped: 170 of 200. 84 is split: 60 of 200.
    assert c.total_usd == 200
    assert c.mapped_share == pytest.approx(0.85)
    assert c.split_share == pytest.approx(0.30)
    assert c.unmapped == {"99": 30.0}
    alloc = crosswalk.allocate(_toy_trade(), table).set_index("industry")["value_usd"]
    assert alloc.to_dict() == {"Hardw": 30.0, "Mach": 30.0, "Steel": 100.0, "Toys": 10.0}
    assert alloc.sum() == pytest.approx(c.mapped_usd)


def test_chapter_missing_from_table_counts_as_unmapped(table):
    trade = _toy_trade()
    trade.loc[3, "hs_chapter"] = "98"
    c = crosswalk.coverage(trade, table)[0]
    assert c.mapped_share == pytest.approx(0.80)
    assert c.unmapped == {"98": 10.0, "99": 30.0}


def test_coverage_on_the_extract_matches_hand_sum(table):
    hs2, totals, _ = comtrade.load()
    cov = {(c.year, c.flow): c for c in crosswalk.coverage(hs2, table)}
    c = cov[(2017, "M")]
    # Values typed from data/extract: World total and the four unmapped chapters
    # (66 umbrellas, 67 feathers and wigs, 97 art, 99 not specified), 2017 imports.
    total = 2_405_276_626_657
    unmapped = 662_710_440 + 2_278_802_546 + 10_397_546_054 + 90_992_565_603
    assert c.total_usd == total
    assert c.mapped_usd == total - unmapped
    assert c.mapped_share == pytest.approx(0.956624, abs=1e-6)
    assert set(cov) == {(2017, "M"), (2017, "X"), (2024, "M"), (2024, "X")}
    for c in cov.values():
        assert 0.95 < c.mapped_share < 0.97
        assert "mapped to an industry" in c.line()


def test_build_prints_coverage(tmp_path, capsys):
    from tariffstudy import cli

    assert cli.main(["build", "--extract-only", "--out", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "HS-to-industry crosswalk coverage" in out
    assert "2017 US imports: 95.7% of USD 2,405.3 bn mapped to an industry" in out
    assert out.count("mapped to an industry") == 4
