import datetime as dt
from html.parser import HTMLParser

import pandas as pd
import pytest

from tariffstudy import comtrade, events, naturalearth, partner_page, partners


@pytest.fixture(scope="module")
def totals():
    return comtrade.load()[1]


@pytest.fixture(scope="module")
def view():
    return partner_page.build()


def test_every_partner_is_matched_or_listed_as_unmatched(totals):
    joined, spare = partners.join(totals, naturalearth.load())
    assert set(joined.partner_code) == set(totals.partner_code)   # no partner dropped
    assert joined.partner_code.is_unique
    assert set(joined.status) == {"matched", "matched via alias", "aggregate", "no polygon at 1:110m"}
    matched = joined[joined.status.str.startswith("matched")]
    assert (matched.map_iso != "").all() and (joined.loc[~joined.index.isin(matched.index), "map_iso"] == "").all()
    assert matched.map_iso.is_unique   # no polygon coloured by two partners
    assert joined.status.value_counts().to_dict() == {
        "matched": 170, "no polygon at 1:110m": 53, "aggregate": 1, "matched via alias": 1}
    by = joined.set_index("partner_iso")
    assert by.loc["S19", "map_iso"] == "TWN"            # Taiwan, reported as "Other Asia, nes"
    assert by.loc["FRA", "status"] == "matched"         # France has ISO_A3 -99 in Natural Earth
    assert by.loc["W00", "status"] == "aggregate"
    assert by.loc["SGP", "status"] == by.loc["HKG", "status"] == "no polygon at 1:110m"
    # the other direction: polygons nobody trades under, checked by hand
    assert list(spare.adm0_a3) == ["ATA", "CYN", "KOS", "PRI", "SOL", "USA"]


def test_join_lists_a_new_partner_code_instead_of_dropping_it():
    t = pd.DataFrame({"partner_code": [0, 156, 999], "partner_iso": ["W00", "CHN", "ZZZ"],
                      "partner": ["World", "China", "New"]})
    shapes = [{"ADM0_A3": "CHN", "ISO_A3_EH": "CHN", "NAME": "China"}]
    joined, spare = partners.join(t, shapes)
    assert joined.set_index("partner_iso").status.to_dict() == {
        "W00": "aggregate", "CHN": "matched", "ZZZ": "no polygon at 1:110m"}
    assert spare.empty


def test_scope_parsing_for_every_event():
    cov = {e.event_id: partners.parse_scope(e.scope) for e in events.load()}
    assert cov["E02"] == partners.Coverage(False, frozenset({156}))
    assert cov["E08"].named == {124, 156, 484}
    assert cov["E01"].all_partners and cov["E01"].covers(392)   # steel and aluminum hit every partner
    assert cov["E12"].covers(124) and not cov["E12"].covers(156)
    with pytest.raises(ValueError):
        partners.parse_scope("Narnia")
    with pytest.raises(ValueError):
        partners.parse_scope("autos")


def test_actions_per_partner(totals):
    a = partners.actions(events.load(), [156, 124, 392]).set_index("partner_code")
    assert a.loc[156, "named_actions"] == "E02;E03;E04;E05;E06;E07;E08"
    assert a.loc[156, "all_partner_actions"] == "E01;E09;E10;E11"   # E12 excludes China
    assert a.loc[124, "named_actions"] == "E08" and a.loc[124, "n_all_partner"] == 5
    assert a.loc[392, "n_named"] == 0


def test_comparison_table_by_hand(totals):
    t = partners.table(totals, events.load()).set_index("partner_iso")
    chn, vnm = t.loc["CHN"], t.loc["VNM"]
    # cells copied from data/raw/comtrade/comtrade_us_totals_by_partner.csv (not committed)
    assert chn.imports_2024 == 462_620_339_617 and chn.exports_2024 == 143_545_716_168
    assert chn.balance_2024 == 143_545_716_168 - 462_620_339_617
    assert chn.import_share_2017 == pytest.approx(525_764_714_470 / 2_405_276_626_657)
    assert chn.import_share_2024 == pytest.approx(462_620_339_617 / 3_356_812_501_330)
    assert (chn.import_share_2024 - chn.import_share_2017) * 100 == pytest.approx(-8.0773, abs=1e-4)
    assert vnm.import_change == pytest.approx(142_475_987_338 / 48_421_110_342 - 1)
    assert "W00" not in t.index and t.total_2024.is_monotonic_decreasing
    assert list(t.index[:3]) == ["MEX", "CAN", "CHN"]
    # all partners add up to the World row
    assert t.imports_2024.sum() == pytest.approx(3_356_812_501_330, rel=1e-12)


def test_equal_earth_by_hand():
    assert partners.equal_earth(0, 0) == (0.0, 0.0)
    # x at the antimeridian on the equator: pi / (sqrt(3)/2 * A1) = 2.70663
    assert partners.equal_earth(180, 0)[0] == pytest.approx(2.70663, abs=1e-5)
    # y at the pole: theta = pi/3, y = theta (A1 + A2 t^2 + t^6 (A3 + A4 t^2)) = 1.31736
    assert partners.equal_earth(0, 90)[1] == pytest.approx(1.31736, abs=1e-5)
    x, y = partners.equal_earth(-90, -45)
    assert x < 0 and y < 0 and partners.equal_earth(90, 45) == pytest.approx((-x, -y))


def test_bins():
    assert partner_page.bin_index(0.5e9, partner_page.TRADE_BINS) == 0
    assert partner_page.bin_index(1e9, partner_page.TRADE_BINS) == 1   # an edge goes up
    assert partner_page.bin_index(606e9, partner_page.TRADE_BINS) == 4
    assert partner_page.bin_index(-8.08, partner_page.SHARE_BINS) == 0
    assert partner_page.bin_index(0.0, partner_page.SHARE_BINS) == 2


class _Collector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.figures, self.paths, self.th, self.tagged, self.links = [], 0, 0, 0, []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.figures += [a] if tag == "figure" else []
        self.paths += tag == "path"
        self.th += tag == "th"
        self.tagged += tag == "th" and "data-tag" in a
        self.links += [a["href"]] if tag == "a" else []


def test_page_renders_with_tagged_maps(view, tmp_path):
    written = partner_page.write(tmp_path, view)
    assert [p.name for p in written] == ["partners.html", "partner_comparison.csv", "partner_map_join.csv"]
    text = (tmp_path / "partners.html").read_text()
    c = _Collector()
    c.feed(text)
    assert len(c.figures) == 2 and all(f["data-tag"] == "reported" and f["data-source"] for f in c.figures)
    assert c.paths > 2 * 170   # every matched partner drawn on both maps
    assert "21.9% in 2017 to\n13.8% in 2024" in text   # China's share of US imports
    assert "97.2% of US trade in 2017" in text and "97.5% in 2024" in text
    assert "E02.html" in c.links and "index.html" in c.links
    assert "Taiwan (Comtrade: Other Asia, nes)" in text
    join = pd.read_csv(tmp_path / "partner_map_join.csv", keep_default_na=False)
    assert len(join) == 225


def test_matched_share_is_trade_on_the_map(view):
    tab = view.table
    on = tab[tab.map_iso != ""]
    assert partner_page.matched_share(tab, 2024) == pytest.approx(on.total_2024.sum() / tab.total_2024.sum())
    assert 0.97 < partner_page.matched_share(tab, 2024) < 0.98
