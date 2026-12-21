import pytest

from tariffstudy import sic

# Lines copied from Siccodes49.txt (Kenneth R. French Data Library), trimmed to
# the industries needed for the boundary cases below.
EXCERPT = """ 1 Agric  Agriculture
          0100-0199 Agricultural production - crops
          2048-2048 Prepared feeds for animals

 2 Food   Food Products
          2040-2046 Flour and other grain mill products
          2060-2063 Sugar and confectionery products

 3 Soda   Candy & Soda
          2064-2068 Candy and other confectionery

 9 Hshld  Consumer Goods
          2047-2047 Dog and cat food

19 Steel  Steel Works Etc
          3300-3300 Primary metal industries
          3310-3317 Blast furnaces & steel works
          3370-3379 Steel works etc

23 Autos  Automobiles and Trucks
          3710-3710 Motor vehicles and motor vehicle equipment
          3711-3711 Motor vehicles & passenger car bodies
"""


@pytest.fixture(scope="module")
def m():
    return sic.parse_siccodes(EXCERPT)


@pytest.mark.parametrize(
    "code, expected",
    [
        (100, "Agric"),     # lower edge of a range
        (199, "Agric"),     # upper edge
        (2046, "Food"),     # last flour code
        (2047, "Hshld"),    # pet food sits in Consumer Goods, not Food
        (2048, "Agric"),    # animal feed sits in Agriculture
        (2063, "Food"),
        (2064, "Soda"),     # confectionery starts the Candy & Soda range
        (3300, "Steel"),
        (3317, "Steel"),
        (3711, "Autos"),
    ],
)
def test_boundaries(m, code, expected):
    assert m.sic_to_industry(code) == expected


@pytest.mark.parametrize("code", [99, 200, 3301, 3318, 3369, 3380, 9999])
def test_codes_between_ranges_are_unmapped(m, code):
    assert m.sic_to_industry(code) is None


def test_string_and_missing_input(m):
    assert m.sic_to_industry("3312") == "Steel"
    assert m.sic_to_industry("") is None
    assert m.sic_to_industry(None) is None


def test_industry_list_in_number_order(m):
    assert [i.short for i in m.industries] == ["Agric", "Food", "Soda", "Hshld", "Steel", "Autos"]


def test_overlapping_ranges_rejected():
    bad = " 1 A  a\n          0100-0199 x\n 2 B  b\n          0150-0250 y\n"
    with pytest.raises(ValueError, match="overlapping"):
        sic.parse_siccodes(bad)
