import math

import pandas as pd

from tariffstudy import french

# A trimmed copy of the real file layout: notes, a value-weighted block, a
# blank gap, an equal-weighted block and a copyright footer. The numbers are
# hand-typed for the test.
INDUSTRY_SAMPLE = """This file was created using the 202609 CRSP database.
It contains value- and equal-weighted returns for 49 industry portfolios.

Missing data are indicated by -99.99 or -999.


  Average Value Weighted Returns -- Daily
,Agric,Food,Steel
20180301,   0.56,  -0.07, -99.99
20180302,   1.25,   -999,   2.00


  Average Equal Weighted Returns -- Daily
,Agric,Food,Steel
20180301,   0.10,   0.20,   0.30
20180302,  -0.50,   0.00,  -1.00

Copyright 2026 Eugene F. Fama and Kenneth R. French
"""

FACTOR_SAMPLE = """This file was created by using the 202609 CRSP database.
The Tbill return is the simple daily rate ...

,Mkt-RF,SMB,HML,RF
20180301,   -1.20,    0.30,   -0.10,    0.01
20180302,    0.55,   -0.20,    0.00,    0.01

Copyright 2026 Eugene F. Fama and Kenneth R. French
"""


def test_two_blocks_are_kept_separate():
    blocks = french.parse_blocks(INDUSTRY_SAMPLE)
    assert set(blocks) == {french.VALUE_WEIGHTED, french.EQUAL_WEIGHTED}
    vw = blocks[french.VALUE_WEIGHTED]
    ew = blocks[french.EQUAL_WEIGHTED]
    assert list(vw.columns) == ["Agric", "Food", "Steel"]
    assert vw.loc["2018-03-02", "Agric"] == 0.0125
    assert ew.loc["2018-03-02", "Steel"] == -0.01


def test_missing_value_codes_become_nan():
    vw = french.parse_blocks(INDUSTRY_SAMPLE)[french.VALUE_WEIGHTED]
    assert math.isnan(vw.loc["2018-03-01", "Steel"])   # -99.99
    assert math.isnan(vw.loc["2018-03-02", "Food"])    # -999
    assert abs(vw.loc["2018-03-01", "Food"] - (-0.0007)) < 1e-15


def test_dates_parsed_as_index():
    vw = french.parse_blocks(INDUSTRY_SAMPLE)[french.VALUE_WEIGHTED]
    assert list(vw.index) == [pd.Timestamp("2018-03-01"), pd.Timestamp("2018-03-02")]


def test_factor_file_adds_total_market_return(tmp_path):
    p = tmp_path / "f.csv"
    p.write_text(FACTOR_SAMPLE)
    f = french.read_factors(p)
    # MKT = Mkt-RF + RF = -1.20% + 0.01% = -1.19%
    assert abs(f.loc["2018-03-01", "MKT"] - (-0.0119)) < 1e-12
    assert abs(f.loc["2018-03-02", "MKT"] - 0.0056) < 1e-12


def test_crlf_line_endings(tmp_path):
    blocks = french.parse_blocks(INDUSTRY_SAMPLE.replace("\n", "\r\n"))
    assert blocks[french.VALUE_WEIGHTED].shape == (2, 3)
