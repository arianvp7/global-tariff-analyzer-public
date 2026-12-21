import pandas as pd
import pytest

from tariffstudy import comtrade, context, wits


def test_tariff_trend_is_the_all_goods_simple_average():
    t = wits.load()
    trend = context.tariff_trend(t)
    assert list(trend.columns) == context.PARTNER_ORDER
    m17 = t[(t.year == 2017) & (t.partner_code == 0)]
    # the all-goods MFN rate is the sum of product rates over the product count, not a mean of chapters
    assert trend.loc[2017, "World (MFN)"] == pytest.approx(m17.sum_product_rates.sum() / m17.av_products.sum())
    assert trend.loc[2017, "World (MFN)"] != pytest.approx(m17.rate.mean(), abs=0.01)
    assert pd.isna(trend.loc[2010, "Rep. of Korea"])   # KORUS entered into force in 2012
    assert trend.loc[2023].notna().tolist() == [True, False, False, False]


def test_china_chapters_by_hand():
    t = wits.load()
    hs2, _, chapters = comtrade.load()
    ch = context.china_chapters(t, hs2, chapters, n=8, base=2017, latest=2023, pref_year=2021)
    assert len(ch) == 8 and ch.china_imports_usd.is_monotonic_decreasing
    toys = ch.set_index("hs_chapter").loc["95"]
    # Same Comtrade cell as the hand-copied response: 26,723,812,652 USD.
    assert toys.china_imports_usd == 26_723_812_652
    row = t[(t.year == 2017) & (t.partner_code == 0) & (t.hs_chapter == "61")].iloc[0]
    assert ch.set_index("hs_chapter").loc["61", "mfn_2017"] == pytest.approx(
        row.sum_product_rates / row.av_products)
    assert set(ch.columns) >= {"mfn_2017", "mfn_2023", "canada_2021", "mexico_2021"}
