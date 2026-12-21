import pandas as pd
import pytest

from tariffstudy import companies, edgar, eventstudy, events, extract, pipeline, stockstudy, warehouse


@pytest.fixture(scope="module")
def results():
    ind, fac, _ = extract.load_returns(prefer_full=False)
    con = warehouse.connect(ind, fac, events.load(), lo=-250, hi=1)
    return eventstudy.run(warehouse.event_panel(con), eventstudy.Windows())


@pytest.fixture(scope="module")
def profiles(results):
    return {p.ticker: p for p in companies.build(results, pipeline.exposure_scores())}


def test_sic_codes_map_to_industries_by_hand(profiles):
    # French's Siccodes49: 3330-3339 (nonferrous smelting) is in Steel, 3750-3751 (motorcycles) in
    # Hshld, 3020-3021 (rubber footwear) in Clths, 5700-5736 in Rtail, 2011-2015 (meat) in Food.
    expect = {"AAPL": "Hardw", "AA": "Steel", "NUE": "Steel", "HOG": "Hshld", "NKE": "Clths", "BBY": "Rtail",
              "TSN": "Food", "HAS": "Toys", "MAT": "Toys", "F": "Autos", "GM": "Autos", "CAT": "Mach",
              "DE": "Mach", "BA": "Aero", "WHR": "Hshld"}
    assert {t: p.industry for t, p in profiles.items()} == expect


def test_missing_items_are_marked_not_disclosed(profiles):
    tab = companies.table(list(profiles.values())).set_index("ticker")
    assert tab.loc["NUE", "geographic_revenue"] == companies.NOT_DISCLOSED
    assert tab.loc["NUE", "us_revenue_share"] == companies.NOT_DISCLOSED
    assert tab.loc["NUE", "quantified_tariff_quotes"] == companies.NOT_DISCLOSED
    # GM tags geography only for Automotive, with no total: no whole-company US share.
    assert tab.loc["GM", "geographic_revenue"] == "Automotive only"
    assert tab.loc["GM", "us_revenue_share"] == companies.NOT_DISCLOSED
    assert tab.loc["AAPL", "us_revenue_share"] == pytest.approx(151790 / 416161)


def test_industry_car_is_the_industry_portfolio_value(profiles, results):
    p = profiles["HAS"]
    toys = results[(results.industry == "Toys")].set_index("event_id").car
    assert p.cars.set_index("event_id").car.to_dict() == pytest.approx(toys.to_dict())
    assert len(p.cars) == len(events.load())
    # Hasbro and Mattel share one industry, so one CAR: the page never claims it is the stock's.
    assert profiles["MAT"].cars.car.tolist() == p.cars.car.tolist()


def test_every_quote_on_the_page_is_in_the_cached_text(profiles):
    filings = edgar.load_filings().set_index("ticker")
    q = companies.quotes_table(list(profiles.values()))
    assert len(q) and set(q.kind) <= {"risk factor", "quantified"}
    for r in q.itertuples():
        text = edgar.load_text(edgar.paths.EXTRACT / edgar.TEXT_DIR / filings.loc[r.ticker, "text_file"])
        assert r.quote in text, (r.ticker, r.quote)


def test_page_is_tagged_and_says_industry_not_stock(profiles, tmp_path, results):
    labels = {e.event_id: e.label for e in events.load()}
    written = companies.write(tmp_path, results, labels, scores=pipeline.exposure_scores())
    html_text = (tmp_path / "companies.html").read_text()
    assert [p.name for p in written] == ["companies.html", "company_profiles.csv", "company_quotes.csv"]
    assert html_text.count("<section id=") == 15
    assert html_text.count("not GM's own stock return") == 1
    # no stock returns given: the page says why and does not link a CSV that was not written
    assert companies.NO_STOCK_DATA in html_text and "company_cars.csv" not in html_text
    assert html_text.count("Own stock reaction: not in this build") == 15
    assert 'data-tag="reported"' in html_text and 'data-tag="estimate"' in html_text
    # one bar per company with a whole-company US share
    assert html_text.count('<g class="bar">') == sum(p.us_share is not None for p in profiles.values())
    prof = pd.read_csv(tmp_path / "company_profiles.csv")
    assert len(prof) == 15 and set(prof.ticker) == set(profiles)


def test_page_without_the_yahoo_download_holds_nothing_from_yahoo(profiles, tmp_path, results):
    # A fresh clone or CI builds this page from the committed extract (and the UN Comtrade download), never
    # from Yahoo: the summary table then has 11 columns, not 12, and Yahoo is named only in the note that
    # says how to add the own-stock CARs, never as a source of a table or a sentence about the method.
    labels = {e.event_id: e.label for e in events.load()}
    companies.write(tmp_path, results, labels, scores=pipeline.exposure_scores())
    page = (tmp_path / "companies.html").read_text()
    summary = page.split("<h2>Summary</h2>")[1].split("</table>")[0]
    assert summary.count("</th>") == 11 and "Own stock CAR" not in summary
    assert summary.count("<tr>") == 16  # header and 15 companies
    assert all(row.count("<td") == 11 for row in summary.split("<tr>")[2:])
    assert companies.SOURCE_STOCK not in page and "Own stock CAR column" not in page
    assert companies.OWN_STOCK_METHOD.strip() not in page
    assert page.count("Yahoo") == 2  # the note at the top and the intro sentence, both saying it is absent
    assert "only where the Yahoo Finance download is on the machine" in page


def test_page_with_stock_cars_has_the_own_stock_column_and_source(profiles, tmp_path, results):
    labels = {e.event_id: e.label for e in events.load()}
    ford = profiles["F"]
    row = {"event_id": "E11", "ci_low": -0.03, "ci_high": 0.05, "industry_car": 0.0801, "diff_ci_low": -0.11,
           "diff_ci_high": -0.03, "est_corr": 0.7, "industry_ci_low": 0.02, "industry_ci_high": 0.14,
           "sigma": 0.02, "industry_sigma": 0.01}
    cars = pd.DataFrame([{**row, "ticker": "F", "car": 0.0080, "diff_car": -0.0721},
                         {**row, "ticker": "F", "event_id": "E10", "car": -0.0200, "industry_car": -0.0100,
                          "diff_car": -0.0100}]).reindex(columns=stockstudy.COLUMNS)
    companies.write(tmp_path, results, labels, scores=pipeline.exposure_scores(), stock_cars=cars)
    page = (tmp_path / "companies.html").read_text()
    summary = page.split("<h2>Summary</h2>")[1].split("</table>")[0]
    assert summary.count("</th>") == 12 and f"Own stock CAR {companies.REACTION_EVENT}" in summary
    # Ford's row ends with its own CAR, +0.80% (0.0080 as given); companies without one get an empty cell
    ford_row = [r for r in summary.split("<tr>") if 'href="#F"' in r][0]
    assert ford_row.endswith("<td class=num>+0.80%</td></tr>") and ford.industry == "Autos"
    nke_row = [r for r in summary.split("<tr>") if 'href="#NKE"' in r][0]
    assert nke_row.endswith("<td class=num></td></tr>")
    assert companies.OWN_STOCK_METHOD.strip() in page and "Own stock CAR column" in page
