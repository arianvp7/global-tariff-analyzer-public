"""Per-company event study: own stock, industry portfolio and their difference, kept apart."""

import numpy as np
import pandas as pd
import pytest

from tariffstudy import companies, events, eventstudy, extract, pipeline, stocks, stockstudy
from tariffstudy.events import Event


needs_stocks = pytest.mark.skipif(not stocks.available(), reason=stocks.MISSING)


@pytest.fixture(scope="module")
def cars():
    if not stocks.available():
        pytest.skip(stocks.MISSING)
    return stockstudy.load_and_run(prefer_full=False)


@pytest.fixture(scope="module")
def industry_results():
    return pipeline.event_cars(prefer_full=False)


def test_one_row_per_company_and_event_with_every_company_mapped(cars):
    assert len(cars) == 15 * 12
    assert cars.groupby("ticker").size().eq(12).all()
    assert cars.industry.notna().all()
    assert (cars.n_est == 221).all()  # days -250 to -30


def test_industry_column_is_the_main_study_industry_car(cars, industry_results):
    m = cars.merge(industry_results[["event_id", "industry", "car", "se"]], on=["event_id", "industry"])
    assert len(m) == len(cars)
    assert np.allclose(m.industry_car, m.car_y, atol=1e-15) and np.allclose(m.industry_se, m.se_y, atol=1e-15)


def test_difference_car_is_own_minus_industry_exactly(cars):
    # OLS is linear in y: same days, same market, so the fitted difference is the difference of the fits.
    assert np.allclose(cars.diff_car, cars.car - cars.industry_car, atol=1e-12)


@needs_stocks
def test_ford_e11_own_car_by_hand_with_numpy_polyfit():
    # Recompute Ford's [0,+1] CAR around 2025-04-02 from the extract by position, outside the warehouse.
    r = stocks.load()["F"]
    mkt = extract.load_returns(prefer_full=False)[1]["MKT"]
    days = list(mkt.index)
    d0 = days.index(pd.Timestamp("2025-04-02"))
    est = days[d0 - 250:d0 - 29]
    beta, alpha = np.polyfit(mkt[est], r[est], 1)
    win = days[d0:d0 + 2]
    car = float((r[win] - alpha - beta * mkt[win]).sum())
    got = stockstudy.load_and_run(prefer_full=False)
    row = got[(got.ticker == "F") & (got.event_id == "E11")].iloc[0]
    assert len(est) == 221 and row.car == pytest.approx(car, abs=1e-12)
    assert row.beta == pytest.approx(beta, abs=1e-12)


def _synthetic(shock_company: float, shock_industry: float):
    """300 business days; company = industry + noise; shocks on the event day."""
    rng = np.random.default_rng(7)
    days = pd.bdate_range("2020-01-01", periods=300)
    m = rng.normal(0, 0.01, len(days))
    ind = 0.0002 + 1.1 * m + rng.normal(0, 0.004, len(days))
    own = ind + rng.normal(0, 0.006, len(days))
    d0 = 270
    ind[d0] += shock_industry
    own[d0] += shock_industry + shock_company
    fac = pd.DataFrame({"MKT": m, "RF": 0.0}, index=days)
    evs = [Event("T1", days[d0].date(), "test", "escalation", "all", (), "test", "", False, "", False)]
    mapping = pd.DataFrame({"ticker": ["XCO"], "name": ["X Co"], "industry": ["Ind"]})
    return pd.DataFrame({"XCO": own}, index=days), pd.DataFrame({"Ind": ind}, index=days), fac, evs, mapping


def test_company_shock_shows_in_own_and_difference_not_in_industry():
    own, ind, fac, evs, mapping = _synthetic(shock_company=-0.08, shock_industry=0.0)
    r = stockstudy.run(own, ind, fac, evs, mapping).iloc[0]
    assert r.car < -0.06 and r.ci_high < 0
    assert abs(r.industry_car) < 0.02 and r.industry_ci_low < 0 < r.industry_ci_high
    assert r.diff_car == pytest.approx(r.car - r.industry_car, abs=1e-12)
    assert r.diff_ci_high < 0
    assert r.est_corr > 0.6


def test_industry_shock_shows_in_own_and_industry_not_in_difference():
    own, ind, fac, evs, mapping = _synthetic(shock_company=0.0, shock_industry=-0.08)
    r = stockstudy.run(own, ind, fac, evs, mapping).iloc[0]
    assert r.car < -0.06 and r.industry_car < -0.06
    assert r.diff_ci_low < 0 < r.diff_ci_high


def test_unmapped_company_keeps_its_own_car_only():
    own, ind, fac, evs, _ = _synthetic(0.0, 0.0)
    mapping = pd.DataFrame({"ticker": ["XCO"], "name": ["X Co"], "industry": [None]})
    r = stockstudy.run(own, ind, fac, evs, mapping).iloc[0]
    assert np.isfinite(r.car) and np.isnan(r.industry_car) and np.isnan(r.diff_car)


def test_summary_counts_by_hand():
    rows = pd.DataFrame({
        "ticker": ["A", "A", "B", "B"], "event_id": ["E1", "E2", "E1", "E2"], "industry": ["I", "I", "I", "I"],
        "car": [-0.05, 0.01, 0.02, 0.03], "ci_low": [-0.08, -0.02, -0.01, 0.01], "ci_high": [-0.02, 0.04, 0.05, 0.05],
        "industry_car": [-0.01, 0.02, -0.01, 0.02], "industry_ci_low": [-0.02, 0.01, -0.02, 0.01],
        "industry_ci_high": [0.0, 0.03, 0.0, 0.03],
        "diff_car": [-0.04, -0.01, 0.03, 0.01], "diff_ci_low": [-0.07, -0.03, 0.001, -0.01],
        "diff_ci_high": [-0.01, 0.01, 0.06, 0.03],
        "sigma": [0.02, 0.02, 0.03, 0.03], "industry_sigma": [0.01, 0.01, 0.01, 0.01], "est_corr": [0.5] * 4,
    })
    s = stockstudy.summary(rows)
    assert (s["n"], s["own_sig"], s["own_sig_neg"], s["own_sig_pos"]) == (4, 2, 1, 1)
    # industry: (I,E1) has ci_high 0.0, not below zero; (I,E2) is significant; counted once per industry-event
    assert (s["industry_sig"], s["industry_events"], s["industry_events_sig"]) == (2, 2, 1)
    assert s["diff_sig"] == 2
    assert s["mean_abs_own"] == pytest.approx(0.0275)
    assert s["median_sigma_ratio"] == pytest.approx(2.5)
    assert s["same_sign"] == 3  # A/E1 both negative, A/E2 and B/E2 both positive; B/E1 differs


def test_companies_page_keeps_own_and_industry_cars_apart(tmp_path, cars, industry_results):
    labels = {e.event_id: e.label for e in events.load()}
    written = companies.write(tmp_path, industry_results, labels, scores=pipeline.exposure_scores(), stock_cars=cars)
    assert [p.name for p in written][-1] == "company_cars.csv"
    page = (tmp_path / "companies.html").read_text()
    assert page.count("<h3>Industry reaction</h3>") == 15 and page.count("<h3>Own stock reaction</h3>") == 15
    assert page.count(">Own stock CAR<span") == 15 and page.count(">Industry portfolio CAR<span") == 15
    assert "not BBY's own stock return" in page
    prof = pd.read_csv(tmp_path / "company_profiles.csv").set_index("ticker")
    bby = cars[(cars.ticker == "BBY") & (cars.event_id == "E11")].iloc[0]
    assert prof.loc["BBY", "own_car_E11"] == pytest.approx(bby.car, abs=1e-6)
    assert prof.loc["BBY", "industry_car_E11"] == pytest.approx(bby.industry_car, abs=1e-6)
    out = pd.read_csv(tmp_path / "company_cars.csv")
    assert len(out) == 180 and list(out.columns) == stockstudy.COLUMNS
