import datetime as dt
import html
import re
from html.parser import HTMLParser

import pandas as pd
import pytest

from tariffstudy import events, pipeline, report


class _Collector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.figures, self.tagged_th, self.th, self.tables = [], [], 0, []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "figure":
            self.figures.append(a)
        if tag == "table":
            self.tables.append(a)
        if tag == "th":
            self.th += 1
            if "data-tag" in a:
                self.tagged_th.append(a["data-tag"])


def _summary(neg, pos, n=49):
    e = events.Event("E", dt.date(2025, 4, 2), "x", "escalation", "x", ("1",),
                     "fr_signing_date", "https://x", False, "")
    return report.EventSummary(e, pd.Timestamp("2025-04-03"), "[+0,+1]", -0.04, -0.01, n, neg, pos)


def test_finding_sentence_no_clear_pattern():
    s = report.finding_sentence(_summary(2, 1))
    # 5% of 49 = 2.45 expected by chance; 3 flagged is within 2x chance
    assert "3 of 49" in s and "2 negative, 1 positive" in s and "about 2.5" in s
    assert "no clear industry pattern" in s


def test_finding_sentence_more_than_chance():
    s = report.finding_sentence(_summary(5, 2))
    assert "7 of 49" in s and "more than chance" in s


def test_unknown_tag_rejected():
    with pytest.raises(ValueError):
        report.figure("<svg/>", "guess", "src", "cap")


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    out = tmp_path_factory.mktemp("site")
    pipeline.build(out=out, prefer_full=False)
    return out


def test_every_figure_and_number_column_is_tagged_with_a_source(site):
    pages = sorted(site.glob("*.html"))
    assert len(pages) == len(events.load()) + 4   # event pages, index, partners, companies and scenario
    for p in pages:
        c = _Collector()
        c.feed(p.read_text())
        assert c.figures, p.name
        for f in c.figures:
            assert f.get("data-tag") in report.TAGS, p.name
            assert f.get("data-source"), p.name
        for t in c.tables:
            assert t.get("data-source"), p.name
        assert c.tagged_th and set(c.tagged_th) <= set(report.TAGS), p.name


def test_results_csv_covers_every_event_and_industry(site):
    res = pd.read_csv(site / "car_results.csv")
    assert set(res.event_id) == {e.event_id for e in events.load()}
    assert (res.groupby("event_id").size() == 49).all()
    assert (res.ci_low <= res.car).all() and (res.car <= res.ci_high).all()


def test_chart_has_one_bar_per_industry_and_hover_text(site):
    page = (site / "E11.html").read_text()
    assert page.count('<g class="bar">') == 49
    assert re.search(r"<title>Clths: CAR [+-]\d+\.\d\d%", page)


def test_axis_ticks_print_zero_without_sign():
    assert report._tick(-1e-18) == "0%"
    assert report._tick(0.05) == "+5%"
    assert report._tick(-0.1) == "-10%"


def test_first_screen_says_the_trade_data_are_a_local_download(site):
    page = (site / "index.html").read_text()
    sub = page[page.index('<p class="sub">'):]
    sub = sub[:sub.index("</p>")]
    assert "committed extract in data/extract" in sub
    assert "UN Comtrade download in data/raw/comtrade (not committed)" in sub


def test_first_screen_shows_high_and_low_exposure_paths(site):
    page = (site / "index.html").read_text()
    first = page.index("High versus low trade exposure")
    assert first < page.index("All industries:")  # the spread chart comes first
    assert "High exposure (top third)" in page and "Low exposure (bottom third)" in page
    # one hover column per day, -5 to +5
    for d in range(-5, 6):
        assert f"<title>Day {d:+d}: high " in page


def test_spread_csv_has_every_event_and_a_pooled_row(site):
    sp = pd.read_csv(site / "spread_results.csv").set_index("event_id")
    assert set(sp.index) == {e.event_id for e in events.load()} | {"pooled"}
    ev = sp.drop("pooled")
    assert (ev.n_high == 9).all() and (ev.n_low == 9).all()  # 29 industries with trade
    assert (sp.ci_low <= sp.spread).all() and (sp.spread <= sp.ci_high).all()
    assert sp.loc["pooled", "spread"] == pytest.approx(ev.spread.mean(), abs=1e-6)
    paths = pd.read_csv(site / "spread_paths.csv")
    assert (paths[paths.rel_day == -1].spread == 0).all()
    # day +1 of the path equals the [0,+1] spread for every event
    p1 = paths[paths.rel_day == 1].set_index("event_id").spread
    assert p1.to_dict() == pytest.approx(ev.spread.to_dict(), abs=1e-6)


def test_slope_table_is_tagged_estimate_with_every_event_and_pooled_row(site):
    page = (site / "index.html").read_text()
    assert "Slope of CAR on trade exposure" in page
    start = page.index("Slope of CAR on trade exposure")
    block = page[start:page.index("</table>", start)]
    assert 'data-tag="estimate">Slope per 10 points' in block
    assert "All events (pooled, event fixed effects, 12 events)" in block
    for e in events.load():
        assert f'<a href="{e.event_id}.html">{e.event_id}</a>' in block
    sl = pd.read_csv(site / "slope_results.csv").set_index("event_id")
    assert set(sl.index) == {e.event_id for e in events.load()} | {"pooled"}
    assert (sl.drop("pooled").n_obs == 29).all()
    assert sl.loc["pooled", "n_obs"] == 29 * len(events.load())
    assert sl.loc["pooled", "n_clusters"] == len(events.load())  # every event has its own day 0
    assert (sl.ci_low <= sl.slope).all() and (sl.slope <= sl.ci_high).all()


def test_first_chart_has_placebo_band_and_placebo_table_is_on_first_page(site):
    page = (site / "index.html").read_text()
    chart = page[page.index("High versus low trade exposure"):page.index("</figure>")]
    assert chart.count("<polygon ") == 1 and "Placebo range for the high line" in chart
    assert "placebo gaps, middle 95%:" in chart
    start = page.index("Placebo dates: how unusual")
    assert start < page.index("All industries:")
    block = page[start:page.index("</table>", start)]
    assert 'data-tag="estimate">Percentile' in block
    assert "All events (pooled)" in block
    for e in events.load():
        assert f'<a href="{e.event_id}.html">{e.event_id}</a>' in block
    pl = pd.read_csv(site / "placebo_results.csv").set_index("event_id")
    assert set(pl.index) == {e.event_id for e in events.load()} | {"pooled"}
    assert pl.loc["pooled", "n_sig"] == 56
    days = pd.read_csv(site / "placebo_days.csv")
    assert set(days.base_year) == {2017, 2024}
    assert len(days) == pl.loc["E01", "n_placebo"] + pl.loc["E11", "n_placebo"]


def test_robustness_table_is_on_first_page_and_csv_has_every_check(site):
    page = (site / "index.html").read_text()
    start = page.index("Robustness: other windows")
    assert start < page.index("All industries:")
    block = page[start:page.index("</table>", start)]
    assert block.count("<tr>") == 1 + 21  # header + 4 windows + 2 other models + 3 samples + 12 events left out
    assert "all events (baseline)" in block
    assert "Fama-French three-factor model" in block and "market-adjusted model" in block
    assert 'data-tag="estimate">High minus low, pooled' in block
    rob = pd.read_csv(site / "robustness_results.csv")
    assert len(rob) == 21
    assert list(rob[rob.check == "model"].model) == ["market_adjusted", "ff3"]
    assert set(rob[rob.check != "model"].model) == {"market"}
    assert set(rob[rob.check == "window"].window) == {"[-1,+1]", "[+0,+1]", "[+0,+2]", "[+0,+5]"}
    assert set(rob[rob.check == "leave one out"].dropped) == {e.event_id for e in events.load()}
    sp = pd.read_csv(site / "spread_results.csv").set_index("event_id")
    base = rob[(rob.check == "window") & (rob.window == "[+0,+1]")].iloc[0]
    assert base.spread == pytest.approx(sp.loc["pooled", "spread"], abs=1e-6)


def test_outofsample_table_is_on_first_page_and_csv_has_every_comparison(site):
    page = (site / "index.html").read_text()
    start = page.index("Out of sample: do 2018-2019 reactions")
    assert start < page.index("All industries:")
    block = page[start:page.index("</table>", start)]
    assert block.count("<tr>") == 1 + 8  # header + 3 averages + 5 single 2025 events
    assert 'data-tag="estimate">Spearman rho' in block
    oos = pd.read_csv(site / "outofsample_results.csv")
    assert list(oos.comparison[:3]) == ["2025 average, signed", "2025 average, raw",
                                        "2025 average, signed, without confounded"]
    assert (oos.n_industries == 49).all()
    assert f"{oos.rho.iloc[0]:+.3f}" in block


def test_pooled_test_table_is_on_first_page_and_csv_has_every_row(site):
    page = (site / "index.html").read_text()
    start = page.index("Pooled significance test that allows for correlated industries")
    assert start < page.index("All industries:")
    block = page[start:page.index("</table>", start)]
    assert block.count("<tr>") == 1 + 12 + 3  # header + every event (all industries) + 3 pooled rows
    assert 'data-tag="estimate">KP t' in block and 'data-tag="estimate">BMP t' in block
    pt = pd.read_csv(site / "pooled_test_results.csv")
    assert len(pt) == 3 * 13
    pool = pt[(pt.event_id == "pooled") & (pt.group == "all")].iloc[0]
    assert pool.n == 588
    assert f"{pool.t_kp:+.2f}" in block


def test_tariff_and_dollar_context_is_tagged_reported(site):
    page = (site / "index.html").read_text()
    start = page.index("<h2>Tariff and dollar context</h2>")
    assert start < page.index("All industries:")
    block = page[start:page.index("All industries:")]
    c = _Collector()
    c.feed(block)
    assert [f["data-tag"] for f in c.figures] == ["reported", "reported"]
    assert "UNCTAD TRAINS" in c.figures[0]["data-source"] and "DTWEXBGS" in c.figures[1]["data-source"]
    assert set(c.tagged_th) == {"reported"}
    # one hover column per year in the tariff chart, one dashed line per event in the dollar chart
    for yr in range(2010, 2024):
        assert f"<title>{yr}: World (MFN) " in block
    for e in events.load():
        assert f"<title>{e.event_id}: day 0 " in block
    tr = pd.read_csv(site / "tariff_trend.csv", index_col="year")
    assert list(tr.index) == list(range(2010, 2024))
    assert f"{tr.loc[2017, 'World (MFN)']:.2f}%" in block
    mv = pd.read_csv(site / "dollar_event_moves.csv")
    assert list(mv.event_id) == [e.event_id for e in events.load()]


def test_trend_chart_labels_stay_apart_when_lines_end_together():
    trend = pd.DataFrame({"World (MFN)": [3.4, 3.5], "Canada": [0.04, 0.04], "Mexico": [0.03, 0.03],
                          "Rep. of Korea": [0.06, 0.06]}, index=[2020, 2021])
    svg = report.trend_chart(trend, "t")
    ys = sorted(float(m) for m in re.findall(r'<text x="[\d.]+" y="([\d.]+)" font-size="11" fill="#191919">', svg))
    assert len(ys) == 4
    assert min(b - a for a, b in zip(ys, ys[1:])) >= 13 - 1e-9


def test_scenarios_sit_on_their_own_page_and_are_tagged_scenario(site):
    index = (site / "index.html").read_text()
    assert '<a href="scenario.html">What-if scenarios</a> <span class="tag">hypothetical scenario</span>' in index
    assert 'data-tag="scenario"' not in index   # no projected number on the estimate pages
    for p in site.glob("E*.html"):
        assert 'data-tag="scenario"' not in p.read_text(), p.name
    assert set(pd.read_csv(site / "scenario_results.csv").tag) == {"scenario"}


def test_index_lists_every_data_quality_check_with_its_counts(site):
    from tariffstudy import quality
    page = (site / "index.html").read_text()
    section = page[page.index('<h2 id="data-quality">Data quality</h2>'):]
    section = section[:section.index("</table>")]
    dq = pd.read_csv(site / "data_quality.csv", keep_default_na=False)
    assert dq.check.tolist() == [c.name for c in quality.CHECKS]
    assert (dq.failures == 0).all()     # the committed extract and the Comtrade download pass
    for r in dq.itertuples():
        assert (f"<tr><td><code>{r.check}</code></td><td>{html.escape(r.rule)}</td>"
                f"<td class=num>{r.rows_checked}</td><td class=num>{r.failures}</td>") in section
    assert "every check passed" in section and 'href="data_quality.csv"' in section


def test_nonparametric_table_is_on_first_page_and_csv_has_every_row(site):
    page = (site / "index.html").read_text()
    start = page.index("Rank and sign tests next to the parametric t")
    assert start < page.index("All industries:")
    block = page[start:page.index("</table>", start)]
    assert block.count("<tr>") == 1 + 12 + 3  # header + every event (market model) + a pooled row per model
    for col in ("BMP t (p)", "KP t (p)", "Rank t (p)", "Positive CARs", "Sign Z (p)", "Average CAR"):
        assert f'data-tag="estimate">{col}' in block
    assert 'data-tag="reported">Industries' in block
    assert "Fama-French three-factor" in block and "market-adjusted" in block
    npt = pd.read_csv(site / "nonparametric_results.csv")
    assert len(npt) == 3 * 4 * 13
    pool = npt[(npt.event_id == "pooled") & (npt.model == "ff3") & (npt.window == "[+0,+1]")].iloc[0]
    assert f"{pool.rank_t:+.2f}" in block and f"{pool.sign_z:+.2f}" in block
