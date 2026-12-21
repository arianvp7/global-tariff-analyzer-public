"""Historical results, statistical estimates and hypothetical scenarios stay apart.

Checked on a site built from the committed extract: every page opens with the
key to the three labels and the statement that this is not a stock prediction
system; readers see only the three plain labels; every finding box and every
number column says which kind it is; scenarios appear only on the scenario
page and its CSVs; every column of every CSV is labelled in number_kinds.csv;
and neither the pages nor the README speak of a stock price or return as
something this project predicts.
"""

import re

import pandas as pd
import pytest

from tariffstudy import events, kinds, paths, pipeline, quarto_site, report

SPAN = re.compile(r'<span class="tag">([^<]*)</span>')
FINDING = re.compile(r'<div class="finding"([^>]*)>')
NUM_TH = re.compile(r'<th class="num"([^>]*)>(.*?)</th>', re.S)

# Wording that would present a figure as a call on a stock. None of it may appear in our own text.
TIP = re.compile(r"price target|target price|\b(buy|sell|hold) (rating|signal|recommendation)|strong buy|"
                 r"\bwill (rise|fall|drop|gain|outperform|underperform)\b|\bwe (predict|forecast)\b|"
                 r"\bshould (buy|sell)\b|expected stock (price|return)", re.I)
# The only ways the pages may use "predict" or "forecast": the statistical prediction interval of the
# scenario page, and the statements that nothing here is a forecast.
ALLOWED = re.compile(r"prediction (range|interval)s?|not a stock prediction system|Nothing here forecasts|"
                     r"not a forecast", re.I)


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    out = tmp_path_factory.mktemp("site")
    pipeline.build(out=out, prefer_full=False)
    return out


def own_text(page: str) -> str:
    """A page without the verbatim 10-K quotes and the company names (Best Buy) they carry."""
    page = re.sub(r"<blockquote>.*?</blockquote>", "", page, flags=re.S)
    return re.sub(r"best buy", "", page, flags=re.I)


def test_labels_are_the_three_plain_names():
    assert kinds.TAGS == report.TAGS == ("reported", "estimate", "scenario")
    assert [kinds.label(t) for t in kinds.TAGS] == ["historical result", "statistical estimate",
                                                     "hypothetical scenario"]
    assert kinds.badge("estimate") == '<span class="tag">statistical estimate</span>'
    assert kinds.bracket("scenario") == "[hypothetical scenario]"
    with pytest.raises(ValueError):
        kinds.label("forecast")


def test_figure_and_column_show_the_label_and_keep_the_key():
    fig = report.figure("<svg/>", "reported", "FRED", "Index.")
    assert fig.startswith('<figure data-tag="reported" data-source="FRED">')
    assert '<figcaption><span class="tag">historical result</span> Index.' in fig
    assert report.th("CAR", "estimate", True) == (
        '<th class="num" data-tag="estimate">CAR<span class="tag">statistical estimate</span></th>')


def test_every_page_opens_with_the_key_and_the_no_prediction_statement(site):
    pages = sorted(site.glob("*.html"))
    assert len(pages) == len(events.load()) + 4
    for p in pages:
        text = p.read_text()
        body = text.split("<body>", 1)[1]
        assert body.startswith('<div class="key" data-key="number-kinds">'), p.name
        assert text.count('data-key="number-kinds"') == 1, p.name
        assert kinds.NOT_A_PREDICTION in text, p.name
        # the Quarto site copies the body, key included
        assert quarto_site.body_and_title(text)[0].startswith('<div class="key"'), p.name


def test_readers_see_only_the_three_labels(site):
    for p in site.glob("*.html"):
        shown = set(SPAN.findall(p.read_text()))
        assert shown <= set(kinds.LABELS.values()), (p.name, shown - set(kinds.LABELS.values()))
        assert {"reported", "estimate", "scenario"}.isdisjoint(shown), p.name


def test_every_finding_box_and_number_column_says_its_kind(site):
    for p in site.glob("*.html"):
        text = p.read_text()
        for attrs in FINDING.findall(text):
            m = re.search(r'data-tag="(\w+)"', attrs)
            assert m and m.group(1) in kinds.TAGS, (p.name, attrs)
        for attrs, head in NUM_TH.findall(text):
            # "Day" is the row position of the CAR path table, not a figure
            assert "data-tag=" in attrs or head == "Day", (p.name, head)


def test_scenarios_only_on_the_scenario_page(site):
    for p in site.glob("*.html"):
        text = p.read_text()
        projected = 'data-tag="scenario"' in text
        assert projected == (p.name == "scenario.html"), p.name
    k = pd.read_csv(site / kinds.KINDS_CSV, keep_default_na=False)
    assert set(k[k.tag == "scenario"].file) == {"scenario_results.csv", "scenario_by_event_count.csv"}


def test_number_kinds_csv_labels_every_column_of_every_csv(site):
    k = pd.read_csv(site / kinds.KINDS_CSV, keep_default_na=False)
    csvs = sorted(p.name for p in site.glob("*.csv") if p.name != kinds.KINDS_CSV)
    assert sorted(set(k.file)) == csvs
    for name in csvs:
        cols = list(pd.read_csv(site / name, nrows=0).columns)
        assert list(k[k.file == name].column) == cols, name
    assert set(k.tag) == {"", "reported", "estimate", "scenario"}
    assert all(k.label == [kinds.LABELS.get(t, "describes the row") for t in k.tag])
    # hand-checked rows: a return read from French's file, a CAR from the model, a proposed rate
    row = k.set_index(["file", "column"]).label
    assert row["car_results.csv", "market_return"] == "historical result"
    assert row["car_results.csv", "raw_return"] == "historical result"
    assert row["car_results.csv", "car"] == "statistical estimate"
    if (site / "company_cars.csv").exists():  # only where the Yahoo returns were fetched (not committed)
        assert row["company_cars.csv", "diff_car"] == "statistical estimate"
    assert row["partner_comparison.csv", "import_share_2024"] == "historical result"
    assert row["tariff_trend.csv", "Canada"] == "historical result"
    assert row["scenario_results.csv", "rate_pp"] == "hypothetical scenario"
    assert row["scenario_results.csv", "covered_imports_usd"] == "historical result"
    assert row["car_results.csv", "event_id"] == "describes the row"


def test_an_unlabelled_column_stops_the_build(tmp_path):
    pd.DataFrame({"event_id": ["E01"], "car": [0.01], "guess": [0.5]}).to_csv(tmp_path / "car_results.csv",
                                                                             index=False)
    with pytest.raises(ValueError, match="column guess has no label"):
        kinds.csv_kinds(tmp_path)
    (tmp_path / "car_results.csv").unlink()
    pd.DataFrame({"x": [1]}).to_csv(tmp_path / "new_table.csv", index=False)
    with pytest.raises(ValueError, match="new_table.csv: no entry"):
        kinds.csv_kinds(tmp_path)


def test_pages_never_speak_of_predicting_a_stock(site):
    for p in site.glob("*.html"):
        text = own_text(p.read_text())
        assert not TIP.search(text), (p.name, TIP.search(text).group(0))
        rest = ALLOWED.sub("", text)
        m = re.search(r".{0,40}\b(predict\w*|forecast\w*)\b.{0,40}", rest, re.I)
        assert m is None, (p.name, m.group(0))


def test_readme_and_results_use_no_stock_tip_wording_and_carry_the_statement():
    readme = (paths.ROOT / "docs" / "EVENT_STUDY.md").read_text()
    results = (paths.ROOT / "results.md").read_text()
    how = (paths.ROOT / "docs" / "HOW_IT_WORKS.md").read_text()
    for name, text in (("README.md", readme), ("results.md", results), ("HOW_IT_WORKS.md", how)):
        assert not TIP.search(text), (name, TIP.search(text).group(0))
        assert "not a stock prediction system" in text, name
    for label in kinds.LABELS.values():
        assert label in readme and label in results and label in how


def test_chart_axis_titles_use_the_labels_not_the_short_tags():
    src = (paths.ROOT / "src" / "tariffstudy" / "plots.py").read_text()
    titles = re.findall(r'title="([^"]*\((?:[a-z ]+)\))"', src)
    assert titles, "no labelled axis title found"
    for t in titles:
        kind = t.rsplit("(", 1)[1].rstrip(")")
        assert kind in kinds.LABELS.values(), t
