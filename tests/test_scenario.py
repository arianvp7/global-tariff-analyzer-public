import math
import re
from html.parser import HTMLParser

import numpy as np
import pandas as pd
import pytest

from tariffstudy import cli, comtrade, events, pipeline, report, scenario


@pytest.fixture(scope="module")
def results():
    return pipeline.event_cars(prefer_full=False)


@pytest.fixture(scope="module")
def scores():
    return pipeline.exposure_scores()


@pytest.fixture(scope="module")
def rates():
    return scenario.load_rates()


@pytest.fixture(scope="module")
def known():
    return list(comtrade.load()[2]["hs_chapter"])


# --- the range: hand-checked --------------------------------------------------------------------

def test_prediction_range_by_hand():
    # values 1, 2, 3: mean 2, sd 1; t(0.975, 2) = 4.302653 from a t table; sqrt(1 + 1/3) = 1.154701
    m, sd, lo, hi, k = scenario.prediction_range([1.0, 2.0, 3.0])
    assert (m, sd) == pytest.approx((2.0, 1.0))
    assert k == pytest.approx(4.302653 * 1.154701, rel=1e-6)          # 4.968275
    assert (lo, hi) == pytest.approx((2 - 4.968275, 2 + 4.968275), rel=1e-6)
    # values 0, 2: mean 1, sd sqrt(2); t(0.975, 1) = 12.706205; sqrt(1 + 1/2) = 1.224745
    m, sd, lo, hi, k = scenario.prediction_range([0.0, 2.0])
    half = 12.706205 * 1.224745 * math.sqrt(2)                         # 22.0078
    assert (lo, hi) == pytest.approx((1 - half, 1 + half), rel=1e-6)


def test_one_event_gives_no_range():
    with pytest.raises(scenario.ScenarioError):
        scenario.prediction_range([0.001])


def test_multiplier_falls_with_every_extra_event():
    ks = [scenario.multiplier(n) for n in range(2, 13)]
    assert all(a > b for a, b in zip(ks, ks[1:]))
    assert ks[0] == pytest.approx(15.5617, rel=1e-4) and ks[-1] == pytest.approx(2.2009 * math.sqrt(13 / 12), rel=1e-4)


def _synthetic(per_point: list[float], rate: float = 10.0):
    """CARs that are exactly slope * exposure, so each event's OLS slope is known."""
    ids = [f"A{i:02d}" for i in range(len(per_point))]
    x = np.array([0.0, 0.1, 0.3, 0.6])
    cars, scores = [], []
    for e, s in zip(ids, per_point):
        for ind, xi in zip("PQRS", x):
            cars.append({"event_id": e, "industry": ind, "car": 0.002 + s * rate * xi})
            scores.append({"event_id": e, "industry": ind, "china_import_share": xi})
    rates = pd.DataFrame({"event_id": ids, "added_rate_pp": rate})
    return pd.DataFrame(cars), pd.DataFrame(scores), rates


def test_ranges_widen_with_fewer_historical_events():
    # the same two reactions, +0.001 and -0.0005 per point, seen 1 to 5 times each
    exp = pd.DataFrame({"industry": ["P", "Q"], "imports_usd": [100.0, 100.0],
                        "covered_imports_usd": [50.0, 10.0], "exposure": [0.5, 0.1]})
    prop = scenario.Proposal(156, (), 25.0)
    widths = []
    for reps in range(1, 6):
        cars, sc, rates = _synthetic([0.001, -0.0005] * reps)
        sens = scenario.sensitivities(cars, sc, rates)
        assert sens.table.per_point.tolist() == pytest.approx([0.001, -0.0005] * reps)
        p = scenario.project(prop, exp, sens, 2024)
        widths.append((p.industries.high - p.industries.low).to_numpy())
        # centre is exposure x rate x mean sensitivity: 0.5 x 25 x 0.00025
        assert p.industries.central.iloc[0] == pytest.approx(0.5 * 25 * 0.00025)
    for fewer, more in zip(widths, widths[1:]):
        assert (fewer > more).all()
    # by hand for 2 events: sd = 0.0015 / sqrt(2), half width = 15.5617 x sd, times 0.5 x 25
    assert widths[0][0] == pytest.approx(2 * 15.5617 * 0.0015 / math.sqrt(2) * 12.5, rel=1e-4)


def test_real_range_is_wider_with_fewer_past_actions(results, scores, rates):
    all_six = scenario.sensitivities(results, scores, rates)
    first_two = scenario.sensitivities(results, scores, rates, ["E02", "E03"])
    assert all_six.n == 6 and first_two.n == 2
    assert first_two.high - first_two.low > all_six.high - all_six.low
    counts = scenario.by_event_count(all_six)
    assert counts.n_events.tolist() == [2, 3, 4, 5, 6]
    assert counts.multiplier.is_monotonic_decreasing
    assert set(counts.tag) == {"scenario"}


# --- inputs -------------------------------------------------------------------------------------

def test_rates_are_quoted_from_the_cached_federal_register_text(rates):
    assert rates.set_index("event_id").added_rate_pp.to_dict() == {
        "E02": 25, "E03": 25, "E04": 10, "E05": 10, "E06": 15, "E08": 10}
    assert scenario.check_quotes(rates) == []
    assert scenario.quote_in_text("a  b\nc", "x a b c y") and not scenario.quote_in_text("a c", "a b c")


def test_rate_table_rejects_de_escalations_and_wrong_documents(tmp_path):
    p = tmp_path / "r.csv"
    p.write_text("event_id,fr_document,added_rate_pp,quote,note\nE07,2019-17865,10,x,\n")
    with pytest.raises(scenario.ScenarioError, match="escalation"):
        scenario.load_rates(p)
    p.write_text("event_id,fr_document,added_rate_pp,quote,note\nE02,2018-13248,25,x,\n")
    with pytest.raises(scenario.ScenarioError, match="not one of its documents"):
        scenario.load_rates(p)


def test_sensitivity_is_the_event_slope_over_its_rate(results, scores, rates):
    sens = scenario.sensitivities(results, scores, rates)
    t = sens.table.set_index("event_id")
    assert sens.events == ["E02", "E03", "E04", "E05", "E06", "E08"]
    assert (t.per_point * t.added_rate_pp).to_numpy() == pytest.approx(t.slope.to_numpy())
    assert sens.mean == pytest.approx(t.per_point.mean())
    assert set(t.tag) == {"estimate"}   # past sensitivities are estimates, the projection is a scenario
    with pytest.raises(scenario.ScenarioError, match="no added rate"):
        scenario.sensitivities(results, scores, rates, ["E11"])


def test_partner_and_chapter_parsing(known):
    assert scenario.resolve_partner("MEX") == 484 == scenario.resolve_partner("mexico")
    assert scenario.resolve_partner("156") == 156
    with pytest.raises(scenario.ScenarioError):
        scenario.resolve_partner("FRA")
    with pytest.raises(scenario.ScenarioError):
        scenario.resolve_partner("0")   # the World is not a partner
    assert scenario.parse_chapters("all", known) == ()
    assert scenario.parse_chapters("87, 8,84,87", known) == ("08", "84", "87")
    with pytest.raises(scenario.ScenarioError):
        scenario.parse_chapters("100", known)


def test_covered_share_by_hand():
    # chapter 01 is all industry A; chapter 02 is split half A, half B
    table = pd.DataFrame({"hs_chapter": ["01", "02", "02"], "sic_lo": [1.0, 1.0, 2.0],
                          "industry": ["A", "A", "B"], "weight": [1.0, 0.5, 0.5]})
    hs2 = pd.DataFrame({"year": 2024, "flow": "M", "partner_code": [0, 0, 484, 484],
                        "hs_chapter": ["01", "02", "01", "02"], "value_usd": [100.0, 50.0, 30.0, 20.0]})
    year, exp = scenario.covered_share(hs2, table, scenario.Proposal(484, ("02",), 25.0))
    exp = exp.set_index("industry")
    # A imports 100 + 25 = 125, covered 10; B imports 25, covered 10
    assert year == 2024
    assert exp.imports_usd.to_dict() == {"A": 125.0, "B": 25.0}
    assert exp.exposure.to_dict() == pytest.approx({"A": 10 / 125, "B": 10 / 25})
    _, exp = scenario.covered_share(hs2, table, scenario.Proposal(484, (), 25.0))
    assert exp.set_index("industry").exposure.to_dict() == pytest.approx({"A": 40 / 125, "B": 10 / 25})


def test_all_chapters_from_china_is_the_china_import_share(results, scores, known):
    p = scenario.run(scenario.Proposal(156, (), 25.0), results, scores)
    assert p.base_year == 2024
    e11 = scores[scores.event_id == "E11"].set_index("industry").china_import_share
    x = p.industries.set_index("industry").exposure
    assert x.to_dict() == pytest.approx(e11.reindex(x.index).to_dict())
    assert p.warnings == []   # China, 25 points, six events: nothing to flag


def test_warnings_for_extrapolation_other_partners_and_few_events(results, scores, known):
    p = scenario.run(scenario.Proposal(484, scenario.parse_chapters("87", known), 50.0), results, scores,
                     event_ids=["E02", "E04"])
    text = " ".join(p.warnings)
    assert "outside the 10 to 25 points" in text and "Mexico" in text and "Only 2 past events" in text


# --- every scenario figure carries the scenario tag ---------------------------------------------

def test_every_projected_value_in_the_table_and_cli_is_tagged(results, scores, known, capsys):
    p = scenario.run(scenario.Proposal(704, scenario.parse_chapters("61,62,64,94", known), 25.0, "x", "S9"),
                     results, scores)
    f = scenario.frame(p)
    assert set(f.tag) == {"scenario"} and len(f) == len(p.industries)
    assert set(f.scenario_id) == {"S9"} and set(f.chapters) == {"61,62,64,94"}
    for line in scenario.summary_lines(p):
        assert line.startswith("[hypothetical scenario] ")
    assert cli.main(["scenario", "--partner", "VNM", "--chapters", "61,62,64,94", "--rate", "25",
                     "--extract-only"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert out and all(line.startswith("[hypothetical scenario] ") for line in out)
    assert any(re.search(r"Clths .*projected CAR [+-]\d", line) for line in out)


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.figures, self.sections, self.th, self.td_tags, self.bars = [], [], [], [], []
        self._th = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "figure":
            self.figures.append(a)
        if tag == "section":
            self.sections.append(a)
        if tag == "td" and "data-tag" in a:
            self.td_tags.append(a["data-tag"])
        if tag == "g" and a.get("class") == "bar":
            self.bars.append(a.get("data-tag"))
        if tag == "th":
            self._th = [a.get("data-tag"), ""]

    def handle_data(self, data):
        if self._th is not None:
            self._th[1] += data

    def handle_endtag(self, tag):
        if tag == "th" and self._th is not None:
            self.th.append(tuple(self._th))
            self._th = None


def test_scenario_page_tags_every_scenario_figure(results, scores, tmp_path):
    labels = {e.event_id: e.label for e in events.load()}
    written = scenario.write(tmp_path, results, scores, labels)
    assert [p.name for p in written] == ["scenario.html", "scenario_results.csv", "scenario_by_event_count.csv"]
    text = (tmp_path / "scenario.html").read_text()
    c = _Page()
    c.feed(text)
    assert len(c.figures) == len(scenario.EXAMPLES)
    assert all(f["data-tag"] == "scenario" and f["data-source"] for f in c.figures)
    assert [s.get("data-tag") for s in c.sections] == ["scenario"] * len(scenario.EXAMPLES)
    assert c.bars and set(c.bars) == {"scenario"}
    # every projected column and every projected cell is tagged scenario, never estimate
    projected = [t for t in c.th if re.search(r"Projected|prediction range|past actions|Multiplier|Width|Mean per",
                                              t[1])]
    assert projected and all(t[0] == "scenario" for t in projected)
    res = pd.read_csv(tmp_path / "scenario_results.csv")
    shown = sum(min(12, int((g.exposure > 0).sum())) for _, g in res.groupby("scenario_id"))
    assert c.td_tags == ["scenario"] * (3 * shown)
    assert set(res.tag) == {"scenario"} and set(res.scenario_id) == {"S1", "S2", "S3"}
    assert set(pd.read_csv(tmp_path / "scenario_by_event_count.csv").tag) == {"scenario"}
    assert "is a hypothetical scenario: not a statistical estimate and not a forecast" in text
    # what the reader sees: the plain label, never the short key
    assert '<span class="tag">hypothetical scenario</span>' in text and '<span class="tag">scenario</span>' not in text
    assert set(t[0] for t in c.th if t[0]) <= set(report.TAGS)
