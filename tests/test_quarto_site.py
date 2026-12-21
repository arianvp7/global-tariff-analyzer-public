"""The Quarto site: SVG-to-Plotly swap, prose pages, and the tag-and-source check on the rendered output.

The rendering tests need Plotly and Quarto (pip install -e ".[dev,site]"). Without them they are
skipped locally, but they fail in CI (where CI is set), so the site CI builds is always checked.
"""

import importlib.util
import json
import os
import re
from html.parser import HTMLParser

import pandas as pd
import pytest

from tariffstudy import events, pipeline, quarto_site, report


def _need(ok: bool, why: str):
    if not ok:
        if os.environ.get("CI"):
            pytest.fail(f"{why} (required in CI)")
        pytest.skip(why)


def _has_plotly() -> bool:
    return importlib.util.find_spec("plotly") is not None


def _has_quarto() -> bool:
    try:
        quarto_site.quarto_command()
    except FileNotFoundError:
        return False
    return True


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8"><title>E01 Steel &amp; aluminum</title>
<style>body{}</style></head><body>
<h1>E01</h1>
<figure data-tag="estimate" data-source="French; this repo" data-chart="car:E01"><svg xmlns="http://www.w3.org/2000/svg">
<g class="bar"><title>x</title></g></svg><figcaption><span class="tag">estimate</span> Bars. Source: French.</figcaption></figure>
<table data-source="French"><tr><th>a</th></tr></table>
</body></html>"""


def test_swap_puts_the_plotly_chart_inside_the_same_tagged_figure():
    page, names = quarto_site.swap_charts(PAGE, lambda name: f'<div class="plotly-graph-div" id="{name}"></div>')
    assert names == ["car:E01"]
    assert "<svg" not in page
    assert ('<figure data-tag="estimate" data-source="French; this repo" data-chart="car:E01">'
            '<div class="plotly-graph-div" id="car:E01"></div><figcaption>') in page
    assert "Source: French.</figcaption></figure>" in page


def test_qmd_page_has_title_raw_html_block_and_plotly_script_once():
    text, names = quarto_site.qmd(PAGE, lambda name: "<div>chart</div>")
    assert text.startswith('---\npagetitle: "E01 Steel & aluminum"\n---\n\n```{=html}\n')
    assert text.count('<script src="plotly.min.js"></script>') == 1
    assert "<style>" not in text           # the static page's head is dropped; Quarto supplies the styling
    assert text.rstrip().endswith("```")
    assert names == ["car:E01"]


def test_a_chart_without_a_name_is_an_error_not_a_silent_svg():
    page = PAGE.replace(' data-chart="car:E01"', "")
    with pytest.raises(ValueError, match="no Plotly version"):
        quarto_site.qmd(page, lambda name: "")


def test_page_without_charts_gets_no_plotly_script():
    page = re.sub(r"<figure.*?</figure>", "", PAGE, flags=re.S)
    text, names = quarto_site.qmd(page, lambda name: "")
    assert names == [] and "plotly.min.js" not in text


def test_markdown_section_stops_at_the_next_heading():
    text = "# T\n\n## Limitations\n\n- one\n- two\n\n## Data credits\n\nFrench.\n"
    assert quarto_site.markdown_section(text, "Limitations") == "- one\n- two"
    assert quarto_site.markdown_section(text, "Data credits") == "French."
    with pytest.raises(ValueError):
        quarto_site.markdown_section(text, "Results")


def test_prose_pages_come_from_how_it_works_and_the_readme():
    pages = quarto_site.prose_pages()
    assert pages["methods"].startswith('---\ntitle: "Methods"\n---\n\nThis page explains the method')
    assert "# How it works" not in pages["methods"]       # the H1 becomes the page title
    assert "\n## The question\n" in pages["methods"]
    assert "## Step 1: the market model" in pages["methods"]
    assert "**Portfolios, not firms.**" in pages["limitations"]
    assert "## Data credits" in pages["limitations"]
    assert "(docs/DATA.md)" not in pages["limitations"]   # relative repo link replaced by the GitHub URL
    assert "(https://github.com/arianvp7/tariff-event-study/blob/main/docs/DATA.md)" in pages["limitations"]
    # docs/HOW_IT_WORKS.md links ../results.md: on the site that would be /results.md, which does not exist
    assert "(../results.md)" not in pages["methods"]
    assert "(https://github.com/arianvp7/tariff-event-study/blob/main/results.md)" in pages["methods"]


def test_repo_links_resolve_against_the_folder_of_the_markdown_file():
    blob = quarto_site.REPO_BLOB
    assert quarto_site.repo_links("see [r](../results.md).", "docs") == f"see [r]({blob}results.md)."
    assert quarto_site.repo_links("[d](docs/DATA.md)", ".") == f"[d]({blob}docs/DATA.md)"
    assert quarto_site.repo_links("[c](CROSSWALK.md)", "docs") == f"[c]({blob}docs/CROSSWALK.md)"
    # absolute URLs, mail links and anchors on the same page stay as written
    kept = "[a](https://example.org/x.md) [m](mailto:a@b.c) [s](#step-1)"
    assert quarto_site.repo_links(kept, "docs") == kept
    with pytest.raises(ValueError):
        quarto_site.repo_links("[x](../../outside.md)", "docs")


def test_navbar_lists_every_event_and_the_six_pages():
    days = pd.DataFrame({"event_id": ["E01", "E02"], "day0": ["2018-03-08", "2018-03-23"],
                         "window": ["[+0,+1]"] * 2, "label": ['Steel "232"', "China 301"]})
    yml = quarto_site.quarto_yml(days)
    assert '- text: "E01 2018-03-08: Steel \\"232\\""\n            href: E01.html' in yml
    for href in ("index", "partners", "companies", "scenario", "methods", "limitations"):
        assert f"href: {href}.html" in yml
    assert "html-table-processing: none" in yml     # keeps data-source on the raw HTML tables


def test_direct_labels_are_pushed_apart_and_kept_above_zero():
    _need(_has_plotly(), "plotly not installed")
    from tariffstudy import plots
    ends = {"World": (2023, 3.53), "Korea": (2021, 0.06), "Canada": (2021, 0.04), "Mexico": (2021, 0.03)}
    got = {name: round(y, 6) for name, _, y in plots.label_positions(ends, gap=0.2)}
    # top-down: 3.53, then 0.06, -0.14, -0.34; the lowest is lifted to half a gap (0.10)
    # and the two above it to 0.30 and 0.50; World is far enough away to stay on its line.
    assert got == {"World": 3.53, "Korea": 0.5, "Canada": 0.3, "Mexico": 0.1}


def test_car_figure_has_one_bar_per_industry_with_the_svg_hover_text():
    _need(_has_plotly(), "plotly not installed")
    from tariffstudy import plots
    res = pd.DataFrame({"industry": ["Toys", "Autos", "Food"], "car": [-0.05, 0.02, 0.0],
                        "ci_low": [-0.08, -0.01, -0.02], "ci_high": [-0.02, 0.05, 0.02],
                        "t": [-3.0, 1.2, 0.0], "beta": [1.1, 1.3, 0.6]})
    fig = plots.car_figure(res, "t")
    bar = fig.data[0]
    assert list(bar.y) == ["Toys", "Food", "Autos"]          # sorted by CAR, as in the SVG
    assert list(bar.marker.color) == [report.NEG, report.POS, report.POS]
    assert list(bar.error_x.arrayminus) == pytest.approx([0.03, 0.02, 0.03])
    assert bar.hovertext[0] == "Toys: CAR -5.00% (95% CI -8.00% to -2.00%), t = -3.00, beta = 1.10"


def test_unknown_chart_name_raises(tmp_path):
    _need(_has_plotly(), "plotly not installed")
    with pytest.raises(KeyError):
        quarto_site.Charts(tmp_path).figure("pie:E01")


# ------------------------------------------------------------------ the rendered site

class _Collector(HTMLParser):
    """Our figures and tables in a Quarto page, with what is inside each figure."""

    def __init__(self):
        super().__init__()
        self.figures, self.tables, self.tagged_th = [], [], []
        self._in_figure = 0

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "figure":
            self.figures.append({**a, "plotly": False, "svg": False})
            self._in_figure += 1
        elif self._in_figure and tag == "div" and "plotly-graph-div" in (a.get("class") or ""):
            self.figures[-1]["plotly"] = True
        elif self._in_figure and tag == "svg":
            self.figures[-1]["svg"] = True
        if tag == "table":
            self.tables.append(a)
        if tag == "th" and "data-tag" in a:
            self.tagged_th.append(a["data-tag"])

    def handle_endtag(self, tag):
        if tag == "figure":
            self._in_figure -= 1


@pytest.fixture(scope="module")
def rendered(tmp_path_factory):
    _need(_has_plotly(), "plotly not installed")
    _need(_has_quarto(), "quarto not installed")
    static = tmp_path_factory.mktemp("static")
    pipeline.build(out=static, prefer_full=False)
    project = tmp_path_factory.mktemp("quarto")
    quarto_site.write_project(static=static, project=project)
    return static, quarto_site.render(project)


def test_every_figure_in_the_quarto_output_is_a_tagged_sourced_plotly_chart(rendered):
    static, out = rendered
    report_pages = {p.name for p in static.glob("*.html")}
    pages = sorted(out.glob("*.html"))
    assert {p.name for p in pages} == report_pages | {"methods.html", "limitations.html"}
    assert len(pages) == len(events.load()) + 4 + 2
    n_figures = 0
    for p in pages:
        c = _Collector()
        c.feed(p.read_text())
        if p.stem in quarto_site.PROSE_PAGES:
            assert not c.figures and not c.tables, p.name
            continue
        assert c.figures, p.name
        for f in c.figures:
            assert f.get("data-tag") in report.TAGS, p.name
            assert f.get("data-source"), p.name
            assert f["plotly"] and not f["svg"], (p.name, f.get("data-chart"))
        for t in c.tables:
            assert t.get("data-source"), p.name
        assert c.tagged_th and set(c.tagged_th) <= set(report.TAGS), p.name
        n_figures += len(c.figures)
    # 12 event charts; index: paths, all-industry CARs, tariff trend, dollar; 2 maps; 1 company chart; 3 scenarios
    assert n_figures == 12 + 4 + 2 + 1 + 3


def test_site_is_self_contained(rendered):
    _, out = rendered
    assert (out / quarto_site.PLOTLY_JS).stat().st_size > 1_000_000
    for name in ("car_results.csv", "scenario_results.csv", "partner_comparison.csv", "partner_map_join.csv"):
        assert (out / name).exists(), name           # the pages link to these
    page = (out / "index.html").read_text()
    assert "cdn.plot.ly" not in page and '<script src="plotly.min.js"></script>' in page


def test_plotly_charts_carry_the_report_numbers(rendered):
    static, out = rendered
    res = pd.read_csv(static / "car_results.csv")
    clths = res[(res.event_id == "E11") & (res.industry == "Clths")].iloc[0]
    page = (out / "E11.html").read_text()
    assert f"Clths: CAR {report.pct(clths.car)} (95% CI {report.pct(clths.ci_low)}" in page
    sc = (out / "scenario.html").read_text()
    tips = re.findall(r'\(hypothetical scenario\): covered import share', sc)
    scen = pd.read_csv(static / "scenario_results.csv")
    shown = scen[scen.exposure > 0].groupby("scenario_id").size().clip(upper=12)
    assert shown.to_dict() == {"S1": 12, "S2": 5, "S3": 2}
    assert len(tips) == 2 * shown.sum()   # one hover line on the range and one on the centre per industry
    # the partner map hover text is the same line as the SVG tooltip
    assert json.dumps("United States: the reporter") in (out / "partners.html").read_text()


def test_ci_builds_the_site_and_no_workflow_deploys_it():
    from tariffstudy import paths
    wf = paths.ROOT / ".github" / "workflows"
    ci = (wf / "ci.yml").read_text()
    assert re.search(r"^on:\n  push:\n  pull_request:", ci, re.M)
    assert '".[dev,site]"' in ci and "python -m tariffstudy site" in ci
    # the link check runs on the site CI just rendered
    assert ci.index("python -m tariffstudy site") < ci.index("python -m tariffstudy preview --no-build --check")
    # the README says the site is not deployed publicly, so ci.yml is the only workflow and nothing
    # in it can publish: no Pages workflow, no deploy action, no write permission
    assert sorted(p.name for p in wf.iterdir()) == ["ci.yml"]
    for word in ("deploy-pages", "upload-pages-artifact", "pages: write", "id-token: write", "gh-pages"):
        assert word not in ci, word
    assert re.search(r"^permissions:\n  contents: read\n", ci, re.M)
    assert quarto_site.PROJECT.relative_to(paths.ROOT).as_posix() == "site_quarto"
