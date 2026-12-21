"""The published report: a Quarto website with interactive Plotly charts.

`tariffstudy build` writes the static pages and CSVs into site/. This module
turns them into a Quarto project:

* every report page (findings, the 12 event pages, partners with the map and
  country comparison, companies, scenarios) becomes a .qmd page holding the
  page's HTML as a raw block, so text, tables, tags and sources are the same
  as in the static report;
* every SVG chart, found by the `data-chart` name on its <figure>, is replaced
  by the Plotly version of the same chart (plots.py), drawn from the CSVs the
  build wrote and the committed extract. The <figure> keeps its data-tag and
  data-source attributes and its caption;
* methods.qmd is docs/HOW_IT_WORKS.md and limitations.qmd the Limitations and
  Data credits sections of the README, so the site and the repo say the same.

Plotly's JavaScript is copied into the site once, so the pages need no CDN.
`quarto render` then writes the website to <project>/_site, which
`tariffstudy preview` serves on 127.0.0.1. No workflow publishes it.
"""

from __future__ import annotations

import html
import json
import os
import posixpath
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from . import fred, partner_page, paths
from .kinds import KEY_CSS

PROJECT = paths.ROOT / "site_quarto"
PLOTLY_JS = "plotly.min.js"
PROSE_PAGES = ("methods", "limitations")   # Markdown pages: no figures, no data tables
SITE_TITLE = "US tariff announcements and industry stock returns"

FIGURE_SVG = re.compile(r'(<figure\b[^>]*\bdata-chart="([^"]+)"[^>]*>)\s*<svg\b.*?</svg>', re.S)

CSS = """
.tag{display:inline-block;font-size:11px;padding:1px 6px;border-radius:8px;border:1px solid #999;color:#444;margin-left:6px;vertical-align:middle;font-weight:normal}
.finding{background:#f4f6f8;border-left:4px solid #666;padding:10px 14px;margin:12px 0}
.sub{color:#666}
table{border-collapse:collapse;font-size:13px;width:100%;margin-bottom:1rem}
th,td{padding:4px 8px;border-bottom:1px solid #e3e3e3;text-align:left;vertical-align:top}
td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
figure{margin:12px 0}figcaption{font-size:12px;color:#666;margin-top:4px}
.nw{white-space:nowrap}
""" + KEY_CSS + "\n"


class Charts:
    """Builds the Plotly figure for a chart name, from a `tariffstudy build` output directory."""

    def __init__(self, static: Path, extract_dir: Path = paths.EXTRACT):
        self.static, self.extract_dir = static, extract_dir
        self._csv: dict[str, pd.DataFrame] = {}
        self._view = None

    def csv(self, name: str, **kw) -> pd.DataFrame:
        if name not in self._csv:
            self._csv[name] = pd.read_csv(self.static / name, **kw)
        return self._csv[name]

    def days(self) -> pd.DataFrame:
        return self.csv("event_days.csv", dtype={"day0": str}).set_index("event_id")

    def view(self):
        if self._view is None:
            self._view = partner_page.build(self.extract_dir)
        return self._view

    def figure(self, chart: str):
        from . import plots   # Plotly is needed only for the site

        kind, _, key = chart.partition(":")
        if kind == "car":
            res = self.csv("car_results.csv")
            d = self.days().loc[key]
            return plots.car_figure(res[res.event_id == key],
                                    f"{key}: cumulative abnormal return by industry, days {d.window} from {d.day0}")
        if kind == "paths":
            p = self.csv("spread_paths.csv")
            d = self.days().loc[key]
            return plots.path_figure(p[p.event_id == key], f"{key}: average CAR of high- and low-exposure "
                                     f"industries, days -5 to +5 around {d.day0}", self.csv("placebo_band.csv"))
        if kind == "tariff_trend":
            tr = self.csv("tariff_trend.csv", index_col="year")
            return plots.trend_figure(tr, f"US simple average tariff, all goods, {tr.index.min()}-{tr.index.max()}")
        if kind == "dollar":
            return plots.dollar_figure(fred.load(self.extract_dir), self.days().day0.to_dict(),
                                       "Nominal broad dollar index (January 2006 = 100), daily; "
                                       "dotted lines are event days")
        if kind == "map":
            layer = {"trade": partner_page.trade_layer, "share": partner_page.share_layer}[key](self.view())
            return plots.map_figure(self.view(), layer)
        if kind == "us_share":
            return plots.us_share_figure(self.csv("company_profiles.csv"),
                                         "Share of revenue from the United States, latest 10-K")
        if kind == "scenario":
            sc = self.csv("scenario_results.csv")
            rows = sc[(sc.scenario_id == key) & (sc.exposure > 0)].sort_values("industry_rank").head(12)
            return plots.scenario_figure(rows, f"{key}: projected CAR range, {len(rows)} most exposed "
                                               f"industries (hypothetical scenario)")
        raise KeyError(f"no Plotly version of chart {chart!r}")


def plotly_div(fig, chart: str) -> str:
    """The figure as a <div> plus script, with a fixed id so the output is the same on every build."""
    div_id = "chart-" + re.sub(r"[^A-Za-z0-9]+", "-", chart)
    return fig.to_html(full_html=False, include_plotlyjs=False, div_id=div_id,
                       config={"displaylogo": False, "responsive": True})


def swap_charts(page_html: str, make) -> tuple[str, list[str]]:
    """Replace the SVG inside every named <figure> with `make(chart_name)`; return the page and the names."""
    names: list[str] = []

    def sub(m: re.Match) -> str:
        names.append(m.group(2))
        return m.group(1) + make(html.unescape(m.group(2)))

    return FIGURE_SVG.sub(sub, page_html), names


def body_and_title(page_html: str) -> tuple[str, str]:
    title = re.search(r"<title>(.*?)</title>", page_html, re.S)
    body = re.search(r"<body>(.*)</body>", page_html, re.S)
    if not (title and body):
        raise ValueError("not a report page: no <title> or <body>")
    return body.group(1).strip(), html.unescape(title.group(1))


def qmd(page_html: str, make) -> tuple[str, list[str]]:
    """One static report page as a Quarto page: front matter plus the body as a raw HTML block."""
    body, title = body_and_title(page_html)
    body, names = swap_charts(body, make)
    if "<svg" in body:
        raise ValueError(f"{title}: a chart without a data-chart name has no Plotly version")
    script = f'<script src="{PLOTLY_JS}"></script>\n' if names else ""
    return (f"---\npagetitle: {json.dumps(title)}\n---\n\n```{{=html}}\n{script}{body}\n```\n", names)


def markdown_section(text: str, heading: str) -> str:
    """A '## heading' section of a Markdown file, up to the next '## ' heading."""
    m = re.search(rf"^## {re.escape(heading)}\n(.*?)(?=^## |\Z)", text, re.S | re.M)
    if not m:
        raise ValueError(f"no section '## {heading}'")
    return m.group(1).strip()


REPO_BLOB = "https://github.com/arianvp7/tariff-event-study/blob/main/"
RELATIVE_LINK = re.compile(r"\]\((?!https?://|mailto:|#)([^)\s]+)\)")


def repo_links(text: str, folder: str) -> str:
    """Markdown links relative to `folder` of the repository (e.g. `docs` for docs/HOW_IT_WORKS.md) rewritten
    to the file on GitHub. The site has no copy of results.md or docs/DATA.md, so a relative link would
    answer 404 there."""
    def to_repo(m: re.Match) -> str:
        target = posixpath.normpath(posixpath.join(folder, m.group(1)))
        if target.startswith(".."):
            raise ValueError(f"link {m.group(1)!r} leaves the repository")
        return f"]({REPO_BLOB}{target})"
    return RELATIVE_LINK.sub(to_repo, text)


def prose_pages(root: Path = paths.ROOT) -> dict[str, str]:
    how = (root / "docs" / "HOW_IT_WORKS.md").read_text()
    how = repo_links(re.sub(r"\A# .*\n", "", how).strip(), "docs")
    readme = (root / "docs" / "EVENT_STUDY.md").read_text()
    lim = repo_links(markdown_section(readme, "Limitations"), ".")
    credits = repo_links(markdown_section(readme, "Data credits"), ".")
    return {
        "methods": f'---\ntitle: "Methods"\n---\n\n{how}\n',
        "limitations": f'---\ntitle: "Limitations"\n---\n\n{lim}\n\n## Data credits\n\n{credits}\n',
    }


def quarto_yml(events: pd.DataFrame) -> str:
    q = json.dumps
    ev = "\n".join(f"          - text: {q(f'{r.event_id} {r.day0}: {r.label}')}\n            href: {r.event_id}.html"
                   for r in events.itertuples())
    return f"""project:
  type: website
  output-dir: _site
  resources:
    - {PLOTLY_JS}
    - "*.csv"

website:
  title: {q("Tariff event study")}
  page-navigation: false
  navbar:
    left:
      - text: Findings
        href: index.html
      - text: Events
        menu:
{ev}
      - text: Partners and map
        href: partners.html
      - text: Companies
        href: companies.html
      - text: Scenarios
        href: scenario.html
      - text: Methods
        href: methods.html
      - text: Limitations
        href: limitations.html
  page-footer:
    center: {q("Built from public data (French Data Library, Federal Register, UN Comtrade, WITS/TRAINS, FRED, Natural Earth, SEC EDGAR). Every figure is labelled historical result, statistical estimate or hypothetical scenario; this is not a stock prediction system.")}

format:
  html:
    theme: default
    css: styles.css
    page-layout: full
    toc: false
    html-table-processing: none
    anchor-sections: false
"""


def write_project(static: Path = paths.SITE, project: Path = PROJECT, extract_dir: Path = paths.EXTRACT,
                  root: Path = paths.ROOT) -> list[Path]:
    """Write the Quarto project from a `tariffstudy build` output directory."""
    import plotly.offline

    pages = sorted(static.glob("*.html"))
    if not (static / "index.html").exists():
        raise FileNotFoundError(f"{static}/index.html not found: run `tariffstudy build` first")
    project.mkdir(parents=True, exist_ok=True)
    for old in project.glob("*.qmd"):
        old.unlink()
    charts = Charts(static, extract_dir)
    written = []
    for p in pages:
        text, _ = qmd(p.read_text(), lambda name: plotly_div(charts.figure(name), name))
        out = project / f"{p.stem}.qmd"
        out.write_text(text)
        written.append(out)
    for name, text in prose_pages(root).items():
        out = project / f"{name}.qmd"
        out.write_text(text)
        written.append(out)
    for c in sorted(static.glob("*.csv")):
        shutil.copyfile(c, project / c.name)
    (project / PLOTLY_JS).write_text(plotly.offline.get_plotlyjs())
    (project / "styles.css").write_text(CSS.lstrip())
    (project / "_quarto.yml").write_text(quarto_yml(charts.days().reset_index()))
    written += [project / "_quarto.yml", project / "styles.css", project / PLOTLY_JS]
    return written


def quarto_command() -> str:
    """The quarto executable: $QUARTO, then PATH, then next to this Python (pip install quarto-cli)."""
    for c in (os.environ.get("QUARTO"), shutil.which("quarto"), str(Path(sys.executable).parent / "quarto")):
        if c and Path(c).exists():
            return c
    raise FileNotFoundError("quarto not found: pip install -e '.[site]' or install Quarto from quarto.org")


def render(project: Path = PROJECT) -> Path:
    subprocess.run([quarto_command(), "render", str(project), "--quiet"], check=True)
    return project / "_site"
