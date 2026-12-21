"""The README's Results section quotes results.md exactly.

results.md is written by `python -m tariffstudy results` (see test_results.py).
Here, without running anything: every table row of the README's Results
section must be a line of results.md, and every percentage in its prose must
appear in results.md. Paragraphs about how the tests check the code (they
start with "Hand checks", "Tests", "A synthetic test" or a path under tests/)
and code blocks are left out, because their numbers are worked examples, not
results. The benchmark that follows the Results section has its own source,
bench/results.json.
"""

import re

from tariffstudy import paths

README = paths.ROOT / "docs" / "EVENT_STUDY.md"
RESULTS = paths.ROOT / "results.md"
TEST_NOTES = ("Hand checks", "Tests", "A synthetic test", "`tests/")
PERCENT = re.compile(r"(?<![\w.])[+-]?(\d[\d,]*(?:\.\d+)?%)")


def results_section(text: str) -> str:
    start = text.index("\n## Results\n")
    end = text.index("\n**Benchmark**", start)
    return text[start:end]


def paragraphs(section: str) -> list[str]:
    """Prose blocks (bullets and paragraphs) outside code fences and tables."""
    blocks, cur, fenced = [], [], False
    for line in section.splitlines():
        if line.startswith("```"):
            fenced = not fenced
            continue
        if fenced or line.startswith("|"):
            continue
        if not line.strip() or line.startswith("- "):
            if cur:
                blocks.append(" ".join(cur))
            cur = [line[2:]] if line.startswith("- ") else []
        else:
            cur.append(line.strip())
    if cur:
        blocks.append(" ".join(cur))
    return [b for b in blocks if b.strip()]


def test_percent_pattern():
    found = [m.group(1) for m in PERCENT.finditer("fell 1.35% and -0.57% (95% CI), not v2.5% or 12%")]
    assert found == ["1.35%", "0.57%", "95%", "12%"]


def test_paragraphs_skip_code_and_tables():
    sec = "Intro line\nwraps here.\n\n| a | 1% |\n\n```\nx 9%\n```\n- bullet 2%\n  goes on\n- Tests 3%\n"
    assert paragraphs(sec) == ["Intro line wraps here.", "bullet 2% goes on", "Tests 3%"]


def test_every_readme_table_row_is_in_results_md():
    lines = set(RESULTS.read_text().splitlines())
    rows = [line for line in results_section(README.read_text()).splitlines() if line.startswith("|")]
    assert len(rows) > 100
    missing = [r for r in rows if r not in lines]
    assert not missing, "README table rows not in results.md (rerun `python -m tariffstudy results`):\n" + \
        "\n".join(missing)


def test_every_readme_percentage_is_in_results_md():
    res = RESULTS.read_text()
    have = {m.group(1) for m in PERCENT.finditer(res)}
    missing = []
    for block in paragraphs(results_section(README.read_text())):
        if block.startswith(TEST_NOTES):
            continue
        for m in PERCENT.finditer(block):
            if m.group(1) not in have:
                missing.append(f"{m.group(0)} in: {block[:80]}...")
    assert not missing, "\n".join(missing)


def test_readme_names_the_command_and_the_data():
    sec = results_section(README.read_text())
    assert "python -m tariffstudy results" in sec
    head = RESULTS.read_text().split("\n## ")[0]
    vintage = re.search(r"built from the (\d{6}) CRSP database, (\S+) to (\S+) \(", head)
    assert vintage, "results.md was not made from the full French files"
    assert f"built from the {vintage.group(1)} CRSP database" in sec
    assert f"{vintage.group(2)} to {vintage.group(3)}" in sec


# ---------------------------------------------------------------- the tools beside the study

SIDE = paths.ROOT / "docs" / "SIDE_TOOLS.md"


def side_results(text: str) -> str:
    """The "### Results" parts of docs/SIDE_TOOLS.md (research assistant, what-if scenarios)."""
    parts = re.findall(r"^### Results\n(.*?)(?=^#{2,3} )", text, flags=re.M | re.S)
    return "\n".join(parts)


def readme_side_section(text: str) -> str:
    start = text.index("\n## Tools beside the study\n")
    return text[start:text.index("\n## ", start + 1)]


def test_side_results_finds_both_parts():
    text = "## A\n### Results\n| a |\n### Commands\nx\n## B\n### Results\n| b |\n## C\n"
    assert side_results(text) == "| a |\n\n| b |\n"


def test_the_side_tools_results_are_out_of_the_readme_results():
    sec = results_section(README.read_text())
    assert "**Research assistant**" not in sec and "**What-if scenarios**" not in sec
    side = side_results(SIDE.read_text())
    assert "**Research assistant**" in side and "**What-if scenarios**" in side


def test_every_side_tools_table_row_is_in_results_md():
    lines = set(RESULTS.read_text().splitlines())
    rows = [line for line in side_results(SIDE.read_text()).splitlines() if line.startswith("|")]
    assert len(rows) > 20
    missing = [r for r in rows if r not in lines]
    assert not missing, "docs/SIDE_TOOLS.md table rows not in results.md:\n" + "\n".join(missing)


def test_every_side_tools_percentage_is_in_results_md():
    res = RESULTS.read_text()
    have = {m.group(1) for m in PERCENT.finditer(res)}
    missing = []
    for text in (side_results(SIDE.read_text()), readme_side_section(README.read_text())):
        for block in paragraphs(text):
            if block.startswith(TEST_NOTES):
                continue
            missing += [f"{m.group(0)} in: {block[:80]}..." for m in PERCENT.finditer(block) if m.group(1) not in have]
    assert not missing, "\n".join(missing)
