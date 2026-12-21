"""README images: the terminal model behind the GIF, the transcript it shows, and the committed files.

The capture itself needs Chrome and ffmpeg and is not run here; these tests check the parts that decide
what the images show, by hand-worked examples and against the committed files.
"""

import struct

import pytest

from tariffstudy import capture as C
from tariffstudy import cli, paths

# ---------------------------------------------------------------- terminal model


def test_wrap_continues_long_lines_on_the_next_row():
    assert C.wrap("abcdefg", cols=3) == ["abc", "def", "g"]
    assert C.wrap("abc", cols=3) == ["abc"]                 # exactly full: no empty continuation row
    assert C.wrap("a\n\nb", cols=3) == ["a", "", "b"]       # an empty line is one empty row
    assert C.wrap("", cols=3) == [""]
    assert C.wrap("\tx", cols=20) == ["        x"]           # tabs to 8 columns, as a terminal shows them


def test_screen_keeps_the_last_rows_like_a_scrolling_terminal():
    assert C.screen(["1", "2", "3"], height=2) == ["2", "3"]
    assert C.screen(["1"], height=3) == ["1", "", ""]


def test_frame_plan_types_the_command_then_prints_the_output():
    session = [("ab cd", "x\ny\nz\n")]
    plan = C.frames(session, type_step=2, out_step=2, type_s=0.1, out_s=0.2, read_s=3.0, start_s=1.0)
    assert [f.text for f in plan] == [
        "$ ",                       # empty prompt
        "$ ab", "$ ab c", "$ ab cd",  # 2 characters per frame; the last frame has the whole command
        "$ ab cd\nx\ny", "$ ab cd\nx\ny\nz",  # 2 output rows per frame
    ]
    assert [f.cursor for f in plan] == [True] * 4 + [False] * 2
    # 1.0 + 3 x 0.1 + 0.2, and the finished answer stays 3.0 s instead of 0.2
    assert [f.seconds for f in plan] == [1.0, 0.1, 0.1, 0.1, 0.2, 3.0]
    assert sum(f.seconds for f in plan) == pytest.approx(4.5)


def test_second_command_starts_below_the_first_answer():
    plan = C.frames([("a", "1"), ("b", "2")], type_step=5, out_step=5)
    assert plan[-1].text == "$ a\n1\n\n$ b\n2"
    assert plan[3].text == "$ a\n1\n\n$ "


def test_frame_html_escapes_output_and_draws_the_cursor_only_while_typing():
    page = C.frame_html(C.Frame("$ ask <x> & y", 1.0, True), cols=40, rows=3)
    assert "&lt;x&gt; &amp; y" in page and "<x>" not in page
    assert '<span class="cur"> </span>' in page
    assert "width:40ch" in page
    assert '<span class="cur">' not in C.frame_html(C.Frame("done", 1.0, False), cols=40, rows=3)


def test_shell_line_quotes_arguments_with_spaces():
    assert C.shell_line(["ask", "-k", "2", "What tariff?"]) == 'python -m tariffstudy ask -k 2 "What tariff?"'


# ---------------------------------------------------------------- committed files


def test_transcript_is_what_the_assistant_prints_now(capsys):
    """The GIF is drawn from docs/images/assistant_session.txt; it must still be the code's real output."""
    session = []
    for args in C.COMMANDS:
        assert cli.main(args) == 0
        session.append((C.shell_line(args), capsys.readouterr().out))
    assert C.transcript(session) == C.TRANSCRIPT.read_text(encoding="utf-8")


def test_gif_shows_federal_register_citations_and_a_refusal():
    text = C.TRANSCRIPT.read_text(encoding="utf-8")
    assert "Federal Register: 90 FR 14705 (FR Doc. 2025-05930)" in text
    assert "Federal Register: 83 FR 11625 (FR Doc. 2018-05478)" in text
    assert "No passage in the corpus answers this." in text


def png_size(path):
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", head[16:24])


def gif_size(path):
    head = path.read_bytes()[:10]
    assert head[:6] == b"GIF89a"
    return struct.unpack("<HH", head[6:10])


def test_images_exist_at_the_capture_size_and_are_in_the_readme():
    readme = (paths.ROOT / "docs" / "EVENT_STUDY.md").read_text(encoding="utf-8")
    # the pictures of the tools beside the study (web assistant, scenarios) are on docs/SIDE_TOOLS.md
    side = (paths.ROOT / "docs" / "SIDE_TOOLS.md").read_text(encoding="utf-8")
    for p in C.PAGES + [C.WEB]:
        path = C.IMAGES / p.image
        assert png_size(path) == (C.WIDTH, p.height), p.image
        assert f"![{p.alt}](docs/images/{p.image})" in readme or f"![{p.alt}](images/{p.image})" in side
    for image in ("site_findings.png", "site_partners.png", "site_companies.png", "site_methods.png"):
        assert f"](docs/images/{image})" in readme, image
    for image in ("web_assistant.png", "site_scenario.png", "assistant.gif"):
        assert f"](images/{image})" in side, image
    width, height = gif_size(C.GIF)
    assert (width, height) == (round(C.COLS * C.CHAR_PX) + 28, 28 + 20 + C.ROWS * C.ROW_PX)
    assert "](docs/images/assistant.gif)" in readme
    assert "scripts/capture_docs.py" in readme


def test_companies_screenshot_refuses_a_page_built_without_the_yahoo_download(tmp_path):
    # The caption of site_companies.png describes the own-stock column, which only the local Yahoo
    # download gives; a site built from the committed extract and Comtrade alone, as in CI, lacks it.
    for p in C.PAGES:
        (tmp_path / p.file).write_text("<th>Industry CAR E11</th>", encoding="utf-8")
    assert not C.has_own_stock_cars(tmp_path)
    with pytest.raises(SystemExit) as stop:
        C.capture_pages("chrome-not-started", tmp_path, site=tmp_path)
    assert str(stop.value) == C.NO_OWN_STOCK and "fetch --stocks" in C.NO_OWN_STOCK
    (tmp_path / "companies.html").write_text("<th>Own stock CAR E11</th>", encoding="utf-8")
    assert C.has_own_stock_cars(tmp_path)
    companies = next(p for p in C.PAGES if p.file == "companies.html")
    assert "Yahoo Finance download" in companies.alt
