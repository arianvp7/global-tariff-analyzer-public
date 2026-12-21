"""README images: screenshots of the rendered Quarto pages, of the web assistant and a terminal GIF of `tariffstudy ask`.

Run `python scripts/capture_docs.py` after `python -m tariffstudy build --extract-only` and
`python -m tariffstudy site`. It needs Google Chrome (or Chromium) and ffmpeg on the machine; neither is a
Python dependency. Pages are served from `site_quarto/_site` by the `tariffstudy preview` server on
127.0.0.1 and opened over HTTP in headless Chrome, so each screenshot is what a reader of the local preview
sees. The web assistant (`tariffstudy web`) is served the same way, on a free loopback port, and one
answer page is screenshotted. The GIF is not typed by hand: every assistant command is run for real, its output is
saved to `docs/images/assistant_session.txt` (a test checks it against the current code), and each frame
of the GIF is a terminal-styled HTML page of that text, screenshotted by Chrome and joined by ffmpeg.
"""

from __future__ import annotations

import html
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from . import paths, preview, webapp

IMAGES = paths.ROOT / "docs" / "images"
SITE = paths.ROOT / "site_quarto" / "_site"
TRANSCRIPT = IMAGES / "assistant_session.txt"
GIF = IMAGES / "assistant.gif"
DEMO_TRANSCRIPT = IMAGES / "demo_session.txt"
DEMO_GIF = IMAGES / "demo.gif"
DEMO_COMMAND = ["demo"]
DEMO_ROWS = 48  # the whole demo is 45 rows at 120 columns, so its last screen shows all of it


@dataclass(frozen=True)
class Page:
    file: str      # HTML file in site_quarto/_site
    image: str     # PNG written to docs/images
    height: int    # browser window height in pixels (width is WIDTH)
    alt: str       # alt text used in the README


WIDTH = 1280
PAGES = [
    Page("index.html", "site_findings.png", 1060,
         "Findings page: average CAR of high- and low-China-exposure industries, days -5 to +5 around the "
         "2025-04-02 reciprocal tariff order, with the placebo range in grey"),
    Page("partners.html", "site_partners.png", 900,
         "Partners page: map of 2024 US goods trade by partner, partners named in a country action outlined"),
    Page("companies.html", "site_companies.png", 900,
         "Companies page, built with the local Yahoo Finance download: 15 companies with their industry "
         "portfolio's CAR and their own stock's CAR in "
         "separate columns, and tariff sentences quoted from their 10-Ks"),
    Page("scenario.html", "site_scenario.png", 1500,
         "Scenarios page: what-if CAR ranges per industry for a proposed tariff, every number labelled hypothetical scenario"),
    Page("methods.html", "site_methods.png", 900,
         "Methods page: docs/HOW_IT_WORKS.md on the site, the event study explained step by step"),
]

# The web assistant's answer page in the README: a 2025 question answered from two Federal Register orders.
WEB_QUESTION = "What tariff applies to imported automobiles under the 2025 proclamation?"
WEB = Page("?q=" + WEB_QUESTION.replace(" ", "+").replace("?", "%3F"), "web_assistant.png", 1100,
           "Web assistant: the question on automobile tariffs answered with numbered passages quoted from the "
           "Federal Register, each linked to the official document and to its place in the cached text")

# Questions shown in the GIF: two answered from the Federal Register (2025 and 2018) and one refusal.
COMMANDS = [
    ["ask", "-k", "2", "What tariff applies to imported automobiles under the 2025 proclamation?"],
    ["ask", "-k", "1", "What duty rate applies to steel articles imported from China?"],
    ["ask", "What is the best pizza topping in Naples?"],
]
PROMPT = "$ "
COLS, ROWS = 120, 34
CHAR_PX, ROW_PX = 8.43, 19  # one cell of 14px Menlo, the font the frames ask for first


def shell_line(args: list[str]) -> str:
    """The command as typed at the prompt, quoting arguments that contain spaces."""
    words = ["python", "-m", "tariffstudy"] + [f'"{a}"' if " " in a else a for a in args]
    return " ".join(words)


# ---------------------------------------------------------------- terminal model

def wrap(text: str, cols: int = COLS) -> list[str]:
    """Split text into terminal rows: a line longer than `cols` continues on the next row, as a terminal
    without line editing would show it. An empty line is one empty row."""
    rows = []
    for line in text.split("\n"):
        line = line.expandtabs(8)
        if not line:
            rows.append("")
        while line:
            rows.append(line[:cols])
            line = line[cols:]
    return rows


def screen(rows: list[str], height: int = ROWS) -> list[str]:
    """The visible rows: the last `height`, padded with empty rows at the bottom while the screen is not full."""
    shown = rows[-height:]
    return shown + [""] * (height - len(shown))


@dataclass(frozen=True)
class Frame:
    text: str          # everything printed so far, including the prompt and typed command
    seconds: float     # how long the frame stays on screen
    cursor: bool       # draw a block cursor after the last character


def frames(session: list[tuple[str, str]], type_step: int = 8, out_step: int = 4, type_s: float = 0.07,
           out_s: float = 0.12, read_s: float = 4.0, start_s: float = 0.8) -> list[Frame]:
    """Plan the frames of a terminal session of (command line, output) pairs: the prompt waits, the command
    is typed `type_step` characters per frame, the output appears `out_step` rows per frame, and the finished
    answer stays `read_s` seconds before the next prompt. The last frame is the final screen."""
    out: list[Frame] = []
    done = ""
    for command, output in session:
        out.append(Frame(done + PROMPT, start_s, True))
        for n in range(type_step, len(command) + type_step, type_step):
            out.append(Frame(done + PROMPT + command[:n], type_s, True))
        done += PROMPT + command + "\n"
        lines = output.rstrip("\n").split("\n")
        for n in range(out_step, len(lines) + out_step, out_step):
            out.append(Frame(done + "\n".join(lines[:n]), out_s, False))
        done += "\n".join(lines) + "\n\n"
        out[-1] = Frame(out[-1].text, read_s, False)
    return out


def frame_html(frame: Frame, title: str = "tariffstudy ask", cols: int = COLS, rows: int = ROWS) -> str:
    """A terminal window as a standalone HTML page (no external files), sized in character cells."""
    visible = screen(wrap(frame.text, cols), rows)
    if frame.cursor:
        last = max(i for i, r in enumerate(visible) if r) if any(visible) else 0
        body = [html.escape(r) for r in visible]
        body[last] += '<span class="cur"> </span>'
    else:
        body = [html.escape(r) for r in visible]
    body = [b.replace(html.escape(PROMPT), f'<span class="ps">{html.escape(PROMPT)}</span>', 1)
            if b.startswith(html.escape(PROMPT)) else b for b in body]
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;background:#1e1e1e}}
.win{{display:inline-block;background:#1e1e1e}}
.bar{{height:28px;background:#323232;color:#bbb;font:13px -apple-system,Helvetica,Arial,sans-serif;
     line-height:28px;text-align:center;position:relative}}
.dots{{position:absolute;left:12px;top:9px}}
.dots i{{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:7px}}
pre{{margin:0;padding:10px 14px;color:#e6e6e6;font:14px/{ROW_PX}px Menlo,"DejaVu Sans Mono",monospace;
    width:{cols}ch;height:{rows * ROW_PX}px;overflow:hidden}}
.ps{{color:#7ec699}}
.cur{{background:#e6e6e6}}
</style></head><body><div class="win"><div class="bar"><span class="dots"><i style="background:#ff5f57"></i>\
<i style="background:#febc2e"></i><i style="background:#28c840"></i></span>{html.escape(title)}</div>
<pre>{chr(10).join(body)}</pre></div></body></html>
"""


# ---------------------------------------------------------------- tools

def find_chrome() -> str:
    for name in (os.environ.get("CHROME"), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                 "google-chrome", "google-chrome-stable", "chromium", "chromium-browser"):
        if name and (Path(name).exists() or shutil.which(name)):
            return shutil.which(name) or name
    raise SystemExit("Google Chrome or Chromium not found; set CHROME to its executable")


def find_ffmpeg() -> str:
    path = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if not path:
        raise SystemExit("ffmpeg not found; set FFMPEG to its executable")
    return path


def screenshot(chrome: str, url: str, out: Path, width: int, height: int, wait_ms: int, profile: Path) -> None:
    """One headless Chrome screenshot of `url` at width x height pixels, after `wait_ms` of page time
    (enough for the Plotly charts to draw)."""
    subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                    "--no-default-browser-check", f"--user-data-dir={profile}", f"--window-size={width},{height}",
                    "--force-device-scale-factor=1", f"--virtual-time-budget={wait_ms}", f"--screenshot={out}",
                    url], check=True, capture_output=True, timeout=120)
    if not out.exists():
        raise RuntimeError(f"Chrome wrote no screenshot of {url}")


# ---------------------------------------------------------------- outputs

NO_OWN_STOCK = ("companies.html has no Own stock CAR column, so it was built without the Yahoo Finance download, "
                "and the README caption of site_companies.png describes that column; run `python -m tariffstudy "
                "fetch --stocks`, then `build --extract-only` and `site` again")


def has_own_stock_cars(site: Path = SITE) -> bool:
    """True when the rendered companies page carries own-stock CARs, which only the local Yahoo download gives."""
    return "Own stock CAR" in (site / "companies.html").read_text(encoding="utf-8")


def capture_pages(chrome: str, work: Path, site: Path = SITE) -> list[Path]:
    missing = [p.file for p in PAGES if not (site / p.file).exists()]
    if missing:
        raise SystemExit(f"{', '.join(missing)} not in {site}; run `python -m tariffstudy site` first")
    if not has_own_stock_cars(site):
        raise SystemExit(NO_OWN_STOCK)
    written = []
    with preview.running(site) as url:
        print(f"serving {site.relative_to(paths.ROOT)} at {url}")
        for p in PAGES:
            out = IMAGES / p.image
            screenshot(chrome, url + p.file, out, WIDTH, p.height, 8000, work / "profile-pages")
            written.append(out)
    return written


def capture_web(chrome: str, work: Path) -> Path:
    out = IMAGES / WEB.image
    with webapp.running() as url:
        print(f"serving the web assistant at {url}")
        screenshot(chrome, url + WEB.file, out, WIDTH, WEB.height, 1000, work / "profile-web")
    return out


def run_session(commands: list[list[str]] = COMMANDS) -> list[tuple[str, str]]:
    """Run each command as a user would and keep what it printed."""
    session = []
    for args in commands:
        done = subprocess.run([sys.executable, "-m", "tariffstudy", *args], capture_output=True, text=True,
                              check=True, cwd=paths.ROOT, env={**os.environ, "COLUMNS": str(COLS)})
        session.append((shell_line(args), done.stdout))
    return session


def transcript(session: list[tuple[str, str]]) -> str:
    return "".join(f"{PROMPT}{cmd}\n{out.rstrip(chr(10))}\n\n" for cmd, out in session)


def demo_frames(session: list[tuple[str, str]]) -> list[Frame]:
    """The demo GIF: two output rows per frame, so each step can be read as it appears, and 10 s on the end."""
    return frames(session, out_step=2, out_s=0.35, read_s=10.0)


def capture_gif(chrome: str, ffmpeg: str, session: list[tuple[str, str]], work: Path, out: Path = GIF,
                plan: list[Frame] | None = None, title: str = "tariffstudy ask", rows: int = ROWS) -> Path:
    plan = frames(session) if plan is None else plan
    pngs = []
    for i, f in enumerate(plan):
        page = work / f"frame{i:03d}.html"
        page.write_text(frame_html(f, title=title, rows=rows), encoding="utf-8")
        pngs.append(work / f"frame{i:03d}.png")
    # the window: COLS cells + 2 x 14px padding wide, a 28px title bar + 2 x 10px padding + rows rows high
    width, height = round(COLS * CHAR_PX) + 28, 28 + 20 + rows * ROW_PX

    def shoot(i: int) -> None:
        screenshot(chrome, (work / f"frame{i:03d}.html").as_uri(), pngs[i], width, height, 200,
                   work / f"profile-{i % 6}")

    for start in range(0, len(plan), 6):  # six Chrome processes at a time, one profile each
        with ThreadPoolExecutor(6) as pool:
            list(pool.map(shoot, range(start, min(start + 6, len(plan)))))
    concat = work / "frames.txt"
    lines = []
    for png, f in zip(pngs, plan):
        lines += [f"file '{png}'", f"duration {f.seconds}"]
    lines.append(f"file '{pngs[-1]}'")  # the concat demuxer drops the last duration without this
    concat.write_text("\n".join(lines) + "\n")
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(concat),
                    "-vf", "fps=15,split[a][b];[a]palettegen=max_colors=64:stats_mode=diff[p];"
                           "[b][p]paletteuse=dither=none:diff_mode=rectangle",
                    "-loop", "0", str(out)], check=True)
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=["pages", "web", "gif", "demo"],
                        help="capture only the site pages, only the web assistant, only the assistant GIF or "
                             "only the demo GIF")
    args = parser.parse_args(argv)
    IMAGES.mkdir(parents=True, exist_ok=True)
    chrome = find_chrome()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if args.only in (None, "pages"):
            for p in capture_pages(chrome, work):
                print(f"wrote {p.relative_to(paths.ROOT)}")
        if args.only in (None, "web"):
            print(f"wrote {capture_web(chrome, work).relative_to(paths.ROOT)}")
        if args.only in (None, "gif"):
            ffmpeg = find_ffmpeg()
            session = run_session()
            TRANSCRIPT.write_text(transcript(session), encoding="utf-8")
            print(f"wrote {TRANSCRIPT.relative_to(paths.ROOT)}")
            gif = capture_gif(chrome, ffmpeg, session, work)
            print(f"wrote {gif.relative_to(paths.ROOT)} ({len(frames(session))} frames, "
                  f"{sum(f.seconds for f in frames(session)):.1f} s, {gif.stat().st_size / 1024:.0f} KB)")
        if args.only in (None, "demo"):
            ffmpeg = find_ffmpeg()
            session = run_session([DEMO_COMMAND])
            DEMO_TRANSCRIPT.write_text(transcript(session), encoding="utf-8")
            print(f"wrote {DEMO_TRANSCRIPT.relative_to(paths.ROOT)}")
            plan = demo_frames(session)
            gif = capture_gif(chrome, ffmpeg, session, work, out=DEMO_GIF, plan=plan, title="tariffstudy demo",
                              rows=DEMO_ROWS)
            print(f"wrote {gif.relative_to(paths.ROOT)} ({len(plan)} frames, "
                  f"{sum(f.seconds for f in plan):.1f} s, {gif.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
