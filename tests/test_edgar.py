import gzip
import json

import pandas as pd
import pytest

from tariffstudy import edgar, fetch, paths

# ---------------------------------------------------------------- User-Agent and requests


def test_user_agent_needs_a_name_and_an_email():
    assert edgar.user_agent({"SEC_USER_AGENT": " Jane Doe jane.doe@example.com "}) == "Jane Doe jane.doe@example.com"
    for bad in ({}, {"SEC_USER_AGENT": ""}, {"SEC_USER_AGENT": "Jane Doe"},
                {"SEC_USER_AGENT": "jane.doe@example.com"}):
        with pytest.raises(edgar.EdgarError, match="SEC_USER_AGENT"):
            edgar.user_agent(bad)


class _Resp:
    def __init__(self, body, gz=False):
        self.body = gzip.compress(body) if gz else body
        self.headers = {"Content-Encoding": "gzip"} if gz else {}

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_client_sends_the_declared_agent_and_spaces_requests():
    seen, sleeps, now = [], [], [100.0]

    def opener(req, timeout):
        seen.append((req.full_url, req.get_header("User-agent"), now[0]))
        return _Resp(b'{"ok": 1}', gz=len(seen) == 2)

    def sleep(s):
        sleeps.append(s)
        now[0] += s

    c = edgar.SecClient("Jane Doe jane.doe@example.com", pause=0.2, opener=opener,
                        clock=lambda: now[0], sleep=sleep)
    assert c.get("https://data.sec.gov/a") == b'{"ok": 1}'
    now[0] += 0.05  # the second request comes 0.05 s later, so the client waits 0.15 s
    assert c.get("https://data.sec.gov/b") == b'{"ok": 1}'  # gzip body is decompressed
    assert [s[1] for s in seen] == ["Jane Doe jane.doe@example.com"] * 2
    assert sleeps == [pytest.approx(0.15)]
    assert seen[1][2] - seen[0][2] == pytest.approx(0.2)


def test_fetch_refuses_to_start_without_a_user_agent(monkeypatch, tmp_path):
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(edgar.EdgarError):
        edgar.fetch_filings(extract_dir=tmp_path, raw_dir=tmp_path, manifest=tmp_path / "m.json")
    assert not (tmp_path / "m.json").exists()


# ---------------------------------------------------------------- submissions


def _submissions():
    return {"cik": "0000000042", "name": "Demo Corp", "sic": "3944", "sicDescription": "Games,  Toys",
            "fiscalYearEnd": "1231", "filings": {"recent": {
                "form": ["10-K", "10-K/A", "10-Q", "10-K", "10-K"],
                "accessionNumber": ["0000000042-26-000020", "0000000042-26-000010", "0000000042-25-000030",
                                    "0000000042-25-000005", "0000000042-24-000004"],
                "filingDate": ["2026-11-20", "2026-03-01", "2025-11-01", "2025-02-20", "2024-02-21"],
                "reportDate": ["2026-09-30", "2025-12-31", "2025-09-30", "2024-12-31", "2023-12-31"],
                "primaryDocument": ["d26.htm", "a26.htm", "q.htm", "d25.htm", "d24.htm"]}}}


def test_latest_10k_ignores_amendments_and_filings_after_the_cutoff():
    k = edgar.latest_10k(_submissions(), cutoff="2026-10-31")
    # The 2026-11-20 10-K is after the cutoff and the 2026-03-01 filing is a 10-K/A.
    assert k["accession"] == "0000000042-25-000005" and k["primary_document"] == "d25.htm"
    assert edgar.latest_10k(_submissions(), cutoff="2026-12-31")["accession"] == "0000000042-26-000020"
    with pytest.raises(edgar.EdgarError):
        edgar.latest_10k(_submissions(), cutoff="2020-01-01")


def test_filing_url_drops_dashes_and_leading_zeros():
    assert (edgar.filing_url(320193, "0000320193-25-000079", "aapl-20250927.htm")
            == "https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/aapl-20250927.htm")


# ---------------------------------------------------------------- text


HTML = """<html><head><title>t</title><style>p{color:red}</style></head><body>
<div style="display:none"><ix:header><ix:hidden>dei:Secret 123</ix:hidden></ix:header></div>
<p>Item&#160;1A.</p><p>Risk&nbsp;Factors</p>
<p><span>Tariffs</span> on imports from the U.S. and China   raise our costs.
New tariffs cost us $12 million in 2025. Demand fell.</p>
<table><tr><td>Net sales</td><td>$</td><td>1,234</td></tr><tr><td>Other</td><td>5</td></tr></table>
<p>Item 1B. Unresolved Staff Comments</p><br/><p>None.</p>
</body></html>"""


def test_html_to_text_drops_hidden_parts_and_keeps_rows_on_one_line():
    text = edgar.html_to_text(HTML)
    assert text.splitlines() == [  # the <head> (title "t", style) is dropped
        "Item 1A.",
        "Risk Factors",
        "Tariffs on imports from the U.S. and China raise our costs. "
        "New tariffs cost us $12 million in 2025. Demand fell.",
        "Net sales $ 1,234",
        "Other 5",
        "Item 1B. Unresolved Staff Comments",
        "None.",
    ]
    assert "Secret" not in text and "color" not in text


def test_sentences_do_not_break_after_abbreviations():
    line = ("Apple Inc. sells in the U.S. and China. Tariffs (e.g. Section 301) rose 25%. "
            "“Quoted.” Next one? Yes.")
    assert edgar.sentences(line) == ["Apple Inc. sells in the U.S. and China.",
                                     "Tariffs (e.g. Section 301) rose 25%.", "“Quoted.”", "Next one?", "Yes."]
    # A known limit: a sentence that ends in "U.S." is joined to the next one.
    assert edgar.sentences("Sold in the U.S. Tariffs rose.") == ["Sold in the U.S. Tariffs rose."]


def test_risk_factor_span_skips_the_table_of_contents():
    lines = ["Item 1A.", "Item 1B.", "Item 2.", "Business", "ITEM 1A.", "RISK FACTORS", "a", "b", "c",
             "ITEM 1B.", "x", "Item 2. Properties"]
    # TOC span is lines 0-1 (length 1); the body runs from line 4 to the Item 1B heading on line 9.
    assert edgar.risk_factor_span(lines) == (4, 9)
    assert edgar.risk_factor_span(["no headings here"]) is None


def test_tariff_text_counts_and_quotes_by_hand():
    t = edgar.tariff_text(edgar.html_to_text(HTML))
    # Two tariff sentences, both inside Item 1A (lines 0-5 of the text). The first has no
    # figure, the second has $12 million: it is a risk quote (Item 1A comes first) and is
    # not repeated among the quantified quotes.
    assert (t.sentences, t.risk_sentences, t.risk_found) == (2, 2, True)
    assert t.risk_quotes == ["Tariffs on imports from the U.S. and China raise our costs.",
                             "New tariffs cost us $12 million in 2025."]
    assert t.quantified_quotes == []
    assert t.words == len(edgar.html_to_text(HTML).split())
    t2 = edgar.tariff_text("Intro.\nOur tariff costs were 3 percent of sales.\nNothing else.\n")
    assert t2.risk_found is False and t2.risk_quotes == []
    assert t2.quantified_quotes == ["Our tariff costs were 3 percent of sales."]
    assert edgar.tariff_text("No duties here.\n").sentences == 0


def test_text_cache_is_byte_stable(tmp_path):
    a = edgar.save_text("line one\nline two\n", tmp_path / "a.txt.gz").read_bytes()
    b = edgar.save_text("line one\nline two\n", tmp_path / "b.txt.gz").read_bytes()
    assert a == b and edgar.load_text(tmp_path / "a.txt.gz") == "line one\nline two\n"


def test_fetch_writes_cache_table_and_manifest_with_a_fake_client(tmp_path):
    sub = _submissions()
    urls = []

    class Fake:
        def get(self, url):
            urls.append(url)
            return json.dumps(sub).encode() if "submissions" in url else HTML.encode()

    company = edgar.Company("DEMO", 42, "test")
    extract, raw, manifest = tmp_path / "extract", tmp_path / "raw", tmp_path / "manifest.json"
    table = edgar.fetch_filings(Fake(), [company], extract, raw, manifest, cutoff="2026-10-31")
    assert urls == ["https://data.sec.gov/submissions/CIK0000000042.json",
                    "https://www.sec.gov/Archives/edgar/data/42/000000004225000005/d25.htm"]
    row = table.iloc[0]
    assert (row.ticker, row.sic, row.sic_description, row.filing_date) == ("DEMO", 3944, "Games, Toys", "2025-02-20")
    assert edgar.load_filings(extract).equals(table.astype({"fiscal_year_end": str}))
    text = edgar.load_text(extract / edgar.TEXT_DIR / row.text_file)
    assert text == edgar.html_to_text(HTML)
    entries = json.loads(manifest.read_text())
    assert entries["sec_10k_DEMO"]["url"] == urls[1]
    assert entries["sec_10k_DEMO"]["text_sha256"] == fetch.sha256(extract / edgar.TEXT_DIR / row.text_file)
    assert "sec_companies" in entries


# ---------------------------------------------------------------- committed cache


@pytest.fixture(scope="module")
def filings():
    return edgar.load_filings()


def test_committed_filings_cover_the_fixed_list(filings):
    assert list(filings.ticker) == [c.ticker for c in edgar.COMPANIES]
    assert len(filings) == 15
    assert (filings.form == "10-K").all() and (filings.filing_date <= edgar.CUTOFF).all()
    # SIC codes as EDGAR lists them, checked by hand on the submissions JSON.
    sic = dict(zip(filings.ticker, filings.sic))
    assert (sic["AAPL"], sic["NUE"], sic["AA"], sic["HOG"], sic["TSN"]) == (3571, 3312, 3334, 3751, 2015)
    for r in filings.itertuples():
        assert (paths.EXTRACT / edgar.TEXT_DIR / r.text_file).exists(), r.ticker


def test_cached_text_matches_the_manifest(filings):
    entries = fetch.load_manifest()
    for r in filings.itertuples():
        e = entries[f"sec_10k_{r.ticker}"]
        assert e["url"] == r.url
        assert e["text_sha256"] == fetch.sha256(paths.EXTRACT / edgar.TEXT_DIR / r.text_file), r.ticker


def test_every_quoted_line_exists_in_the_cached_filing_text(filings):
    n = 0
    for r in filings.itertuples():
        text = edgar.text_for(r)
        lines = text.splitlines()
        t = edgar.tariff_text(text)
        for q in t.risk_quotes + t.quantified_quotes:
            assert q in text, (r.ticker, q)
            assert any(q in line for line in lines), (r.ticker, q)  # never spans two paragraphs
            assert edgar.TARIFF.search(q)
            n += 1
        for q in t.quantified_quotes:
            assert edgar.QUANTIFIED.search(q)
    assert n >= 15


def test_hand_checked_quotes_from_the_filings(filings):
    by = {r.ticker: edgar.tariff_text(edgar.text_for(r)) for r in filings.itertuples()}
    # Read in the 10-Ks on EDGAR: GM's MD&A and Ford's MD&A state their 2025 tariff cost.
    assert "In 2025, impacts to earnings before interest and taxes (EBIT)-adjusted from tariffs were $3.1 billion." \
        in by["GM"].quantified_quotes
    assert any(q.startswith("In 2025, Ford’s gross costs related to tariffs") and "about $3 billion" in q
               for q in by["F"].quantified_quotes)
    # Deere puts "ITEM 1A." and "RISK FACTORS" on separate lines; the section is still found.
    assert by["DE"].risk_found and by["DE"].risk_sentences > 0
    # Nucor's tariff sentences are about protection from imports, with no dollar figure.
    assert by["NUE"].quantified_quotes == [] and "Section 232" in by["NUE"].risk_quotes[0]


def test_cli_checks_the_user_agent_before_any_download(monkeypatch):
    from tariffstudy import cli

    monkeypatch.delenv("SEC_USER_AGENT", raising=False)

    def no_download(*a, **k):
        raise AssertionError("a download started before the User-Agent check")

    monkeypatch.setattr(fetch, "fetch", no_download)
    with pytest.raises(edgar.EdgarError):
        cli.main(["fetch", "--edgar", "--force"])
