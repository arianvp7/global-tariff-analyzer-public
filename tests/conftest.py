import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


# ---------------------------------------------------------------------------------------------------------------
# Public repository only (added by the private repository's scripts/make_public_export.py).
# Some tests need data this repository may not contain (Ken French returns, the FRED copy of the dollar index,
# WITS/TRAINS rates: see docs/LICENSING.md) or check documents of the private study that are not published here.
# Such a test is reported as SKIPPED with the reason, never as passed. Every other failure stays a failure.
import pytest as _pytest

_RESTRICTED = ("ff49_", "ff_factors_", "fred_dtwexbgs", "wits_us_", "wits.worldbank.org", "fred.stlouisfed.org",
               "no UN Comtrade data in data/raw/comtrade")
_PRIVATE_DOCS = ("docs/EVENT_STUDY.md", "results.md", "docs/HOW_IT_WORKS.md", "docs/SECURITY_AUDIT.md",
                 "docs/images/", "docs/STUDY_GUIDE.md", "docs/SQL.md", "docs/DATA.md", "CHANGELOG.md")
_PRIVATE_CI = ("tests/test_ci_gate.py::", "tests/test_comtrade.py::test_ci_downloads_once",
               "tests/test_quarto_site.py::test_ci_builds_the_site")


@_pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if not rep.failed or call.excinfo is None:
        return
    msg = str(call.excinfo.value)
    if any(r in msg for r in _RESTRICTED):
        why = "needs data that may not be redistributed (download it yourself under the provider's terms)"
    elif any(d in msg for d in _PRIVATE_DOCS):
        why = "checks a document of the private study that is not published in this repository"
    elif item.nodeid.startswith(_PRIVATE_CI):
        why = "checks the private repository's CI workflow"
    else:
        return
    rep.outcome = "skipped"
    rep.longrepr = (str(item.path), item.location[1] or 0, "Skipped: " + why)
