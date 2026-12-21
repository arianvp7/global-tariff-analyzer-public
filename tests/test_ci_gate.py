"""Owner rule: no GitHub Actions spending. Both CI jobs must be skipped while the repository is private."""
from tariffstudy import paths

CI = (paths.ROOT / ".github" / "workflows" / "ci.yml").read_text()
GATE = "    if: ${{ github.event.repository.private == false }}"


def _job(name: str) -> str:
    start = CI.index(f"\n  {name}:\n") + 1
    nxt = CI.find("\n  test:\n", start + 1) if name == "comtrade" else len(CI)
    return CI[start:nxt]


def test_comtrade_job_is_skipped_while_repository_is_private():
    assert GATE in _job("comtrade").splitlines()


def test_test_job_is_skipped_while_repository_is_private():
    assert GATE in _job("test").splitlines()
