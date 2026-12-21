"""What the repository holds: the study and the tools beside it, but no tooling metadata.

jobmax_project.json and the .jobmax_*.json files describe the repository for job-search
tooling; they are not part of the study, so git must neither track them nor pick them up.
"""

import subprocess

import pytest

from tariffstudy import paths

TOOLING = ("jobmax_project.json", ".jobmax_pr.json", ".jobmax_issues.json")


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=paths.ROOT, capture_output=True, text=True)


def tracked() -> list[str]:
    out = git("ls-files")
    if out.returncode != 0:
        pytest.skip("not a git checkout")
    return out.stdout.splitlines()


@pytest.mark.parametrize("name", TOOLING)
def test_tooling_metadata_is_not_tracked(name):
    assert name not in tracked()


@pytest.mark.parametrize("name", TOOLING)
def test_tooling_metadata_is_ignored(name):
    tracked()  # skips outside a git checkout
    # check-ignore --no-index answers for a path whether or not the file exists
    assert git("check-ignore", "-q", "--no-index", name).returncode == 0, name
