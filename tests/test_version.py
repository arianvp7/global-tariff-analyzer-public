"""One version number: pyproject.toml, the package and the command line agree."""

import re

import pytest

import tariffstudy
from tariffstudy import cli, paths


def test_package_version_matches_pyproject():
    pyproject = (paths.ROOT / "pyproject.toml").read_text()
    version = re.search(r'^version = "(.+)"$', pyproject, flags=re.M).group(1)
    assert tariffstudy.__version__ == version == "1.0.0"


def test_cli_prints_the_version(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--version"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out == f"tariffstudy {tariffstudy.__version__}\n"
