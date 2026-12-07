"""A non-editable install is complete: every tracked file of the package that is not Python
source is named by the build configuration's package data (``pyproject.toml``,
``[tool.setuptools.package-data]``).

A wheel built before this test left out 22 tracked files, among them the card host's
``foreign/xrun.cpp`` (``asp xclbin run``), the fast simulation's ``harness.cpp`` and
``program.h``, the cell catalogue that ``asp replay`` reads for its cost columns, the HLS
write variant's templates and the harnesses' calibration records. An editable install
hides that, since it reads the checkout.

The test reads the configuration as setuptools does: the package is found with namespace
packages (the ``packages.find`` default in ``pyproject.toml``), so every ``*.py`` under
``agentsparse/`` ships, and a data file ships when a package-data glob, taken from
``agentsparse/`` with ``**`` recursive, matches it."""

from __future__ import annotations

import glob
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "agentsparse"


def _tracked() -> list[str]:
    proc = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "agentsparse"],
                          capture_output=True, text=True)
    if proc.returncode != 0 or not proc.stdout:
        pytest.skip("not a git checkout: the tracked files are not known")
    return [p for p in proc.stdout.split("\0") if p]


def _config() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]


def _shipped_data(patterns: list[str]) -> set[str]:
    out: set[str] = set()
    for pat in patterns:
        out |= {f"agentsparse/{p}" for p in glob.glob(pat, root_dir=PACKAGE, recursive=True)}
    return out


def test_every_tracked_data_file_of_the_package_is_package_data():
    cfg = _config()
    find = cfg["packages"]["find"]
    assert find.get("namespaces", True), "the .py rule below assumes namespace packages"
    assert find["include"] == ["agentsparse*"]
    data = [p for p in _tracked() if not p.endswith(".py")]
    shipped = _shipped_data(cfg["package-data"]["agentsparse"])
    missing = sorted(p for p in data if p not in shipped)
    assert not missing, (f"{len(missing)} tracked file(s) a wheel would leave out; add them "
                         "to [tool.setuptools.package-data]: " + ", ".join(missing))


def test_the_check_sees_a_file_no_glob_names(tmp_path):
    assert "agentsparse/foreign/runner.py" not in _shipped_data(["foreign/*.cpp"])
    assert "agentsparse/foreign/xrun.cpp" in _shipped_data(["foreign/*.cpp"])
    assert "agentsparse/foreign/xrun.cpp" not in _shipped_data(["harness/**/*.cpp"])
