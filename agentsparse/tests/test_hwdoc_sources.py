"""``asp doc`` on a study with no hardware yet (exit 0, says so), and on a study whose
``[harness] sources`` repeats design files (each file read once, no "Re-definition of
module")."""

from __future__ import annotations

import importlib
import shutil
from pathlib import Path

import pytest

from agentsparse import cli
from agentsparse.hwdoc import elab

hbuild = importlib.import_module("agentsparse.browser.build")  # the package exports build()

FIXTURE = Path(__file__).parent / "fixtures" / "hwdoc" / "study"
needs_yosys = pytest.mark.skipif(not elab.yosys_binary(), reason="yosys not installed")

PLAN = """# Contract

Status: **approved** (2026-11-21).

## 7. Module plan
- `fx_lane`: one lane; golden `model/fx.py::lane`.
- `fx_top`: the top; golden none (structural).
"""


@pytest.fixture(autouse=True)
def _cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _copy(tmp_path: Path) -> Path:
    dst = tmp_path / "study"
    shutil.copytree(FIXTURE, dst, ignore=shutil.ignore_patterns("__pycache__"))
    return dst


def test_no_hardware_yet_is_a_state_not_a_failure(tmp_path, monkeypatch, capsys):
    root = _copy(tmp_path)
    for f in (root / "hw" / "rtl").glob("*.sv"):
        f.unlink()  # phase 1: only the generated header exists
    (root / "contract.md").write_text(PLAN)
    monkeypatch.chdir(root)
    for argv in (["doc"], ["doc", "--check"]):
        assert cli.main(argv) == 0
        out = capsys.readouterr()
        assert ("asp doc: no hardware yet: the module plan (contract.md) lists 2 module(s), "
                "none written; design.html not generated") in out.out
        assert "yosys" not in out.out + out.err
    assert not (root / "design.html").exists()


def test_no_hardware_text_without_a_contract(tmp_path):
    root = _copy(tmp_path)
    assert hbuild.no_hardware_text(root).startswith("no hardware yet: no contract.md yet")


def test_harness_sources_repeating_design_files_are_read_once(tmp_path):
    root = _copy(tmp_path)
    toml = (root / "study.toml").read_text().replace(
        'baseline = "none"', 'baseline = "none"\nsources = ["hw/rtl/fx_lane.sv", '
        '"./hw/rtl/fx_top.sv"]')
    (root / "study.toml").write_text(toml)
    inp = hbuild.study_inputs(root, {})
    resolved = [p.resolve() for p in inp.sources]
    assert len(resolved) == len(set(resolved))
    assert (root / "hw/rtl/fx_lane.sv").resolve() in resolved


@needs_yosys
def test_harness_sources_repeating_design_files_elaborate(tmp_path, monkeypatch):
    root = _copy(tmp_path)
    toml = (root / "study.toml").read_text().replace(
        'baseline = "none"', 'baseline = "none"\nsources = ["hw/rtl/fx_lane.sv"]')
    (root / "study.toml").write_text(toml)
    monkeypatch.chdir(root)
    assert cli.main(["doc", "--check", "--no-stale"]) in (0, 1)  # elaborated: no DocError
    from agentsparse import hwdoc

    site = hwdoc.build_study(root, check_stale=False)
    assert "fx_lane" in [str(getattr(m, "name", m)) for m in site.modules]
