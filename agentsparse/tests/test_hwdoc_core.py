"""The core of ``asp doc`` without the design browser (``agentsparse.browser``): the
check and the exports work, nothing of the core imports the browser, and with the
browser installed both report the same problems on what the core checks."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agentsparse import hwdoc
from agentsparse.hwdoc import check, elab

FIXTURE = Path(__file__).parent / "fixtures" / "hwdoc" / "study"
PKG = Path(__file__).resolve().parents[1]
needs_yosys = pytest.mark.skipif(elab.yosys_binary() is None, reason="yosys not found")

# A meta-path finder that makes agentsparse.browser absent, as in a distribution without it.
BLOCK = """
import importlib.abc, sys
class _NoBrowser(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "agentsparse.browser" or name.startswith("agentsparse.browser."):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return None
sys.meta_path.insert(0, _NoBrowser())
"""


def _run(code: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-c", BLOCK + code], cwd=cwd, capture_output=True,
                          text=True, timeout=600, env={"PYTHONPATH": str(PKG),
                                                       "PATH": "/usr/bin:/bin",
                                                       "HOME": str(Path.home())})


def _study(tmp_path: Path) -> Path:
    dst = tmp_path / "study"
    shutil.copytree(FIXTURE, dst, ignore=shutil.ignore_patterns("__pycache__"))
    return dst


def test_core_never_imports_the_browser(tmp_path):
    code = """
import sys
from agentsparse import cli
cli.build_parser()
import agentsparse.hwdoc, agentsparse.hwdoc.check, agentsparse.hwdoc.export
import agentsparse.lint, agentsparse.dossier, agentsparse.flow.check, agentsparse.guide
assert not agentsparse.hwdoc.browser_available()
loaded = sorted(m for m in sys.modules if m.startswith("agentsparse.browser"))
print("LOADED", loaded)
"""
    p = _run(code, tmp_path)
    assert p.returncode == 0, p.stderr
    assert "LOADED []" in p.stdout
    # the same imports with the browser present load none of it either
    p = subprocess.run([sys.executable, "-c", code.replace(
        "assert not agentsparse.hwdoc.browser_available()", "")], cwd=tmp_path,
        capture_output=True, text=True, timeout=600, env={"PYTHONPATH": str(PKG),
                                                           "PATH": "/usr/bin:/bin"})
    assert p.returncode == 0, p.stderr
    assert "LOADED []" in p.stdout


@needs_yosys
def test_core_check_agrees_with_the_browser(tmp_path):
    root = _study(tmp_path)
    inp = hwdoc.study_inputs(root, {})
    inp.check_stale = False
    core = check.check(inp)
    site = hwdoc.build_study(root, check_stale=False)
    key = [(p.where, p.text, p.reason) for p in site.problems]
    assert [(p.where, p.text, p.reason) for p in core.problems] == key
    assert sorted(core.modules) == sorted(site.modules)
    assert ("fx_top", "no_such_signal") in [(w, t) for w, t, _ in key]


@needs_yosys
def test_asp_doc_without_the_browser(tmp_path):
    root = _study(tmp_path)
    yosys = str(Path(elab.yosys_binary()).parent)
    code = f"""
import os
os.environ["PATH"] = {yosys!r} + ":" + os.environ["PATH"]
from agentsparse import cli
rc = cli.main(["-C", {str(root)!r}, "doc", "--check", "--no-stale"])
print("CHECK", rc)
rc = cli.main(["-C", {str(root)!r}, "doc", "--no-stale"])
print("PAGE", rc)
from agentsparse import hwdoc
rep = hwdoc.check_study({str(root)!r})
ex = hwdoc.export_site(rep, {str(root / "design.html")!r})
print("EXPORT", sorted(ex.modules))
"""
    p = _run(code, tmp_path)
    assert "CHECK 1" in p.stdout, p.stdout + p.stderr
    assert "no_such_signal" in p.stdout
    assert "PAGE 3" in p.stdout and "design browser (agentsparse.browser) is not installed" \
        in p.stderr
    assert not (root / "design.html").exists()
    mods = json.loads(p.stdout.split("EXPORT ", 1)[1].replace("'", '"'))
    assert "fx_top" in mods
    assert (root / "build" / "hwdoc" / "export" / "netlist" / "fx_top.yosys.json").is_file()


SKID_TOP = """module skid_top (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       in_valid,
    output logic       in_ready,
    input  logic [7:0] in_data,
    output logic       out_valid,
    input  logic       out_ready,
    output logic [7:0] out_data
);
  logic rst_q;
  always_ff @(posedge clk) rst_q <= rst_n;
  spill_register #(.T(logic [7:0])) u_skid (
      .clk_i(clk), .rst_ni(rst_q), .valid_i(in_valid), .ready_o(in_ready), .data_i(in_data),
      .valid_o(out_valid), .ready_i(out_ready), .data_o(out_data));
endmodule
"""


@needs_yosys
def test_a_design_read_through_slang_keeps_its_hierarchy(tmp_path):
    """A vendored cell makes the reader slang, which flattened the design into one module:
    the engine's 23 modules were one, with no instance to resolve or draw."""
    from agentsparse.harness import lib

    top = tmp_path / "skid_top.sv"
    top.write_text(SKID_TOP)
    srcs = lib.with_library([top])
    d = elab.elaborate(srcs, "skid_top", lib.include_dirs(srcs), tmp_path / "elab")
    view = d.modules[d.top]
    assert [(i.name, i.module) for i in view.instances] == [("u_skid", "spill_register")]
    assert d.order() == ["skid_top", "spill_register", "spill_register_flushable"]


@needs_yosys
def test_the_check_resolves_instances_blocks_imports_and_package_pages(tmp_path):
    root = _study(tmp_path)
    (root / "model" / "fx_use.py").write_text(
        "from fx_ref import frame as sf\n\n\ndef use():\n    return sf.attend_frame\n")
    walk = root / "walkthrough.md"
    walk.write_text(walk.read_text().replace(
        "The fixture: `fx_top` feeds",
        "The instance `u_fifo` (also `fx_top.u_fifo`), the block `g_lane`, the injector's "
        "`attend_frame`, the rules in `hardware-style.md`. The fixture: `fx_top` feeds"))
    rep = hwdoc.check_study(root, browser=False)
    bad = {p.text for p in rep.problems if p.text}
    assert bad == {"no_such_signal", "missing.sv:3"}  # the fixture's own two, nothing new
