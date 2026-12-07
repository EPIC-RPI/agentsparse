"""A design built from vendored PULP cells through the flows that read a design: one yosys
reader (``hwtools.synth.yosys_reads``) everywhere, lint that puts the cells' packages
first, harness runs that bring the cells, gls replay that skips reset-held cycles (the
PULP ``counter`` clears asynchronously), and the tool-missing and broken-tool paths
(``asp doc`` exit 3, a broken Verilator is no S11 finding)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from agentsparse.harness import lib
from agentsparse.hwtools import synth
from agentsparse.hwtools.site import tool_path
from agentsparse.verify import netlist as nl
from agentsparse.verify import replay

FIXTURE = Path(__file__).parent / "fixtures" / "verify" / "vendored_counter"
TOP_SV = FIXTURE / "hw" / "rtl" / "lz_count.sv"
LZC = lib.THIRD_PARTY / "common_cells" / "src" / "lzc.sv"

needs_yosys = pytest.mark.skipif(tool_path("yosys") is None, reason="yosys not installed")
needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="Verilator lint not installed")
needs_sim = pytest.mark.skipif(
    any(tool_path(t) is None for t in ("verilator", "cocotb-config", "make", "yosys")),
    reason="Verilator/cocotb/yosys not installed")


def _study(tmp_path: Path) -> Path:
    root = tmp_path / "study"
    shutil.copytree(FIXTURE, root)
    return root


# ── one reader ─────────────────────────────────────────────────────────────────────────


def test_yosys_reads_defines_both_front_ends(tmp_path: Path) -> None:
    own = tmp_path / "a.sv"
    own.write_text("module a; endmodule\n")
    plain = synth.yosys_reads([own], "a", [tmp_path], defines={"SYNTHESIS": None, "W": 4})
    assert plain == f"read_verilog -sv -DSYNTHESIS -DW=4 -I{tmp_path} {own}"
    srcs = lib.with_library([TOP_SV])
    slang = synth.yosys_reads(srcs, "lz_count", [], defines={"SYNTHESIS": None})
    assert slang.startswith("read_slang -D SYNTHESIS -I ") and "--top lz_count" in slang
    assert str(lib.VENDOR_INCLUDE_DIRS[0].resolve()) in slang


def test_reader_yosys_keeps_the_preferred_binary_unless_slang_is_needed(tmp_path) -> None:
    own = tmp_path / "a.sv"
    own.write_text("module a; endmodule\n")
    assert synth.reader_yosys([own], "/asic/yosys") == "/asic/yosys"
    assert not synth.needs_slang([own])
    srcs = lib.with_library([TOP_SV])
    assert synth.needs_slang(srcs)
    assert synth.reader_yosys(srcs, "/asic/yosys") == (tool_path("yosys") or "/asic/yosys")


def test_packages_for_names_the_package_a_cell_imports() -> None:
    assert [p.name for p in lib.packages_for([TOP_SV])] == ["cf_math_pkg.sv"]
    assert [p.name for p in lib.packages_for([LZC])] == ["cf_math_pkg.sv"]
    assert lib.packages_for([FIXTURE / "model" / "config.py"]) == []


@needs_yosys
def test_asic_readers_take_the_vendored_cells(tmp_path: Path) -> None:
    from agentsparse.asic import design as design_mod
    from agentsparse.asic import explain, memory

    d = design_mod.with_library(design_mod.explicit(
        [TOP_SV], "lz_count", include_dirs=[FIXTURE / "hw" / "rtl" / "gen"]))
    mods = memory.elaborate(d, tool_path("yosys_asic") or tool_path("yosys"))
    assert any(k.startswith("lz_count") for k in mods)
    flat = explain.flat_rtl(d, tool_path("yosys_asic") or tool_path("yosys"))
    assert flat["cells"]


@needs_yosys
def test_hwdoc_readers_take_the_vendored_cells(tmp_path: Path) -> None:
    from agentsparse.browser import logic
    from agentsparse.hwdoc import elab

    srcs = lib.with_library([TOP_SV])
    inc = [FIXTURE / "hw" / "rtl" / "gen"]
    design = elab.elaborate(srcs, "lz_count", inc, tmp_path / "elab")
    assert design.top
    nets = logic.run(srcs, "lz_count", inc, tmp_path / "logic")
    assert set(nets) == {"op", "gate", "abc"}


# ── lint ───────────────────────────────────────────────────────────────────────────────


@needs_verilator
def test_lint_files_puts_the_cell_packages_first(tmp_path: Path, monkeypatch) -> None:
    from agentsparse.lint import core

    d = tmp_path / "rtl"
    d.mkdir()
    shutil.copy(TOP_SV, d)
    shutil.copy(FIXTURE / "hw" / "rtl" / "gen" / "params.svh", d)
    monkeypatch.chdir(tmp_path)
    report = core.lint_files([d], max_module_statements=120)
    s11 = [v for v in report.violations if v.rule == "S11"]
    assert s11 == [], s11
    assert not [n for n in report.notes if "cf_math_pkg" in n], report.notes


def test_broken_verilator_is_a_gap_not_a_finding(tmp_path: Path, monkeypatch) -> None:
    from agentsparse.hwtools import site
    from agentsparse.lint import tools as lint_tools

    fake = tmp_path / "bin" / "verilator"
    fake.parent.mkdir()
    fake.write_text("#!/bin/sh\necho 'fake verilator: license checkout failed' >&2\nexit 3\n")
    fake.chmod(0o755)
    site_file = tmp_path / "site.json"
    site_file.write_text(json.dumps({"tools": {"verilator": str(fake)}}))
    monkeypatch.setenv("AGENTSPARSE_SITE", str(site_file))
    site.load_site.cache_clear()
    try:
        findings, notes, exe = lint_tools.verilator([TOP_SV], [], [])
    finally:
        site.load_site.cache_clear()
    assert findings == [] and exe is None
    assert any("does not run" in n and "license checkout failed" in n for n in notes), notes


# ── harness runs bring the cells ───────────────────────────────────────────────────────


@needs_sim
def test_harness_run_brings_the_cells_it_uses(tmp_path: Path) -> None:
    from agentsparse.harness.lib import cocotb_run

    tb = tmp_path / "tb"
    tb.mkdir()
    (tb / "test_lz_only.py").write_text(
        "import cocotb\nfrom cocotb.triggers import Timer\n\n\n@cocotb.test()\n"
        "async def test_one(dut):\n    dut.in_i.value = 1\n    await Timer(1, unit='ns')\n"
        "    assert dut.cnt_o.value.to_unsigned() == 7\n")
    # only the vendored module is given: its package comes with it
    r = cocotb_run.run(top="lzc", sources=[LZC], test_module="test_lz_only", test_dir=tb,
                       build_dir=tmp_path / "build", parameters={"WIDTH": 8, "MODE": 1})
    assert r["ok"], r.get("log_tail") or r.get("error")


# ── gls replay with asynchronous-reset cells ───────────────────────────────────────────


def test_replay_does_not_compare_reset_held_cycles(tmp_path: Path) -> None:
    ports = [nl.Port("clk", "input", 1), nl.Port("rst_n", "input", 1),
             nl.Port("en", "input", 1), nl.Port("q", "output", 4)]
    ins, outs = replay.split(ports, "clk")
    rows = [("0", "0"), ("2", "0"), ("3", "1"), ("1", "2"), ("0", "2"), ("2", "0")]
    start = replay.first_compared(rows, ins, "rst_n")
    assert start == 1
    # inputs {rst_n, en}, rst_n the top bit: samples 3 and 4 hold reset (a second reset)
    assert replay.reset_held(rows, ins, "rst_n", start) == 2
    info = replay.write(tmp_path, "top", ports, rows, start, "clk", "rst_n")
    tb = Path(info["tb"]).read_text()
    assert "rst_n === 1'b0) skipped = skipped + 1" in tb
    assert info["skipped"] == 2 and info["reset"] == "rst_n"
    v = replay.verdict("ASP_GLS_DONE cycles=5 mismatches=0 skipped=2", outs)
    assert v["ok"] and v["skipped"] == 2 and v["cycles"] == 5
    assert replay.verdict("ASP_GLS_DONE cycles=5 mismatches=0", outs)["skipped"] == 0
    plain = replay.write(tmp_path / "plain", "top", ports, rows, start, "clk")
    assert plain["reset"] is None and plain["skipped"] == 0


@needs_sim
def test_gls_on_pulp_counter_passes_and_reports_skipped_cycles(tmp_path: Path) -> None:
    from agentsparse.verify import gls

    root = _study(tmp_path)
    result = gls.run(root, synth="yosys", record=False, echo=None)
    assert result["ok"] is True, result.get("mismatches") or result.get("error")
    skipped = result["metrics"]["reset_cycles_skipped"][0]
    assert skipped > 0
    assert "asserted, which are counted, not compared" in result["note"]
    # the same replay compared on every cycle: the async clear differs mid-reset
    work = Path(result["build"])
    netlist = work / "yosys" / "lz_count_netlist.v"
    ports = nl.ports(netlist.read_text(), "lz_count")
    rows = replay.read_capture(work / "capture" / "src")
    ins, outs = replay.split(ports, "clk")
    start = replay.first_compared(rows, ins, "rst_n")
    replay.write(tmp_path / "all", "lz_count", ports, rows, start, "clk")
    sim = replay.run_verilator(tmp_path / "all", netlist.resolve())
    v = replay.verdict(sim["output"], outs)
    assert not v["ok"], "the fixture no longer exercises a mid-reset difference"
    assert {d["port"] for m in v["mismatches"] for d in m["ports"]} >= {"count"}


# ── asp doc exit codes ─────────────────────────────────────────────────────────────────


def test_doc_without_yosys_is_a_gap(tmp_path: Path) -> None:
    site_file = tmp_path / "site.json"
    site_file.write_text("{}")
    env = {**os.environ, "AGENTSPARSE_SITE": str(site_file), "PATH": "/usr/bin:/bin"}
    src = tmp_path / "a.sv"
    src.write_text("module a (input logic x, output logic y);\n  assign y = x;\nendmodule\n")
    import sys

    base = [sys.executable, "-m", "agentsparse.cli", "doc", "--sources", str(src),
            "--top", "a", "--out", str(tmp_path / "doc.html")]
    for extra, want in (([], 3), (["--strict"], 1)):
        p = subprocess.run([*base, *extra], capture_output=True, text=True, env=env,
                           timeout=300)
        assert p.returncode == want, p.stdout + p.stderr
        assert "SKIPPED: yosys not found" in p.stderr
