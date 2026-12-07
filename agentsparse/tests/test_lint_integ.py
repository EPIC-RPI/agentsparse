"""asp lint: the harness-library S9 exemption (by what a file is), harness parameters in
S2, the optional `Golden-timing:` and `Testbench:` header tags (G1-G3), and files mode with
-y."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from agentsparse import cli, harness, lint
from agentsparse.harness import lib as hlib
from agentsparse.hwtools.site import tool_path
from agentsparse.lint import sv, tools

needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not found (lint reads its tree)")

FIX = Path(__file__).parent / "fixtures" / "lint"
GOOD = FIX / "good_study"
PKG = Path(lint.__file__).resolve().parents[1]
HAVE_VERILATOR = tools.find("verilator", "verilator") is not None


def rules_of(report) -> set[str]:
    return {v.rule for v in report.unwaived}


def _copy(tmp_path: Path) -> Path:
    root = tmp_path / "s"
    shutil.copytree(GOOD, root)
    return root


# -- S9: the harness library is exempt by what its files are ------------------------------------

# The package's own RTL is not bound to hardware-style v1.3 yet (a later round
# binds the shell and the library). Its v1.3 findings are pinned here, so a new one
# fails and a fixed one is noticed: (file, line, rule).
LIB_V13_PENDING: set[tuple[str, int, str]] = set()  # none since S7 keywords are notes


def pending(report) -> set[tuple[str, int, str]]:
    return {(Path(v.file).name, v.line, v.rule) for v in report.unwaived}


@needs_verilator
def test_harness_library_memories_are_not_s9():
    report = lint.lint_files(list(hlib.SOURCES.values()), run_tools=False)
    assert pending(report) == LIB_V13_PENDING, [v.format() for v in report.violations]
    assert all(sv.in_harness_library(p) for p in hlib.SOURCES.values())


LIB_CELL = """// Module:     {name}
// Function:   A library probe: 2,048 bits of storage beside a counter, and a net marked
//             for the debugger, with the library's reason comment.
// Golden:     model/x.py::f
// Latency:    1 cycle
// Interfaces: wr [valid-only]: we, waddr, wdata;
//             rd [level]: raddr, rdata, count
// Parameters: none

module {name} (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       we,
    input  logic [5:0] waddr,
    input  logic [5:0] raddr,
    input  logic [31:0] wdata,
    output logic [31:0] rdata,
    output logic [5:0] count
);
  logic [31:0] mem[64];
  logic [5:0] count_q;
  // asp-vendor: the read is watched on the card
  (* mark_debug = "true" *) logic [31:0] seen;
  always_ff @(posedge clk) begin
    if (we) mem[waddr] <= wdata;
    if (!rst_n) count_q <= '0;
    else if (we) count_q <= count_q + 6'(1);
  end
  assign seen  = mem[raddr];
  assign rdata = seen;
  assign count = count_q;
endmodule
"""


@pytest.fixture
def fake_lib(tmp_path, monkeypatch) -> Path:
    d = tmp_path / "pkg" / "harness" / "lib" / "rtl"
    d.mkdir(parents=True)
    monkeypatch.setattr(sv, "HARNESS_LIB_RTL", d.resolve())
    return d


def _s9(path: Path) -> tuple[list, list]:
    """(unwaived, waived) S9 findings of one file."""
    v = [x for x in lint.lint_files([path], run_tools=False).violations if x.rule == "S9"]
    return [x for x in v if not x.waived], [x for x in v if x.waived]


@needs_verilator
def test_a_byte_copy_of_a_library_file_is_the_library_file(fake_lib, tmp_path):
    """The exemption follows the file, not the directory it is linted from: a git-archive
    or exported copy of a library source gets the library's verdict (here: its storage
    is exempt and its `asp-vendor:` attribute waived), where it once got S9 findings."""
    src = fake_lib / "asp_probe.sv"
    src.write_text(LIB_CELL.format(name="asp_probe"))
    unwaived, waived = _s9(src)
    assert unwaived == [] and len(waived) == 1
    copy = tmp_path / "archive" / "harness" / "lib" / "rtl" / "asp_probe.sv"
    copy.parent.mkdir(parents=True)
    shutil.copy(src, copy)
    unwaived, waived = _s9(copy)
    assert unwaived == [], [x.format() for x in unwaived]
    assert len(waived) == 1 and "the read is watched" in waived[0].waiver_reason


@needs_verilator
def test_a_namesake_or_an_edited_copy_is_checked(fake_lib, tmp_path):
    """A study cannot dodge S9 by naming its module after a library cell, nor by editing
    a copy: different bytes are a different file."""
    (fake_lib / "asp_probe.sv").write_text(LIB_CELL.format(name="asp_probe"))
    study = tmp_path / "study" / "hw" / "rtl"
    study.mkdir(parents=True)
    edited = study / "asp_probe.sv"
    edited.write_text(LIB_CELL.format(name="asp_probe").replace("count_q + 6'(1)",
                                                                  "count_q + 6'(2)"))
    unwaived, waived = _s9(edited)
    assert waived == [] and len(unwaived) == 2
    notes = lint.lint_files([edited], run_tools=False).notes
    assert any("same name as the library file harness/lib/rtl/asp_probe.sv, different "
               "bytes: checked as this study's code" in n for n in notes), notes
    assert any("2048 bits" in x.message for x in unwaived)
    assert any("mark_debug" in x.message for x in unwaived)


@needs_verilator
def test_a_copy_of_the_real_library_lints_as_in_place(tmp_path):
    """Every library source, copied out of the package, gives the same findings as in
    place (the location used to decide the exemption; lint of a copy found S9 there)."""
    copies = []
    for path in hlib.SOURCES.values():
        copies.append(tmp_path / path.name)
        shutil.copy(path, copies[-1])
    here = lint.lint_files(list(hlib.SOURCES.values()), run_tools=False)
    there = lint.lint_files(copies, run_tools=False)
    assert pending(there) == pending(here) == LIB_V13_PENDING
    assert all(sv.in_harness_library(p) for p in copies)


@needs_verilator
def test_vendor_primitive_in_the_library_directory_is_still_s9(monkeypatch, tmp_path):
    """The exemption covers the inferred-memory finding only, not vendor IP."""
    fake_lib = tmp_path / "lib" / "rtl"
    fake_lib.mkdir(parents=True)
    path = fake_lib / "asp_bad.sv"
    path.write_text(
        "// Module:     asp_bad\n// Function:   Uses a vendor RAM.\n"
        "// Golden:     none (structural)\n// Latency:    1 cycle\n"
        "// Interfaces: none\n// Parameters: none\n\n"
        "module asp_bad (\n    input logic clk\n);\n\n  RAMB36E2 u_ram (.CLKARDCLK(clk));\n\n"
        "endmodule\n")
    monkeypatch.setattr(sv, "HARNESS_LIB_RTL", fake_lib.resolve())
    report = lint.lint_files([path], run_tools=False)
    assert "S9" in rules_of(report)
    assert any("vendor primitive" in v.message for v in report.violations)


# -- S2: harness parameters in a harness study ----------------------------------------------------


def test_harness_parameter_hook():
    assert set(harness.harness_names()) >= {"memory-path", "replay"}
    mp = harness.parameter_macros("memory-path")
    assert mp["MP_BEAT_W"] == "BEAT_W" and mp["MP_PAGE_BEATS"] == "PAGE_BEATS"
    assert "MP_PARAMS_SVH" not in mp  # the include guard is not a parameter
    from agentsparse.harness.memory_path.model import config as mp_config

    committed = mp_config.COMMITTED_HEADER.read_text()
    assert all(f"`define {m} " in committed for m in mp)
    rp = harness.parameter_names("replay")
    assert {"LANES", "W", "PW", "ACC_W", "SUM_W", "PIPE_FIXED"} <= rp
    assert harness.parameter_macros("none") is None and harness.parameter_names(None) is None


def _mp_unit(root: Path, params_tag: str) -> None:
    (root / "hw" / "rtl" / "gen" / "mp_params.svh").write_text(
        "// GENERATED by a test.\n`define MP_BEAT_W 256\n`define MP_TAG_W 2\n")
    (root / "hw" / "rtl" / "mp_unit.sv").write_text(
        "// Module:     mp_unit\n// Function:   Passes a beat through.\n"
        "// Golden:     none (structural)\n// Latency:    combinational\n"
        "// Interfaces: a -> y (no handshake)\n"
        f"// Parameters: {params_tag}\n"
        '`include "mp_params.svh"\n\n'
        "module mp_unit (\n    input  logic [`MP_BEAT_W-1:0] a,\n"
        "    output logic [`MP_BEAT_W-1:0] y\n);\n\n  assign y = a;\n\nendmodule\n")
    walk = root / "walkthrough.md"
    if "## mp_unit" not in walk.read_text():
        walk.write_text(walk.read_text() + "\n## mp_unit\n\nA wire; combinational.\n")


def _set_harness(root: Path, name: str) -> None:
    toml = root / "study.toml"
    toml.write_text(toml.read_text().replace('name     = "none"', f'name     = "{name}"'))


@needs_verilator
def test_harness_parameters_are_valid_in_a_harness_study(tmp_path):
    root = _copy(tmp_path)
    _mp_unit(root, "BEAT_W")
    _set_harness(root, "memory-path")
    report = lint.lint_study(root, run_tools=False)
    assert report.ok, [v.format() for v in report.violations]
    # the macro spelling is accepted as well
    _mp_unit(root, "MP_BEAT_W")
    assert lint.lint_study(root, run_tools=False).ok


@needs_verilator
def test_harness_parameters_checked_when_used_or_unknown(tmp_path):
    root = _copy(tmp_path)
    _mp_unit(root, "none")
    _set_harness(root, "memory-path")
    report = lint.lint_study(root, run_tools=False)
    assert rules_of(report) == {"S2"}
    assert any("does not list BEAT_W" in v.message for v in report.violations)
    # used only through the harness's macro (a cold-start user's CFG_W in a port width):
    # the message says so and names the rule
    msg = next(v.message for v in report.violations if "does not list BEAT_W" in v.message)
    assert "`MP_BEAT_W`" in msg and "harness macro" in msg, msg
    _mp_unit(root, "BEAT_W, NOT_A_PARAM_W")
    report = lint.lint_study(root, run_tools=False)
    assert [v.message for v in report.violations if "NOT_A_PARAM_W" in v.message]


@needs_verilator
def test_harness_parameters_are_not_valid_without_the_harness(tmp_path):
    root = _copy(tmp_path)
    _mp_unit(root, "BEAT_W")
    report = lint.lint_study(root, run_tools=False)
    assert rules_of(report) == {"S2"} and "BEAT_W" in report.violations[0].message


# -- G1-G3: Golden-timing and Testbench -----------------------------------------------------------


def _with_tags(root: Path, extra: str) -> Path:
    path = root / "hw" / "rtl" / "kept_counter.sv"
    path.write_text(path.read_text().replace("// Parameters: COUNT_W",
                                             f"// Parameters: COUNT_W\n{extra}"))
    return path


@needs_verilator
def test_golden_timing_resolves_like_golden(tmp_path):
    root = _copy(tmp_path)
    _with_tags(root, "// Golden-timing: model/sparsify.py::gate")
    report = lint.lint_study(root, run_tools=False)
    assert report.ok, [v.format() for v in report.violations]
    hdr = lint.headers(root)["kept_counter"]
    assert hdr["golden_timing_ref"] == {"file": "model/sparsify.py", "function": "gate"}
    assert hdr["golden_ref"]["function"] == "count_kept" and hdr["testbench"] is None


@needs_verilator
def test_golden_timing_missing_function_is_g2(tmp_path):
    root = _copy(tmp_path)
    _with_tags(root, "// Golden-timing: model/sparsify.py::no_such_timing")
    report = lint.lint_study(root, run_tools=False)
    assert rules_of(report) == {"G2"} and "no_such_timing" in report.violations[0].message


@needs_verilator
def test_golden_timing_untested_function_is_g2(tmp_path):
    root = _copy(tmp_path)
    model = root / "model" / "sparsify.py"
    model.write_text(model.read_text() + "\n\ndef kept_cycles(n):\n    return n + 1\n")
    _with_tags(root, "// Golden-timing: model/sparsify.py::kept_cycles")
    report = lint.lint_study(root, run_tools=False)
    assert rules_of(report) == {"G2"} and "no test" in report.violations[0].message


@needs_verilator
def test_malformed_optional_tags_are_g1(tmp_path):
    root = _copy(tmp_path)
    _with_tags(root, "// Golden-timing: sparsify.timing\n// Testbench:  ../elsewhere")
    report = lint.lint_study(root, run_tools=False)
    g1 = [v.message for v in report.violations if v.rule == "G1"]
    assert len(g1) == 2 and any("Golden-timing" in m for m in g1) and any("Testbench" in m
                                                                          for m in g1)


@needs_verilator
def test_shared_testbench_satisfies_g3(tmp_path):
    root = _copy(tmp_path)
    shutil.rmtree(root / "tb" / "kept_counter")
    report = lint.lint_study(root, run_tools=False)
    assert rules_of(report) == {"G3"}
    shared = root / "tb" / "cell"
    shared.mkdir()
    (shared / "test_cell.py").write_text("from sparsify import gate\n\n\ndef test_x():\n"
                                         "    assert gate(1, 1)\n")
    _with_tags(root, "// Testbench:  tb/cell")
    report = lint.lint_study(root, run_tools=False)
    # the shared bench exists but uses another golden function
    assert rules_of(report) == {"G3"} and "count_kept" in report.violations[0].message
    (shared / "test_cell.py").write_text("import sparsify\n\n\ndef test_x():\n"
                                         "    assert sparsify.count_kept is not None\n")
    report = lint.lint_study(root, run_tools=False)
    assert report.ok, [v.format() for v in report.violations]


@needs_verilator
def test_shared_testbench_directory_must_exist(tmp_path):
    root = _copy(tmp_path)
    _with_tags(root, "// Testbench:  tb/nowhere/")
    report = lint.lint_study(root, run_tools=False)
    assert rules_of(report) == {"G3"} and "tb/nowhere/ does not exist" in \
        report.violations[0].message


@needs_verilator
def test_library_cells_lint_clean():
    cells_rtl = PKG / "harness" / "cells" / "rtl"
    assert lint.lint_files([cells_rtl], run_tools=False).ok


# -- files mode: modules from other directories ---------------------------------------------------


REPLAY_RTL = PKG / "harness" / "replay" / "rtl"
CELLS_RTL = PKG / "harness" / "cells" / "rtl"


@pytest.mark.skipif(not HAVE_VERILATOR, reason="verilator not available")
def test_generated_wrapper_finds_modules_through_include_dir():
    plain = lint.lint_files([REPLAY_RTL])
    assert any("MODMISSING" in v.message for v in plain.violations)
    with_y = lint.lint_files([REPLAY_RTL], include_dirs=[CELLS_RTL])
    assert with_y.ok, [v.format() for v in with_y.violations]
    from_files = lint.lint_files([REPLAY_RTL, CELLS_RTL / "mul_exact.sv"])
    assert from_files.ok, [v.format() for v in from_files.violations]


@needs_verilator
def test_include_dir_option_on_the_cli(capsys):
    assert cli.main(["lint", "--no-tools", "--files", str(REPLAY_RTL), "-y",
                     str(CELLS_RTL)]) == 0
    assert cli.main(["lint", "--no-tools", "--files", str(REPLAY_RTL),
                     "--include-dir", "/no/such/dir"]) == 2
    assert "include directory" in capsys.readouterr().err
