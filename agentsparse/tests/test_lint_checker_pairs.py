"""Checker defects found by an outside review (2026-11-24),
pinned by pairs of fixtures in tests/fixtures/lint/checker/: ``*_flag.sv`` must be
reported, ``*_pass.sv`` must not. Every line lint must report carries a ``// S<n>``
marker, so the expectation is read from the fixture, written by hand from the rule text,
not from the checker. The S9 pairs were first written against hardware-style.md v1.2 and
are kept, re-marked, under v1.3 (the memory rules of round 1: storage of more than 1,024
bits outside a memory module, the whole-array copy at any size):

- an unpacked array registered word by word in a ``for`` loop from a next state written
  at an address is the whole-array copy (s9_loop_*); the same over a struct array field by
  field, or a loop bounded by a macro (s9_words_*); a generate loop of one always_ff a
  word, read at an address, is flip-flop storage (s9_words_flag);
- an index that mixes a signal with a parameter (``mem_q[waddr[AW-1:0]]``) is an address
  (s9_index_*), and the write makes storage wherever it stands: under a nested enable, in
  a ``case``, to a lane slice of the word (s9_nested_*), through an indexed part-select
  (``mem_q[waddr][k*B+:B]``; s9_lane_*);
- S13: "no signed operand in an unsigned ... ``<``"; "no ``>>`` on a signed value": an
  ``int`` holding data is signed; a loop index compared with its unsigned bound is the
  reading lint keeps (s13_int_*).
- S16: the register graph leaves out "the default copy ``x_d = x_q``"; a hold written as
  the arm of a ``?:`` or as ``else x_d = x_q`` is the same copy (s16_hold_*).

And a fixture that taught the wrong thing: ``s3_forms/s3_counter_ok.sv`` once cleared its
counter in a group placed before the increment, so an increment on the cycle of a clear
won (the later nonblocking assignment wins); v1.3 writes the clear first in one chain
(S3 (f) rejects the two groups). It is simulated here.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

from agentsparse.hwtools import launch
from agentsparse.hwtools.site import tool_path
from agentsparse.lint import core, responsibility, sv

FIX = Path(__file__).parent / "fixtures" / "lint" / "checker"
S3_FORMS = Path(__file__).parent / "fixtures" / "lint" / "s3_forms"
pytestmark = pytest.mark.skipif(tool_path("verilator") is None, reason="verilator not installed")
CASES = sorted(p.stem for p in FIX.glob("*.sv"))
RULES = ("S3", "S8", "S9", "S13", "S16")


def marked(path: Path, rule: str) -> list[int]:
    return [i for i, text in enumerate(path.read_text().splitlines(), 1)
            if re.search(rf"//.*\b{rule}\b", text) and not text.lstrip().startswith("//")]


def found(report, rule: str) -> list[int]:
    return sorted(v.line for v in report.violations if v.rule == rule)


def test_every_fixture_has_its_pair():
    stems = {c.rsplit("_", 1)[0] for c in CASES}
    assert sorted(CASES) == sorted(f"{s}_{k}" for s in stems for k in ("flag", "pass"))
    assert stems == {"s9_index", "s9_lane", "s9_loop", "s9_nested", "s9_words", "s13_int",
                     "s16_hold"}


@pytest.mark.parametrize("name", [c for c in CASES if not c.startswith(("s13", "s16"))])
def test_reported_lines_are_the_marked_ones(name):
    path = FIX / f"{name}.sv"
    report = core.lint_files([str(path)], run_tools=False)
    rule = "S8" if name.startswith("s8") else "S9"
    for r in RULES:
        assert found(report, r) == marked(path, r), r
    if name.endswith("_flag"):
        assert marked(path, rule), f"a flag fixture marks {rule}"
    else:
        assert marked(path, rule) == []


@pytest.mark.skipif(tool_path("yosys") is None, reason="yosys not installed")
@pytest.mark.parametrize("name", ["s13_int_flag", "s13_int_pass"])
def test_s13_int_lines_are_the_marked_ones(name):
    path = FIX / f"{name}.sv"
    report = core.lint_files([str(path)], run_tools=True)
    assert found(report, "S13") == marked(path, "S13")
    assert bool(marked(path, "S13")) == name.endswith("_flag")


def test_storage_messages_name_the_array_and_the_form():
    v = [x for x in core.lint_files([str(FIX / "s9_loop_flag.sv")], run_tools=False).violations
         if x.rule == "S9"]
    assert len(v) == 1 and "`mem_q[i] <= mem_d[i]`" in v[0].message and "8192 bits" in \
        v[0].message and "memory module" in v[0].message
    v = [x for x in core.lint_files([str(FIX / "s9_nested_flag.sv")],
                                    run_tools=False).violations if x.rule == "S9"]
    assert {x.message.split("`")[1] for x in v} == {"a_q", "b_q", "c_q"}
    assert all("2048 bits" in x.message for x in v)
    # the word-by-word copy is named from the tree: a macro on the line (`S9W_WORDS) moves
    # the source columns and once cut the message to "...++) mac_q[b] <= ] <= ..."
    v = [x for x in core.lint_files([str(FIX / "s9_words_flag.sv")],
                                    run_tools=False).violations if x.rule == "S9"]
    assert {x.message.split("`")[1] for x in v} == {
        "gen_q", "tab_q[i].hi <= tab_d[i].hi", "mac_q[b] <= mac_d[b]"}


@pytest.fixture
def lib(tmp_path, monkeypatch) -> Path:
    d = tmp_path / "pkg" / "harness" / "lib" / "rtl"
    d.mkdir(parents=True)
    monkeypatch.setattr(sv, "HARNESS_LIB_RTL", d.resolve())
    return d


def test_library_memory_with_a_sliced_address_is_no_s9(lib):
    """A harness library source is exempt from the storage findings, and a sliced address
    ``waddr[AW-1:0]`` is a named address (S3 accepts it); the offset ``^ OFF`` computes the
    address, which S3 reports in the library too."""
    path = lib / "s9_index_flag.sv"
    shutil.copy(FIX / "s9_index_flag.sv", path)
    report = core.lint_files([str(path)], run_tools=False)
    assert found(report, "S3") == marked(FIX / "s9_index_flag.sv", "S3")
    assert found(report, "S9") == []


def _measure(name: str) -> responsibility.Measures:
    from agentsparse.lint import vtree
    from agentsparse.lint.report import LintReport

    path = FIX / f"{name}.sv"
    f = sv.load(path, path.name, [])
    rep = LintReport(root=str(FIX))
    trees = core._trees(rep, [f], lambda p: [], lambda p: [], core.pkgs.Packages([path], []))
    t = trees[f.rel]
    (mod,) = vtree.modules(t.link, f.path, t.meta)
    return sv.measures(f, mod)


def test_s16_holds_in_any_form_are_not_state():
    """By hand: s16_hold_pass captures five inputs under an enable (a ?: hold, its reverse,
    a nested ?:, an if/else hold, and `e_q <= en ? b : e_q` in the always_ff) and keeps no
    state; s16_hold_flag has the same comb shapes but each taken arm reads its own register
    (an accumulator, a toggle mask, a subtractor, a counter), and a fifth register reads
    itself only through its ?: condition (`s_q == '0`): five state groups, one each."""
    held = _measure("s16_hold_pass")
    assert (held.state_groups, held.groups) == (0, [])
    counted = _measure("s16_hold_flag")
    assert counted.groups == [["a_q"], ["b_q"], ["c_q"], ["d_q"], ["s_q"]]
    # both texts are 80 words or more: the second sign decides the advisory
    assert held.function_words >= 80 and counted.function_words >= 80
    s16 = {n: [v for v in core.lint_files([str(FIX / f"{n}.sv")], run_tools=False).violations
               if v.rule == "S16"] for n in ("s16_hold_pass", "s16_hold_flag")}
    assert s16["s16_hold_pass"] == [] and len(s16["s16_hold_flag"]) == 1


COUNTER_TB = """module tb;
  logic clk = 1'b0, rst_n = 1'b0, clr = 1'b0, inc = 1'b0, dec = 1'b0;
  logic [7:0] y;
  s3_counter_ok dut (.*);
  always #1 clk = ~clk;
  task automatic step(input logic c, input logic i);
    clr = c; inc = i; @(posedge clk); #0.5;
  endtask
  initial begin
    step(1'b0, 1'b0); rst_n = 1'b1;
    step(1'b0, 1'b1); step(1'b0, 1'b1); step(1'b0, 1'b1);
    $display("AFTER_INC %0d", dut.cnt_q);
    step(1'b1, 1'b1);
    $display("AFTER_CLR_AND_INC %0d", dut.cnt_q);
    step(1'b0, 1'b1);
    $display("AFTER_ONE_MORE %0d", dut.cnt_q);
    $finish;
  end
endmodule
"""


def test_counter_fixture_clears_when_clear_and_increment_coincide(tmp_path):
    """The accepted counter form (v1.3) is one priority chain, clear first, so a clear
    wins over an increment on the same cycle (the convention a reader expects of a
    clear). Expected values from the rule's intent, checked by simulation: 3 increments,
    then clear with increment -> 0, then 1."""
    tb = tmp_path / "tb.sv"
    tb.write_text(COUNTER_TB)
    obj = tmp_path / "obj"
    p = launch.verilator(["--binary", "--timing", "-Wno-fatal", "--top-module", "tb",
                          "--Mdir", str(obj), str(S3_FORMS / "s3_counter_ok.sv"), str(tb)],
                         exe=tool_path("verilator") or "verilator", cwd=tmp_path)
    assert p.ok, p.tail(30)
    run = launch.run("tb", [], exe=str(obj / "Vtb"), cwd=tmp_path)
    out = dict(re.findall(r"^(\w+) (\d+)$", run.stdout, re.M))
    assert out == {"AFTER_INC": "3", "AFTER_CLR_AND_INC": "0", "AFTER_ONE_MORE": "1"}, \
        run.stdout
