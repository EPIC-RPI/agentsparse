"""hardware-style.md v1.3, round 1 of the style revision: the clocked block holds storage only
(S3: named conditions, named values, reset first, one assignment per register per path),
names (S4: `_d` only where a next-state signal exists, storage without `_q`), state machines
(S7: one `case` on the state register; `unique` and `default` notes), memories and storage
(S9: 1,024 bits in the using module, a memory module in the inference template above that,
register banks, no whole-array copy, intent attributes with a reason).

Each rule has a pair in tests/fixtures/lint/style13/: ``*_flag.sv`` must be reported,
``*_pass.sv`` must not. Every line lint must report carries a ``// S<n>`` marker, written
by hand from the rule text, so the expectation is read from the fixture, not from the
checker. The inference probes in style13/infer/ and the memory fixtures are synthesised
with yosys: a form lint accepts must not infer worse than the form it rejects."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

from agentsparse.hwtools import launch
from agentsparse.hwtools.site import tool_path
from agentsparse.lint import core
from agentsparse.lint.rules import BY_ID

FIX = Path(__file__).parent / "fixtures" / "lint" / "style13"
INFER = FIX / "infer"
CASES = sorted(p.stem for p in FIX.glob("*.sv"))
RULES = ("S3", "S4", "S7", "S9")
pytestmark = pytest.mark.skipif(tool_path("verilator") is None, reason="verilator not installed")


def marked(path: Path, rule: str) -> set[int]:
    return {i for i, text in enumerate(path.read_text().splitlines(), 1)
            if re.search(rf"//.*\b{rule}\b", text) and not text.lstrip().startswith("//")}


def found(report, rule: str) -> set[int]:
    return {v.line for v in report.violations if v.rule == rule}


def test_every_rule_has_its_pair():
    stems = {c.rsplit("_", 1)[0] for c in CASES}
    assert sorted(CASES) == sorted(f"{s}_{k}" for s in stems for k in ("flag", "pass"))
    assert stems == {"s3_chain", "s3_write", "s4_names", "s7_case", "s9_size", "s9_module",
                     "s9_lutram", "s9_bank", "s9_copy", "s9_attr", "s9_capture"}


@pytest.mark.parametrize("name", CASES)
def test_reported_lines_are_the_marked_ones(name):
    path = FIX / f"{name}.sv"
    report = core.lint_files([str(path)], run_tools=False)
    for rule in RULES:
        assert found(report, rule) == marked(path, rule), (rule, [v.format() for v in
                                                                  report.violations])
    own = name.split("_")[0].upper()
    if name.endswith("_flag"):
        assert marked(path, own), f"a flag fixture marks {own}"
    else:
        assert not marked(path, own)


def test_a_declared_register_bank_is_listed_with_its_flipflops():
    report = core.lint_files([str(FIX / "s9_bank_pass.sv")], run_tools=False)
    assert any("register bank `regs_q`: 2048 flip-flops" in n for n in report.notes), \
        report.notes


def test_storage_messages_name_size_and_reason():
    msgs = {v.line: v.message for v in core.lint_files(
        [str(FIX / "s9_module_flag.sv")], run_tools=False).violations if v.rule == "S9"}
    (msg,) = msgs.values()
    assert "32768 bits" in msg and "has a reset" in msg and "memory module" in msg
    msgs = [v.message for v in core.lint_files([str(FIX / "s9_copy_flag.sv")],
                                               run_tools=False).violations if v.rule == "S9"]
    assert any("`rf_q` (256 bits), declared at line" in m and "`rf_d` at an address" in m
               for m in msgs)


def test_a_memory_module_declares_its_array_unpacked(tmp_path):
    """The template of s9_module_pass with the array packed: yosys builds a packed array
    written by index from flip-flops (64 x 32: 2,080 flip-flops where the unpacked one
    takes LUT RAM), so it is no memory module."""
    text = (FIX / "s9_module_pass.sv").read_text().replace(
        "logic [DW-1:0] mem[WORDS];", "logic [WORDS-1:0][DW-1:0] mem;").replace(
        "s9_module_pass", "s9_packed")
    path = tmp_path / "s9_packed.sv"
    path.write_text(text)
    v = [x for x in core.lint_files([str(path)], run_tools=False).violations if x.rule == "S9"]
    assert len(v) == 1 and "packed array" in v[0].message, [x.format() for x in v]


def test_state_case_keywords_are_notes_in_round_one():
    """v1.3 S7 keeps the form hard and makes `unique` and `default` notes until round 2:
    s7_case_flag's b_state case has neither and is no finding, but is noted."""
    report = core.lint_files([str(FIX / "s7_case_flag.sv")], run_tools=False)
    notes = [n for n in report.notes if "S7 note" in n and "b_state_q" in n]
    assert len(notes) == 1 and "`unique`" in notes[0] and "`default` arm" in notes[0]
    assert not [n for n in report.notes if "S7 note" in n and "a_state_q" in n]


def test_the_rule_table_states_round_one():
    s3, s9 = BY_ID["S3"].checks, BY_ID["S9"].checks
    assert "one assignment per register per path" in s3 and "named" in s3
    assert "1,024 bits" in s9 and "memory module" in s9 and "register bank" in s9
    assert "reverse case" in BY_ID["S7"].checks and "note" in BY_ID["S7"].checks


TWO_IFS_TB = """module tb;
  logic clk = 1'b0, rst_n = 1'b0, clr = 1'b0, inc = 1'b0, c = 1'b0, we = 1'b0, wo = 1'b0;
  logic [1:0] wa = '0, wb = '0;
  logic [7:0] a = '0, y;
  s3_write_flag dut (.*);
  always #1 clk = ~clk;
  task automatic step(input logic cl, input logic i);
    clr = cl; inc = i; @(posedge clk); #0.5;
  endtask
  initial begin
    step(1'b0, 1'b0); rst_n = 1'b1;
    step(1'b0, 1'b1); step(1'b0, 1'b1); step(1'b0, 1'b1);
    step(1'b1, 1'b1);
    $display("AFTER_CLR_AND_INC %0d", dut.cnt_q);
    $finish;
  end
endmodule
"""


def test_the_rejected_two_if_counter_lets_the_increment_beat_the_clear(tmp_path):
    """Why S3 (f) rejects s3_write_flag's counter: SystemVerilog lets the later nonblocking
    assignment win, so a clear on the cycle of an increment does not clear (3 increments,
    then clear with increment: 4, not 0)."""
    tb = tmp_path / "tb.sv"
    tb.write_text(TWO_IFS_TB)
    obj = tmp_path / "obj"
    p = launch.verilator(["--binary", "--timing", "-Wno-fatal", "--top-module", "tb",
                          "--Mdir", str(obj), str(FIX / "s3_write_flag.sv"), str(tb)],
                         exe=tool_path("verilator") or "verilator", cwd=tmp_path)
    assert p.ok, p.tail(30)
    run = launch.run("tb", [], exe=str(obj / "Vtb"), cwd=tmp_path)
    assert "AFTER_CLR_AND_INC 4" in run.stdout, run.stdout


# -- inference: what yosys synth_xilinx builds from the accepted and the rejected forms ----


def _cells(path: Path, top: str, tmp: Path) -> dict[str, int]:
    exe = tool_path("yosys") or "yosys"
    stat = tmp / f"{top}.stat"
    subprocess.run([exe, "-q", "-p", f"read_verilog -sv {path}; synth_xilinx -family xcup "
                    f"-top {top}; tee -q -o {stat} stat"], capture_output=True, text=True,
                   timeout=300, check=True)
    out = stat.read_text()
    return {m.group(2): int(m.group(1)) for m in re.finditer(r"^\s+(\d+)\s+(\w+)$", out,
                                                              re.M)}


def _ff(cells: dict[str, int]) -> int:
    return sum(n for k, n in cells.items() if re.fullmatch(r"FD[CPRS]E?", k))


def _ram(cells: dict[str, int]) -> int:
    return sum(n for k, n in cells.items() if k.startswith(("RAM", "RAMB", "URAM")))


@pytest.mark.skipif(tool_path("yosys") is None, reason="yosys not installed")
def test_accepted_register_file_infers_no_worse_than_the_rejected_copy(tmp_path):
    """8 x 32 = 256 bits. Lint accepts the write by index and rejects the copy; the
    accepted form must take LUT RAM and no flip-flop, the copy a flip-flop per bit."""
    idx = core.lint_files([str(INFER / "rf_idx.sv")], run_tools=False)
    copy = core.lint_files([str(INFER / "rf_copy.sv")], run_tools=False)
    assert not found(idx, "S9") and not found(idx, "S3")
    assert found(copy, "S9")
    a = _cells(INFER / "rf_idx.sv", "rf_idx", tmp_path)
    r = _cells(INFER / "rf_copy.sv", "rf_copy", tmp_path)
    assert _ram(a) >= 1 and _ff(a) == 0, a
    assert _ff(r) >= 8 * 32, r


@pytest.mark.skipif(tool_path("yosys") is None, reason="yosys not installed")
def test_accepted_memory_modules_infer_ram_and_the_copy_does_not(tmp_path):
    """The template (1024 x 32, byte enables, read enable, registered read) and the LUT RAM
    template (64 x 32, two reads) each take RAM primitives and no flip-flop for the array;
    the 64 x 32 copy lint rejects takes 64 * 32 flip-flops and no RAM."""
    tpl = _cells(FIX / "s9_module_pass.sv", "s9_module_pass", tmp_path)
    assert _ram(tpl) >= 1 and _ff(tpl) == 0, tpl
    lut = _cells(FIX / "s9_lutram_pass.sv", "s9_lutram_pass", tmp_path)
    assert _ram(lut) >= 1 and _ff(lut) <= 32, lut  # the 32 flip-flops of one read register
    copy = _cells(INFER / "ram_copy.sv", "ram_copy", tmp_path)
    assert _ram(copy) == 0 and _ff(copy) >= 64 * 32, copy
    assert found(core.lint_files([str(INFER / "ram_copy.sv")], run_tools=False), "S9")
