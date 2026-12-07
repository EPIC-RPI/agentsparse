"""hardware-style v1.3 after the adversarial review of its checker (2026-11-25). Each
fixture in tests/fixtures/lint/style13r/ marks every line lint must report with a
``// S<n>`` comment, written from the rule text; the notes the text promises are checked
by their words.

- S9 (d): a memory module writes at an address; a register file written word by word over
  a loop of decoded enables is flip-flops (flop_rf: yosys 2,048 flip-flops).
- S9 (b): every item of an attribute list is judged (attr_list).
- S3 (c): a word selected at a signal index is a named value only from storage, a
  registered array or a constant table (value); a step of a constant slice is a counter.
- S7: the missing `default` of a `unique case` is a note (nodefault); `inside` and a bit
  of the state in an `if` of the next-state block are findings (s7_forms).
- S9 (c): the size decided by the parameter defaults, 1,024 bits allowed and 1,025 not
  (size1024, size1025); the allowance is per module (two_arrays); a vector of single bits
  is no array of words (flags_big); a packed array inside the allowance is a note
  (packed_small); a memory module's assigns connect reads (mem_const).
- S4: stems are paired through concatenations (s4_concat).
- S3 (e), S5: a reset is a name by S5's list; an active-high test of rst_n is a finding;
  the reset branch loads slices, concatenations and constant words (reset)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from agentsparse.hwtools.site import tool_path
from agentsparse.lint import core

FIX = Path(__file__).parent / "fixtures" / "lint" / "style13r"
CASES = sorted(p.stem for p in FIX.glob("*.sv"))
RULES = ("S3", "S4", "S5", "S7", "S9")
pytestmark = pytest.mark.skipif(tool_path("verilator") is None, reason="verilator not installed")


def marked(path: Path, rule: str) -> set[int]:
    return {i for i, text in enumerate(path.read_text().splitlines(), 1)
            if re.search(rf"//.*\b{rule}\b", text) and not text.lstrip().startswith("//")}


def lint(name: str):
    return core.lint_files([str(FIX / f"{name}.sv")], run_tools=False)


@pytest.mark.parametrize("name", CASES)
def test_reported_lines_are_the_marked_ones(name):
    report = lint(name)
    for rule in RULES:
        got = {v.line for v in report.violations if v.rule == rule}
        assert got == marked(FIX / f"{name}.sv", rule), (rule, [v.format() for v in
                                                                report.violations])


def test_the_fixture_set():
    assert sorted(["attr_list", "flags_big", "flop_rf", "gen_flag", "gen_pass", "mem_const",
                   "nodefault", "packed_small", "reset", "s4_concat", "s7_forms", "size1024",
                   "size1025", "two_arrays", "two_mem_only", "value"]) == CASES


def test_a_unique_case_without_default_is_a_note_naming_the_default():
    notes = [n for n in lint("nodefault").notes if "S7 note" in n]
    assert len(notes) == 1 and "`default` arm" in notes[0] and "no `unique`" not in notes[0]
    # round 2 (v1.4) kept the keywords as notes: the note no longer promises a finding
    assert "required from round 2" not in notes[0] and "deferred" in notes[0]


def test_a_packed_array_inside_the_allowance_is_a_note_with_the_measured_fact():
    (note,) = [n for n in lint("packed_small").notes if "S9 note" in n]
    assert "packed array" in note and "flip-flops" in note and "unpacked" in note
    # a note, not a finding, until a vendor run on both forms; the
    # note says its cost is yosys's and that Vivado decides
    assert "a yosys measurement" in note and "Vivado not run" in note
    assert "a vendor run on both forms decides" in note


def test_messages_say_what_is_true():
    (v,) = [x for x in lint("flop_rf").violations if x.rule == "S9"]
    assert "word by word over a loop" in v.message and "2048 bits" in v.message
    (v,) = [x for x in lint("size1025").violations if x.rule == "S9"]
    assert "1025 bits" in v.message
    (v,) = [x for x in lint("two_arrays").violations if x.rule == "S9"]
    assert "2048 bits together" in v.message
    (v,) = [x for x in lint("reset").violations if x.rule == "S5"]
    assert "active high" in v.message
    copy = core.lint_files([str(Path(__file__).parent / "fixtures" / "lint" / "style13" /
                                "infer" / "rf_copy.sv")], run_tools=False)
    (v,) = [x for x in copy.violations if x.rule == "S9"]
    # v1.4 (A3): read whole the copy is exempt, so the message says where it is read at an
    # address instead of that the cells would be the same
    assert "it is read at an address (line 20, `rf_q[raddr]`)" in v.message


# -- S5's reset-name list: the contract's grammar is the checker's -----------------------------

CONTRACT = Path(__file__).resolve().parents[1] / "docs" / "contracts" / "hardware-style.md"


def _grammar_parts(text: str) -> list[tuple[str, ...]]:
    """`[a|b](c|d)` -> [("", "a", "b"), ("c", "d")]: a bracket is optional, a parenthesis
    is a required choice."""
    parts = []
    for opt, req in re.findall(r"\[([^\]]*)\]|\(([^)]*)\)", text):
        parts.append(("", *opt.split("|")) if opt else tuple(req.split("|")))
    return parts


def test_the_s5_reset_list_is_the_checkers_pattern():
    from agentsparse.lint import sv

    text = " ".join(CONTRACT.read_text().split())
    m = re.search(r"the names of the grammar `([^`]+)`", text)
    assert m, "S5 states its reset-name grammar"
    assert _grammar_parts(m.group(1)) == [tuple(p) for p in sv.RESET_PARTS]
    listed = re.search(r"\(a bracket is optional, `\|` separates choices; (.*?) among them\)",
                       text)
    examples = re.findall(r"`(\w+)`", listed.group(1))
    assert len(examples) >= 10 and all(sv.RESET_NAME.match(n) for n in examples), examples
    for name in ("rst_done", "reset_req", "soft_rst", "first_take"):
        assert not sv.RESET_NAME.match(name), name


def test_storage_messages_name_the_declaration_and_the_case():
    (v,) = [x for x in lint("gen_flag").violations if x.rule == "S9"]
    assert "4096 bits (4 copies in a generate loop)" in v.message, v.message
    assert re.search(r"declared at line \d+", v.message)
    (v,) = [x for x in lint("two_mem_only").violations if x.rule == "S9"]
    assert "holds only arrays" in v.message and "beside other logic" not in v.message
    assert "declared at line 18" in v.message and "declared at line 19" in v.message
    (v,) = [x for x in lint("two_arrays").violations if x.rule == "S9"]
    assert "beside other logic" in v.message
