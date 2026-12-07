"""Stress fixtures: legal SystemVerilog-2012 a hand-written parser is likely to mishandle,
with what lint must report on each (tests/fixtures/lint/stress/, one module per file; every
fixture also passes ``verilator --lint-only`` and ``verible-verilog-syntax``).

The statement rules now read Verilator's tree (lint/vtree.py; 2026-11-23: every
fixture gave the same findings on the tree as on the parser it replaced). Six of them were
bugs of that structure parser before the attribute filter, statement labels and instance
arrays were handled; lint reported, before the fix:

- attr_stmt: an attribute before a statement: "could not parse", S3-S10 skipped
- attr_if_ff: an attribute before the reset `if`: two false S3 and a false S4 (`rst_n`)
- attr_port: an attribute on a port: the port took the previous port's direction, so the
  combinational valid-from-ready path (S6) was missed
- label_stmt_ff: a statement label on a register assignment: false S3 and S4 (`l_upd`)
- label_stmt_comb: a statement label in always_comb: a false latch (S3) on the label
- inst_array_noparam: an instance array without a parameter list was read as a declaration,
  so the vendor primitive (S9) was missed

Two known gaps remain, recorded here so a change is deliberate: a function body is not
inspected (function_body: its magic number is not an S8 finding), and an unsized based
literal (`'h5A`) is not a magic number (unsized_based_magic).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsparse import lint
from agentsparse.hwtools.site import tool_path
from agentsparse.lint import sv, tools, vtree

needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not found (lint reads its tree)")

STRESS = Path(__file__).parent / "fixtures" / "lint" / "stress"

EXPECTED: dict[str, list[tuple[str, int]]] = {
    "ansi_shared_type": [],  # S6 path: yosys, test_valid_on_ready_through_yosys
    "assign_pattern": [],
    "attr_if_ff": [],
    "attr_port": [],  # S6 path: yosys, test_valid_on_ready_through_yosys
    "attr_stmt": [],
    "case_inside_range": [],
    "cast_magic": [("S8", 15)],
    "comb_multi_assign": [],
    "concat_lhs": [],
    "else_if_enable": [],
    "enum_fsm": [],
    "fsm_plain": [("S7", 18)],
    "function_body": [],  # known gap: function bodies are not inspected
    "gen_case": [],
    "gen_for_block": [],
    "gen_if_else": [],
    "hier_ref": [],
    "ifdef_ff_header": [],
    "ifdef_synthesis": [],  # the `else (simulation) branch holds an `always @`
    "inside_expr": [],
    "inst_array": [("S9", 15)],
    "inst_array_noparam": [("S9", 14)],
    "interface_port": [],
    "label_stmt_comb": [],
    "label_stmt_ff": [],
    "macro_expr": [("S3", 27)],
    "magic_in_ff_index": [("S8", 19)],  # `x_q[5] <= a[5]` is a bit-move (S3 since 2026-11-24)
    "multidim_packed": [],
    "nested_generate": [],
    "nonansi_ports": [],  # S6 path: yosys, test_valid_on_ready_through_yosys
    "sens_comma": [("S5", 17)],  # asynchronous reset: synchronous only since 2026-11-20
    "streaming_op": [],
    "struct_field_ff": [],
    "struct_packed": [],
    "unpacked_port": [],
    "unsized_based_magic": [],  # known gap: `'h5A` is not taken as a magic number
    "vendor_attr_decl": [("S9", 19)],  # v1.3: an intent attribute without a reason; the
    # 16 x 8 memory written by index is storage of at most 1,024 bits, no finding
}


def test_every_fixture_has_an_expectation():
    modules = {p.stem for p in STRESS.glob("*.sv")} - {"stream_if"}
    assert modules == set(EXPECTED)


@needs_verilator
@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_stress_fixture(name):
    report = lint.lint_files([STRESS / f"{name}.sv"], run_tools=False,
                             include_dirs=[STRESS / "lib"])
    assert sorted((v.rule, v.line) for v in report.violations) == EXPECTED[name], \
        [v.format() for v in report.violations]
    assert not any("could not parse" in n for n in report.notes), report.notes


def test_attribute_does_not_shift_port_directions():
    mod = sv.load(STRESS / "attr_port.sv", "attr_port.sv").modules[0]
    assert {p.name: p.direction for p in mod.ports} == {
        "in_valid": "input", "in_ready": "output", "out_valid": "output", "out_ready": "input"}


def test_instance_arrays_are_instances():
    for name in ("inst_array", "inst_array_noparam"):
        mod = sv.load(STRESS / f"{name}.sv", f"{name}.sv").modules[0]
        assert [(i.type_name, i.name) for i in mod.instances] == [("LUT1", "u_lut")]
        assert "u_lut" not in {d.name for d in mod.decls}


@pytest.mark.skipif(tools.find("verilator", "verilator") is None, reason="no verilator")
def test_statement_label_is_not_a_target():
    path = STRESS / "label_stmt_ff.sv"
    t = vtree.run(path, [], [STRESS / "lib"], tools.find("verilator", "verilator"))
    mod = vtree.modules(t.link, path, t.meta)[0]
    ff = mod.always("always_ff")[0]
    targets = {n for s in sv.walk_st(sv.statements(vtree.kids(ff, "stmtsp")))
               if s.kind == "assign" for n in sv.target_names(s.lhs)}
    assert targets == {"x_q"}


S6_PATHS = {"ansi_shared_type": 10, "attr_port": 11, "nonansi_ports": 16}


@pytest.mark.skipif(tool_path("yosys") is None, reason="yosys not installed")
@pytest.mark.parametrize("name", sorted(S6_PATHS))
def test_valid_on_ready_through_yosys(name):
    """The S6 path check runs on yosys's elaborated design (lint/cone.py), so the port
    directions these fixtures stress are yosys's; the line is the parser's."""
    from agentsparse.lint import core

    f = sv.load(STRESS / f"{name}.sv", f"{name}.sv", [STRESS / "lib"])
    report = lint.LintReport(root=None)
    core._run_cone(report, [f], [STRESS / f"{name}.sv"], [STRESS / "lib"])
    assert [(v.rule, v.line) for v in report.violations] == [("S6", S6_PATHS[name])], \
        (report.notes, [v.format() for v in report.violations])
