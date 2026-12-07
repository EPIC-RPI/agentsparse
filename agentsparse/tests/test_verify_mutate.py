"""asp mutate: mutant generation (pure Python) and, when the tools exist, a short run."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from agentsparse.hwtools.site import tool_path
from agentsparse.verify import mutate

FIXTURE = Path(__file__).parent / "fixtures" / "verify" / "sim_synth_mismatch"

SRC = """// Module: m
// Function: x > y in a comment must not be mutated
`include "params.svh"
module m (
    input  logic clk,
    input  logic [`W-1:0] a,
    input  logic [`W-1:0] b,
    output logic [`W-1:0] y_q
);
  logic [`W-1:0] y_d;  // a <= b here is a comment
  localparam int unsigned LIM = 3;
  always_comb begin
    y_d = y_q;
    if (a <= b && a != 0) y_d = a - b;
    else y_d = a & b;
  end
  always_ff @(posedge clk) y_q <= y_d;
endmodule
"""


def _by_op(muts: list[mutate.Mutant]) -> dict[str, list[mutate.Mutant]]:
    out: dict[str, list[mutate.Mutant]] = {}
    for m in muts:
        out.setdefault(m.op, []).append(m)
    return out


def test_candidates_skip_comments_ports_and_nonblocking_assignments() -> None:
    muts = mutate.candidates(SRC, "hw/rtl/m.sv")
    lines = {m.line for m in muts}
    assert not lines & {1, 2, 3, 4, 5, 6, 7, 8, 9, 10}  # header, ports, declaration dims
    rel = [m for m in muts if m.op == "rel"]
    assert [(m.line, m.original, m.replacement) for m in rel] == [(14, "<=", "<")]
    assert all(m.line != 17 for m in muts)  # `y_q <= y_d` is an assignment, not a compare
    ops = _by_op(muts)
    assert {"eq", "logic", "arith", "bit", "const", "cond", "stuck", "swap"} <= set(ops)
    assert any(m.original == "a - b" and m.replacement == "b - a" for m in ops["swap"])
    assert {m.replacement for m in ops["const"] if m.original == "3"} == {"2", "4"}


def test_apply_changes_one_point_only() -> None:
    muts = mutate.candidates(SRC, "hw/rtl/m.sv")
    m = next(x for x in muts if x.op == "eq")
    out = mutate.apply(SRC, m)
    assert out.count("a == 0") == 1 and out.replace("a == 0", "a != 0") == SRC


def test_stuck_and_inverted_conditions() -> None:
    muts = [m for m in mutate.candidates(SRC, "hw/rtl/m.sv") if m.op in ("cond", "stuck")]
    assert {m.replacement for m in muts} == {"!(a <= b && a != 0)", "1'b1", "1'b0"}


def test_sampling_is_deterministic() -> None:
    muts = mutate.candidates(SRC, "hw/rtl/m.sv")
    for i, m in enumerate(muts):
        m.id = f"m{i:04d}"
    a = [m.id for m in mutate.sample(muts, 5, seed=3)]
    b = [m.id for m in mutate.sample(muts, 5, seed=3)]
    c = [m.id for m in mutate.sample(muts, 5, seed=4)]
    assert a == b and len(a) == 5 and a != c
    assert len(mutate.sample(muts, None, seed=1)) == len(muts)


@pytest.mark.skipif(tool_path("yosys") is None, reason="yosys not installed")
def test_equivalence_proof(tmp_path: Path) -> None:
    gen = tmp_path / "gen"
    gen.mkdir()
    orig = tmp_path / "o" / "t.sv"
    mut_eq = tmp_path / "e" / "t.sv"
    mut_ne = tmp_path / "n" / "t.sv"
    body = ("module t (input logic clk, input logic [3:0] a, input logic [3:0] b, "
            "output logic [3:0] q);\n  always_ff @(posedge clk) q <= {};\nendmodule\n")
    for path, expr in ((orig, "a & b"), (mut_eq, "b & a"), (mut_ne, "a | b")):
        path.parent.mkdir()
        path.write_text(body.format(expr))
    assert mutate.equivalent(tmp_path, "t", [orig], [mut_eq], gen, tmp_path) is True
    assert mutate.equivalent(tmp_path, "t", [orig], [mut_ne], gen, tmp_path) is False


needs_sim = pytest.mark.skipif(
    any(tool_path(t) is None for t in ("verilator", "cocotb-config", "make")),
    reason="Verilator/cocotb not installed")


@needs_sim
def test_mutate_run_on_fixture(tmp_path: Path) -> None:
    study = tmp_path / "study"
    shutil.copytree(FIXTURE, study)
    sv = study / "hw" / "rtl" / "code_select.sv"  # the planted 'x fails RTL simulation now
    sv.write_text(sv.read_text().replace("default: y_d = 'x;", "default: y_d = '0;"))
    # the two stuck reset conditions: stuck-at-reset is killed; never-reset survives even
    # though y_q starts at a random value, because y_q is loaded every cycle and the
    # testbench never looks at it before driving (a reset no port can observe)
    result = mutate.run(study, max_mutants=None, seed=2, jobs=2, ops=("stuck",), echo=None)
    counts = result["counts"]
    assert result["run"] == 2 and counts["killed"] == 1 and counts["survived"] == 1
    survivor = next(m for m in result["mutants"] if m["status"] == "survived")
    assert survivor["replacement"] == "1'b0" and survivor["original"] == "!rst_n"
    from agentsparse import results

    rec = results.load(study)[-1]
    # the record is evidence about the testbench: ok (the run completed), survivors counted;
    # the command's verdict (exit code) is what fails on a survivor
    assert rec["tier"] == "sim_rtl" and rec["ok"] is True
    assert rec["metrics"]["mutants_survived"]["value"] >= 1 and not result["ok"]
    assert rec["metrics"]["mutants_total"]["value"] == 2
    assert rec["metrics"]["mutants_killed"]["value"] == 1
    assert "seed 2" in rec["note"] and "code_select.sv:37" in rec["note"]
