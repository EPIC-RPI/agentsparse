"""The composed proof ``harness/operator/fv/op_seq_hostpath_props.sv`` (package SQ4, item
6): the host gate, the crossbar (vendored PULP ``axi_lite_xbar``) and the sequencer's
register block joined as the kernel joins them, proven to let no host write reach the
shell while a program runs (the proof itself runs in ``test_operator_seq.py`` with the
other sequencer proofs). Here: the same proof fails on each weakening that should break
it, so it is not vacuous: a gate that never drops, a gate whose window decode is too
wide, a START pulse one cycle late (the start race the gate's own proof assumes), and a
crossbar that hands the sequencer's write the host's data (the AW/W pairing; a register
block latching a W it has not taken is an equivalent mutant: the W is held stable)."""

from __future__ import annotations

import pytest

from agentsparse.harness.operator.kernel import RTL_DIR
from agentsparse.verify import prove

TOOLS = prove.tools()
needs_sby = pytest.mark.skipif(not TOOLS["ok"],
                               reason=f"yosys with read_slang, sby, z3: {TOOLS['missing']}")
MUTATIONS = {
    "gate_never_drops": (
        "op_seq_hostgate",
        "assign drop_now  = busy && !in_window && s_awaddr != SOFT_RESET;",
        "assign drop_now  = 1'b0;"),
    "gate_window_too_wide": (
        "op_seq_hostgate",
        "assign in_window = s_awaddr >= SEQ_BASE && s_awaddr < SEQ_END;",
        "assign in_window = s_awaddr >= SEQ_BASE - 'h100 && s_awaddr < SEQ_END;"),
    "start_one_cycle_late": (
        "op_seq_regs",
        "  assign start       = start_q;",
        "  logic start_qq;\n  always_ff @(posedge clk) start_qq <= rst_n && start_q;\n"
        "  assign start       = start_qq;"),
    "xbar_crossed_data": (  # the sequencer's W carries the host's data
        "op_seq_xbar",
        "slv_req[1].w = '{data: s1_wdata, strb: s1_wstrb};",
        "slv_req[1].w = '{data: s0_wdata, strb: s1_wstrb};"),
}
FAILS = {"xbar_crossed_data": "op_seq_hostpath.a_regs_pair"}


@needs_sby
@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_hostpath_mutation_is_caught(tmp_path, name):
    module, old, new = MUTATIONS[name]
    files, design_of, inc = prove.harness_props("operator")
    pf = next(f for f in files if f.module == "op_seq_hostpath")
    text = (RTL_DIR / f"{module}.sv").read_text()
    assert text.count(old) == 1, name
    bad = tmp_path / f"{module}.sv"
    bad.write_text(text.replace(old, new))
    design = [bad if p.name == bad.name else p for p in design_of("op_seq_hostpath")]
    assert bad in design
    r = prove.prove_one("op_seq_hostpath", pf, design, inc, {}, tmp_path / "run",
                        timeout=300)
    assert r.status == "counterexample", (name, r)
    assert FAILS.get(name, "op_seq_hostpath.a_no_host_aw_busy") in r.failed, r.failed
