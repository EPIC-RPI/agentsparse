"""``asp prove`` of ``rtl/op_eng_sr_gate.sv`` (soft reset with engines) on its property
file ``harness/operator/fv/op_eng_sr_gate_props.sv``, and the same proof failing on each
of four planted mutations: no dropping in a hold, quiet
blind to a response, quiet blind to an outstanding burst, the pending request lost."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsparse.harness.operator import kernel
from agentsparse.harness.operator.model import config
from agentsparse.verify import prove

TOOLS = prove.tools()
needs_sby = pytest.mark.skipif(not TOOLS["ok"],
                               reason=f"yosys with read_slang, sby, z3: {TOOLS['missing']}")
RTL = kernel.RTL_DIR / "op_eng_sr_gate.sv"
PROPS = Path(kernel.__file__).parent / "fv" / "op_eng_sr_gate_props.sv"
MUTATIONS = {
    "no_drop": ("assign rsp_ready   = hold ? 1'b1 : u_rsp_ready;",
                "assign rsp_ready   = u_rsp_ready;"),
    "quiet_rsp": ("&& !arvalid && !rsp_valid;", "&& !arvalid;"),
    "quiet_occ": ("!pend_q && occupancy == '0 && !arvalid", "!pend_q && !arvalid"),
    "lost_pending": ("assign req_valid   = hold ? pend_q : u_req_valid;",
                     "assign req_valid   = hold ? 1'b0 : u_req_valid;"),
}


def _prove(tmp: Path, rtl: Path) -> prove.Proof:
    gen = tmp / "gen"
    config.emit(gen)
    return prove.prove_one("op_eng_sr_gate", prove.parse(PROPS), [rtl], [gen], {},
                           tmp / "run", timeout=300)


@needs_sby
def test_gate_proves(tmp_path):
    r = _prove(tmp_path, RTL)
    assert r.status == "proven", r


@needs_sby
@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_gate_mutation_is_caught(tmp_path, name):
    old, new = MUTATIONS[name]
    text = RTL.read_text()
    assert old in text, name
    bad = tmp_path / "op_eng_sr_gate.sv"
    bad.write_text(text.replace(old, new))
    r = _prove(tmp_path, bad)
    assert r.status == "counterexample", (name, r)
