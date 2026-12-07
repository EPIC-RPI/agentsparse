"""cocotb test of rtl/mc_refresh.sv against model/refresh.py::refresh_trace over three
refresh intervals with random bank state."""

import random

import cocotb

from agentsparse.harness.mem_ctrl.model.refresh import refresh_trace
from agentsparse.harness.mem_ctrl.tb.common import P, clocked, reset

IDLE = dict(bank_open=0, bank_pre_ok=0, bank_act_ok=0, ref_ok=0)


@cocotb.test()
async def refresh_matches_golden(dut):
    await reset(dut, IDLE)
    rng = random.Random(6)
    full = (1 << P["NB"]) - 1
    inputs = []
    for _ in range(3 * P["T_REFI"] + 50):
        opened = rng.getrandbits(P["NB"]) if rng.random() < 0.5 else 0
        inputs.append(dict(bank_open=opened,
                           bank_pre_ok=opened if rng.random() < 0.3 else 0,
                           bank_act_ok=full & ~opened if rng.random() < 0.5 else 0,
                           ref_ok=int(rng.random() < 0.7)))
    want = refresh_trace(inputs, P)
    assert sum(o["cmd_ref"] for o in want) >= 2, "stimulus reached too few refreshes"
    await clocked(dut, inputs, want)
