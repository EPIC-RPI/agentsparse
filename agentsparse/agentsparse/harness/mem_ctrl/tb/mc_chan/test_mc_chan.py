"""cocotb test of rtl/mc_chan.sv against model/chan.py::chan_trace (random pending ACT,
RD and REF across bank groups, most of them issued)."""

import random

import cocotb

from agentsparse.harness.mem_ctrl.model.chan import chan_trace
from agentsparse.harness.mem_ctrl.tb.common import P, clocked, reset

IDLE = dict(act_fire=0, rd_fire=0, ref_fire=0, act_pend=0, rd_pend=0, act_bg=0, rd_bg=0)


@cocotb.test()
async def chan_matches_golden(dut):
    await reset(dut, IDLE)
    rng = random.Random(5)
    inputs = []
    for _ in range(3000):
        x = dict(act_pend=int(rng.random() < 0.3), rd_pend=int(rng.random() < 0.4),
                 act_bg=rng.randrange(P["NBG"]), rd_bg=rng.randrange(P["NBG"]))
        for k in ("act", "rd"):
            x[f"{k}_fire"] = int(x[f"{k}_pend"] and rng.random() < 0.8)
        x["ref_fire"] = int(rng.random() < 0.002)
        inputs.append(x)
    await clocked(dut, inputs, chan_trace(inputs, P))
