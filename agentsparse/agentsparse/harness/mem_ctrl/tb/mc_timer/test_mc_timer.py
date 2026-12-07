"""cocotb test of rtl/mc_timer.sv against model/timers.py::timer_trace (random starts,
and pending commands that are a superset of them)."""

import random

import cocotb

from agentsparse.harness.mem_ctrl.model.timers import timer_trace
from agentsparse.harness.mem_ctrl.tb.common import MP, clocked, reset


@cocotb.test()
async def timer_matches_golden(dut):
    await reset(dut, {"start": 0, "pend": 0})
    rng = random.Random(1)
    ins = []
    for _ in range(600):
        pend = rng.random() < 0.2
        ins.append((pend and rng.random() < 0.7, pend))
    want = timer_trace(ins, MP["N"])
    await clocked(dut, [{"start": int(s), "pend": int(p)} for s, p in ins],
                  [{"ok": int(o), "ok_next": int(n)} for o, n in want])
