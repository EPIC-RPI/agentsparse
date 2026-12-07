"""cocotb test of rtl/mc_pick_oldest.sv against model/sched.py::pick_oldest."""

import random

import cocotb

from agentsparse.harness.mem_ctrl.model.sched import pick_oldest
from agentsparse.harness.mem_ctrl.tb.common import P, after_mask, combinational


def golden(x):
    found, idx = pick_oldest(x["req"], x["head"], P["QUEUE_DEPTH"])
    return {"found": int(found), "idx": idx}


@cocotb.test()
async def pick_matches_golden(dut):
    rng = random.Random(3)
    d = P["QUEUE_DEPTH"]
    cases = [{"req": rng.getrandbits(d) & rng.getrandbits(d) & rng.getrandbits(d),
              "head": rng.randrange(d)} for _ in range(400)]
    cases += [{"req": 0, "head": 1}, {"req": 1 << (d - 1), "head": d - 1}]
    for c in cases:
        c["after"] = after_mask(c["head"], d)
    await combinational(dut, cases, golden)
