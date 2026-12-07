"""cocotb test of rtl/mc_first_set.sv against model/sched.py::first_set (sparse random
requests, empty and single-bit corners)."""

import random

import cocotb

from agentsparse.harness.mem_ctrl.model.sched import first_set
from agentsparse.harness.mem_ctrl.tb.common import MP, combinational


@cocotb.test()
async def first_set_matches_golden(dut):
    n = MP["N"]
    rng = random.Random(2)
    cases = [{"req": rng.getrandbits(n) & rng.getrandbits(n) & rng.getrandbits(n)}
             for _ in range(300)] + [{"req": 0}, {"req": 1 << (n - 1)}, {"req": 1}]

    def golden(x):
        found, idx = first_set(x["req"], n)
        return {"found": int(found), "idx": idx if found else None}

    await combinational(dut, cases, golden)
