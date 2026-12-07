"""cocotb test of rtl/mc_policy.sv against model/policy.py::policy: the registered outputs
in cycle t+1 equal the golden function of the inputs in cycle t."""

import random

import cocotb

from agentsparse.harness.mem_ctrl.model.policy import policy
from agentsparse.harness.mem_ctrl.tb.common import P, after_mask, clocked, reset

W = {"e_bank": P["BANK_W"]}


@cocotb.test()
async def policy_matches_golden(dut):
    d, nb = P["QUEUE_DEPTH"], P["NB"]
    rng = random.Random(18)
    await reset(dut, {"wait_vec": 0, "hit_vec": 0, "head": 0, "bank_open": 0})
    inputs = [dict(wait_vec=rng.getrandbits(d) & rng.getrandbits(d), hit_vec=rng.getrandbits(d),
                   e_bank=[rng.randrange(nb) for _ in range(d)], head=rng.randrange(d),
                   bank_open=rng.getrandbits(nb)) for _ in range(500)]
    for x in inputs:
        x["after"] = after_mask(x["head"], d)
    want = [{"hit_waiting": 0, "old_valid": 0, "old_conflict": 0}]
    for x in inputs[:-1]:
        o = policy(x, P)
        if not o["old_valid"]:
            o.update(old_idx=None, old_bank=None)
        want.append(o)
    await clocked(dut, inputs, want, W)
