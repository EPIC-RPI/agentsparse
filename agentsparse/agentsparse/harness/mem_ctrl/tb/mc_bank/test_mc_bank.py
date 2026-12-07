"""cocotb test of rtl/mc_bank.sv (bank B=3) against model/bank.py::bank_trace: random
pending commands to this bank and others, each issued (or dropped) only when the golden
bank allows it."""

import random

import cocotb

from agentsparse.harness.mem_ctrl.model.bank import BankModel, bank_trace
from agentsparse.harness.mem_ctrl.tb.common import P, clocked, reset

B = 3
IDLE = dict(act_fire=0, pre_fire=0, prea_fire=0, rd_fire=0, row_pend=0, rd_pend=0,
            row_bank=0, act_row=0, rd_bank=0)


@cocotb.test()
async def bank_matches_golden(dut):
    await reset(dut, IDLE)
    rng = random.Random(4)
    shadow, inputs = BankModel(P, B), []
    for _ in range(2000):
        o, x = shadow.outputs(IDLE), dict(IDLE)
        r = rng.random()
        bank = B if rng.random() < 0.8 else (B + 1) % P["NB"]
        act = pre = False
        if r < 0.3 and (o["act_ok"] or bank != B):
            act = True
            x.update(row_pend=1, row_bank=bank, act_row=rng.getrandbits(P["ROW_W"]))
        elif r < 0.45 and (o["pre_ok"] or bank != B):
            pre = True
            x.update(row_pend=1, row_bank=bank)
        elif r < 0.47:
            x.update(prea_fire=1)
        if rng.random() < 0.4 and o["rd_ok"]:
            x.update(rd_pend=1, rd_bank=B)
        keep = rng.random() < 0.8  # a pending command that is dropped does not issue
        x["act_fire"], x["pre_fire"] = int(act and keep), int(pre and keep)
        x["rd_fire"] = int(x["rd_pend"] and keep)
        inputs.append(x)
        shadow.step(x)
    await clocked(dut, inputs, bank_trace(inputs, P, B))
