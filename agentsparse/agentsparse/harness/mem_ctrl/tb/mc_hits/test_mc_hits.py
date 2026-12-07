"""cocotb test of rtl/mc_hits.sv against model/hits.py::hits_trace: entries on a few banks
and rows, random ACT / PRE / PREA and allocations against a random bank state."""

import random

import cocotb

from agentsparse.harness.mem_ctrl.model.hits import hits_trace
from agentsparse.harness.mem_ctrl.tb.common import P, clocked, reset

W = {"e_bank": P["BANK_W"], "e_row": P["ROW_W"], "bank_row": P["ROW_W"]}


@cocotb.test()
async def hits_match_golden(dut):
    d, nb = P["QUEUE_DEPTH"], P["NB"]
    rng = random.Random(17)
    rows = [rng.getrandbits(P["ROW_W"]) for _ in range(3)]
    banks = [rng.randrange(nb) for _ in range(3)]
    e_bank = [rng.choice(banks) for _ in range(d)]
    e_row = [rng.choice(rows) for _ in range(d)]
    idle = dict(alloc=0, alloc_idx=0, alloc_bank=0, alloc_row=0, bank_open=0,
                bank_row=[0] * nb, act_fire=0, pre_fire=0, prea_fire=0, cmd_bank=0,
                cmd_row=0, e_bank=e_bank, e_row=e_row)
    await reset(dut, {k: v for k, v in idle.items() if not isinstance(v, list)})
    inputs = []
    for _ in range(2000):
        kind = rng.random()
        x = dict(idle, bank_open=rng.getrandbits(nb),
                 bank_row=[rng.choice(rows) for _ in range(nb)],
                 cmd_bank=rng.choice(banks), cmd_row=rng.choice(rows),
                 act_fire=int(kind < 0.2), pre_fire=int(0.2 <= kind < 0.3),
                 prea_fire=int(0.3 <= kind < 0.32), alloc=int(rng.random() < 0.3),
                 alloc_idx=rng.randrange(d), alloc_bank=rng.choice(banks),
                 alloc_row=rng.choice(rows))
        inputs.append(x)
    await clocked(dut, inputs, [{"hit_vec": h} for h in hits_trace(inputs, P)], W)
