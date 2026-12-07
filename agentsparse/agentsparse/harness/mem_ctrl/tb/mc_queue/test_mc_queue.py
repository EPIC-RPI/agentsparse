"""cocotb test of rtl/mc_queue.sv against model/queue.py (QueueModel behind queue_trace,
stepped online so stimulus can follow its state): allocations with reuse and a return
buffer that is sometimes full, commands for waiting entries, data arriving out of order,
retirement at the head."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.mem_ctrl.model.queue import QueueModel, queue_trace
from agentsparse.harness.mem_ctrl.tb.common import P, check, drive, reset

IDLE = dict(in_valid=0, in_bank=0, in_row=0, in_col=0, in_reuse=0, in_slot=0, room=1,
            col_fire=0, col_idx=0, row_fire=0, row_idx=0, done_valid=0, done_slot=0)
W = {"e_bank": P["BANK_W"], "e_row": P["ROW_W"], "e_col": P["COL_W"], "e_slot": P["RA_W"]}
ARRAYS = tuple(W)


@cocotb.test()
async def queue_matches_golden(dut):
    assert queue_trace([IDLE], P)[0]["count"] == 0  # the golden this module mirrors (G1)
    await reset(dut, IDLE)
    rng = random.Random(8)
    d, slot = P["QUEUE_DEPTH"], 0
    m, issued = QueueModel(P), set()
    for cyc in range(3000):
        alloc = [(m.head + k) % d for k in range(m.count)]
        x = dict(IDLE, in_valid=int(rng.random() < 0.6), in_bank=rng.randrange(P["NB"]),
                 in_row=rng.getrandbits(P["ROW_W"]), in_col=rng.getrandbits(P["COL_W"]),
                 in_reuse=int(rng.random() < 0.1), in_slot=slot, room=int(rng.random() < 0.9))
        waiting = [e for e in alloc if m.wait[e]]
        if waiting and rng.random() < 0.5:
            x.update(col_fire=1, col_idx=rng.choice(waiting))
        if alloc and rng.random() < 0.4:
            x.update(row_fire=1, row_idx=rng.choice(alloc))
        pending = sorted(issued)
        if pending and rng.random() < 0.4:
            e = rng.choice(pending)
            x.update(done_valid=1, done_slot=m.slot[e])
        exp = m.outputs(x)
        drive(dut, x)
        await ReadOnly()
        check(dut, exp, cyc, skip=lambda k: k in ARRAYS)
        for name in ARRAYS:
            got = int(getattr(dut, name).value)
            for e in alloc:
                v = (got >> (e * W[name])) & ((1 << W[name]) - 1)
                assert v == exp[name][e], f"cycle {cyc}: {name}[{e}]"
        if x["col_fire"]:
            issued.add(x["col_idx"])
        if x["done_valid"]:
            issued.discard(x["done_slot"] % d)
        slot = (slot + exp["alloc"]) % P["RET_DEPTH"]
        m.step(x)
        await RisingEdge(dut.clk)
