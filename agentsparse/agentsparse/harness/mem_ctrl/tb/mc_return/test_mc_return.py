"""cocotb test of rtl/mc_return.sv: slots allocated in arrival order (some reused), beats
written at random later cycles and in any order, retirement in order once a slot's beat
is there (a Python stand-in for the queue), random response back-pressure; the response
stream equals model/rdpath.py::return_stream of the slots in arrival order."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.mem_ctrl.model.rdpath import return_stream
from agentsparse.harness.mem_ctrl.tb.common import P, reset

N = 800


@cocotb.test()
async def return_matches_golden(dut):
    await reset(dut, {"alloc": 0, "alloc_tag": 0, "alloc_last": 0, "alloc_reuse": 0,
                      "wr_valid": 0, "wr_slot": 0, "wr_data": 0, "retire": 0, "rsp_ready": 0})
    rng = random.Random(15)
    r, bb = P["RET_DEPTH"], P["BEAT_BYTES"]
    ents = [(None if k and rng.random() < 0.1 else rng.randbytes(bb),
             rng.getrandbits(P["TAG_W"]), bool(rng.getrandbits(1))) for k in range(N)]
    written = [e[0] is None for e in ents]
    alloc = retired = 0
    got = []
    for _ in range(40 * N):
        # Allocate only with room (counted here: a value read before ReadOnly is stale).
        free = alloc - len(got) < r - P["RET_FIFO_DEPTH"] - 2
        a = alloc < N and free and rng.random() < 0.6
        dut.alloc.value = int(a)
        if a:
            dut.alloc_tag.value, dut.alloc_last.value = ents[alloc][1], int(ents[alloc][2])
            dut.alloc_reuse.value = int(ents[alloc][0] is None)
        todo = [k for k in range(retired, alloc) if not written[k]]
        wr = rng.choice(todo) if todo and rng.random() < 0.6 else None
        dut.wr_valid.value = int(wr is not None)
        if wr is not None:
            dut.wr_slot.value = wr % r
            dut.wr_data.value = int.from_bytes(ents[wr][0], "little")
        ret = retired < alloc and written[retired] and rng.random() < 0.8
        dut.retire.value = int(ret)
        dut.rsp_ready.value = int(rng.random() < 0.7)
        await ReadOnly()
        if a:
            assert int(dut.tail.value) == alloc % r and int(dut.room.value)
        if int(dut.rsp_valid.value) and int(dut.rsp_ready.value):
            got.append((int(dut.rsp_data.value).to_bytes(bb, "little"),
                        int(dut.rsp_tag.value), bool(int(dut.rsp_last.value))))
        alloc += int(a)
        retired += int(ret)
        if wr is not None:
            written[wr] = True  # the queue would mark it done from the next cycle
        await RisingEdge(dut.clk)
        if len(got) == N:
            break
    assert got == return_stream(ents)
