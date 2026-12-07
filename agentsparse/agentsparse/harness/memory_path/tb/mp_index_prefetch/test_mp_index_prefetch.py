"""cocotb test of rtl/mp_index_prefetch.sv against model/index_gather.py::prefetch: the
entries handed on, in list order, for several lists and block sizes under random
consumer readiness (and, with an always-ready consumer, the cycle of each entry from
model/index_gather.py::prefetch_head_cycles); the length register changing before start
must not start reads."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.memory_path.model import index_gather as ig
from agentsparse.harness.memory_path.tb.common import P, start_clock_and_reset

BASE = 0x4_0000_0000
# A page-aligned base just under a 4 GiB boundary and indices whose offsets reach past
# 2**32: the address's low half carries into the high half, and the high half adds.
CARRY_BASE = 0x4_FFFF_F000
CARRY_IDX = [0, 7, 8, 1 << 23, (1 << 23) + 5, (1 << 31) - 1, (1 << 32) - 1, 9]


@cocotb.test()
async def prefetch_matches_golden(dut):
    await start_clock_and_reset(dut)
    mon = attach(dut, streams=["ent"], fields={"ent": ["pstart", "addr", "idx"]},
                 fifos=[(dut.u_fifo, 8)])
    rng = random.Random(14)
    dut.start.value = 0
    dut.ent_ready.value = 0
    dut.tbl_data.value = 0
    cases = [("scattered", 50, 4, 0.5), ("contiguous", 9, 1, 0.5), ("runs", 70, 2, 0.5),
             ("contiguous", 1, 8, 0.5), ("scattered", 40, 16, 1.0), (CARRY_IDX, 0, 16, 0.5)]
    for k, (pattern, n, block, p_ready) in enumerate(cases):
        if isinstance(pattern, list):
            idx, base = pattern, CARRY_BASE
        else:
            idx, base = ig.make_indices(pattern, n, seed=k, start=124), BASE
        n = len(idx)
        dut.cfg_base.value, dut.log2b.value = base, block.bit_length() - 1
        dut.cfg_len.value = len(idx)  # set early, as the host does: no read may start yet
        for _ in range(5):
            await RisingEdge(dut.clk)
            await ReadOnly()
            assert not int(dut.ent_valid.value), "entries before start"
        await RisingEdge(dut.clk)
        dut.start.value = 1
        await RisingEdge(dut.clk)
        dut.start.value = 0
        got, at, nxt = [], [], 0
        for cyc in range(1, 20 * n + 51):  # cycle 0 was the start cycle
            dut.ent_ready.value = int(rng.random() < p_ready)
            dut.tbl_data.value = idx[nxt] if nxt < len(idx) else 0
            await ReadOnly()
            nxt = int(dut.tbl_addr.value)
            if int(dut.ent_valid.value) and int(dut.ent_ready.value):
                got.append((bool(int(dut.ent_pstart.value)), int(dut.ent_addr.value),
                            int(dut.ent_idx.value)))
                at.append(cyc)
            await RisingEdge(dut.clk)
        assert got == ig.prefetch(idx, block, P, base), f"case {k}"
        if p_ready == 1.0:
            assert at == ig.prefetch_head_cycles(n), f"case {k}: timing {at[:4]}"
    mon.check()
