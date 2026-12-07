"""kept_counter against model/sparsify.py::kept_count: random valid / ready / keep, and a
reset in mid-count (the count must return to RESET_COUNT, then count afresh)."""

from __future__ import annotations

import cocotb
import numpy as np
from agentsparse.flow.tb import Bench
from cocotb.triggers import FallingEdge, ReadOnly
from sparsify import RESET_COUNT, kept_count

IDLE = {"in_valid": 0, "in_ready": 0, "in_keep": 0}


async def _count(dut, rng, cycles):
    """Drive random valid / ready / keep for ``cycles`` cycles from a count of zero and
    check the count against the golden model."""
    transferred = []
    for _ in range(cycles):
        valid, ready, keep = (int(b) for b in rng.integers(0, 2, 3))
        dut.in_valid.value, dut.in_ready.value, dut.in_keep.value = valid, ready, keep
        await ReadOnly()
        if valid and ready:
            transferred.append(bool(keep))
        await FallingEdge(dut.clk)
    dut.in_valid.value = 0
    await FallingEdge(dut.clk)
    assert dut.count.value.to_unsigned() == kept_count(np.array(transferred), RESET_COUNT)


@cocotb.test()
async def test_counts_only_kept_transfers(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    await _count(dut, np.random.default_rng(5), 600)


@cocotb.test()
async def test_reset_mid_count(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    rng = np.random.default_rng(6)
    await bench.reset_mid_activity(lambda: _count(dut, rng, 200), after_cycles=100,
                                   idle={"count": RESET_COUNT}, inputs=IDLE)


@cocotb.test()
async def test_idle_stream_counts_nothing(dut):
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "in_ready": 1, "in_keep": 1})
    for _ in range(10):
        await FallingEdge(dut.clk)
    assert dut.count.value.to_unsigned() == kept_count(np.array([], dtype=bool))
