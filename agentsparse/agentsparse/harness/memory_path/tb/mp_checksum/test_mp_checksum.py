"""cocotb test of rtl/mp_checksum.sv against model/checksum.py::fletcher64: random beats
with random gaps, a clear between two streams."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.memory_path.model.checksum import fletcher64
from agentsparse.harness.memory_path.tb.common import P, start_clock_and_reset


@cocotb.test()
async def checksum_matches_golden(dut):
    await start_clock_and_reset(dut)
    rng = random.Random(8)
    bb = P["OUT_BYTES"]  # the checksum sees whole output beats
    dut.beat_valid.value = 0
    for n in (500, 77):
        dut.clear.value = 1
        await RisingEdge(dut.clk)
        dut.clear.value = 0
        beats = [rng.randbytes(bb) for _ in range(n)]
        k = 0
        while k < n:
            v = rng.random() < 0.7
            dut.beat_valid.value = int(v)
            dut.beat_data.value = int.from_bytes(beats[k], "little")
            k += v
            await RisingEdge(dut.clk)
        dut.beat_valid.value = 0
        for _ in range(3):
            await RisingEdge(dut.clk)
        await ReadOnly()
        assert int(dut.idle.value) == 1
        assert int(dut.checksum.value) == fletcher64(b"".join(beats), bb), f"n={n}"
        await RisingEdge(dut.clk)
