"""cocotb test of rtl/st_checksum.sv against model/checksum.py::fletcher: random words
accepted with gaps, a clear between two streams."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.stream.model.checksum import fletcher
from agentsparse.harness.stream.tb.common import P, start_clock_and_reset


@cocotb.test()
async def checksum_matches_golden(dut):
    await start_clock_and_reset(dut)
    rng = random.Random(3)
    for n in (1, 50, 400):
        dut.clear.value = 1
        dut.beat_valid.value = 0
        await RisingEdge(dut.clk)
        dut.clear.value = 0
        sent = []
        while len(sent) < n:
            valid = rng.random() < 0.7
            word = rng.getrandbits(P["OUT_W"])
            dut.beat_valid.value = int(valid)
            dut.beat_data.value = word
            if valid:
                sent.append(word)
            await RisingEdge(dut.clk)
        dut.beat_valid.value = 0
        await ReadOnly()
        assert int(dut.checksum.value) == fletcher(sent, P["OUT_W"]), f"n={n}"
        await RisingEdge(dut.clk)
