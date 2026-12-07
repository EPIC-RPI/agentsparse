"""cocotb test of rtl/op_checksum.sv: after random beats with gaps, the checksum equals
model/shell.py::checksum of the beats in order once idle is high; clear restarts it."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.operator.model import shell
from agentsparse.harness.operator.tb.common import P, start_clock_and_reset


@cocotb.test()
async def checksum_matches_golden(dut):
    await start_clock_and_reset(dut, low=("clear", "beat_valid"))
    r = random.Random(2)
    bb = P["OUT_W"] // 8
    for case in range(5):
        dut.clear.value = 1
        await RisingEdge(dut.clk)
        dut.clear.value = 0
        beats = [bytes(r.randrange(256) for _ in range(bb)) for _ in range(r.randint(0, 40))]
        for b in beats:
            while r.random() < 0.3:  # gaps
                dut.beat_valid.value = 0
                await RisingEdge(dut.clk)
            dut.beat_valid.value = 1
            dut.beat_data.value = int.from_bytes(b, "little")
            await RisingEdge(dut.clk)
        dut.beat_valid.value = 0
        for _ in range(8):  # the register and the sums drain within 3 cycles
            await RisingEdge(dut.clk)
        await ReadOnly()
        assert int(dut.idle.value) == 1
        assert int(dut.checksum.value) == shell.checksum(beats, bb), f"case {case}"
        await RisingEdge(dut.clk)
