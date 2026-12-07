"""cocotb bench of rtl/asp_rst_bridge.sv against model/asp_rst_bridge.py: rst_n held low
for a few cycles, then random pulses (one-cycle ones included), rst_ni checked each cycle
one cycle later."""

import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly

from agentsparse.flow.tb import value_of
from agentsparse.harness.lib.model.asp_rst_bridge import bridge


@cocotb.test()
async def rst_ni_is_registered_rst_n(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    r = random.Random(5)
    seq = [0, 0, 0, *(int(r.random() > 0.2) for _ in range(400))]
    want = bridge(seq)
    await FallingEdge(dut.clk)
    for cyc, v in enumerate(seq):
        dut.rst_n.value = v
        await ReadOnly()
        if want[cyc] is not None:
            assert value_of(dut.rst_ni) == want[cyc], f"cycle {cyc}"
        await FallingEdge(dut.clk)
