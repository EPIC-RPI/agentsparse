"""cocotb bench of rtl/asp_fp_rst_stage.sv against model/asp_fp_rst_stage.py: rst_n
held low for a few cycles, then random pulses (one-cycle ones included), stage_rst_n
checked each cycle."""

import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly

from agentsparse.floorplan.model.asp_fp_rst_stage import rst_stage
from agentsparse.flow.tb import value_of


@cocotb.test()
async def stage_rst_n_is_registered_rst_n(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    r = random.Random(7)
    seq = [0, 0, 0, *(int(r.random() > 0.2) for _ in range(400))]
    want = rst_stage(seq)
    await FallingEdge(dut.clk)
    for cyc, v in enumerate(seq):
        dut.rst_n.value = v
        await ReadOnly()
        if want[cyc] is not None:
            assert value_of(dut.stage_rst_n) == want[cyc], f"cycle {cyc}"
        await FallingEdge(dut.clk)
