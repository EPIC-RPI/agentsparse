"""cocotb bench of rtl/asp_fp_reg_stage.sv against model/asp_fp_reg_stage.py: random
words at WIDTH (ASP_TB_PARAMS), q checked each cycle against d one cycle earlier."""

import json
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly

from agentsparse.floorplan.model.asp_fp_reg_stage import reg_stage
from agentsparse.flow.tb import value_of


@cocotb.test()
async def q_is_d_one_cycle_late(dut):
    width = int(json.loads(os.environ.get("ASP_TB_PARAMS", "{}")).get("WIDTH", 1))
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    r = random.Random(width)
    seq = [r.getrandbits(width) for _ in range(300)]
    want = reg_stage(seq)
    await FallingEdge(dut.clk)
    for cyc, v in enumerate(seq):
        dut.d.value = v
        await ReadOnly()
        if want[cyc] is not None:
            assert value_of(dut.q) == want[cyc], f"cycle {cyc}"
        await FallingEdge(dut.clk)
