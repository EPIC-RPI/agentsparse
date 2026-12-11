"""cocotb test of hw/rtl/spa_exp_rom.sv: every entry of model/op_spa.py::exp_entry, one cycle
after its address, in a seeded order."""

import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge
from config import PARAMS

from op_spa import exp_entry


@cocotb.test()
async def every_entry(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    dut.rst_n.value, dut.rd_addr.value = 0, 0
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    order = list(range(1 << PARAMS["EXP_F"])) * 2
    random.Random(3).shuffle(order)
    prev = None
    for a in order:
        dut.rd_addr.value = a
        await RisingEdge(dut.clk)
        await FallingEdge(dut.clk)
        assert int(dut.rd_data.value) == exp_entry(a), a
        prev = a
    assert prev is not None
