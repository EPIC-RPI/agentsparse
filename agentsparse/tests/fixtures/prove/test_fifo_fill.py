"""Fills asp_fifo with the pop side stalled, then drains it, keeping the valid/ready
contract. It checks nothing itself: the bound properties do (tests/test_verify_prove.py)."""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge


@cocotb.test()
async def fill_then_drain(dut):
    cocotb.start_soon(Clock(dut.clk, 2, unit="ns").start())
    dut.rst_n.value = 0
    dut.push_valid.value = 0
    dut.push_data.value = 0
    dut.pop_ready.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    sent = 0
    for _ in range(12):  # offer 8 words while nothing pops
        if sent < 8:
            dut.push_valid.value = 1
            dut.push_data.value = 0x10 + sent
        await RisingEdge(dut.clk)
        if sent < 8 and dut.push_ready.value:
            sent += 1
        await FallingEdge(dut.clk)
        dut.push_valid.value = 1 if sent < 8 else 0
        if sent < 8:
            dut.push_data.value = 0x10 + sent
    dut.pop_ready.value = 1
    for _ in range(12):
        await RisingEdge(dut.clk)
