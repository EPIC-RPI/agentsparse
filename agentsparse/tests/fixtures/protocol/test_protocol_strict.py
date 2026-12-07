"""The planted ``drop`` violation under the default (strict) monitor: the monitor's
ProtocolError must fail this test by itself (tests/test_stream_sim.py expects a failure)."""

import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge
from test_protocol_plant import BUG, _drive

from agentsparse.harness.lib.monitor import attach


@cocotb.test()
async def strict_monitor_fails(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.bug.value = BUG
    for name in ("in_valid", "out_ready", "push_valid", "pop_ready", "req_valid", "rsp_valid"):
        getattr(dut, name).value = 0
    dut.rst_n.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    attach(dut, streams=["out"])
    await _drive(dut, random.Random(7), 400)
