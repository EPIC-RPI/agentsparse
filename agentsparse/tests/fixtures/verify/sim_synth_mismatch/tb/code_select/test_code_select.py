"""code_select against model/code_select.py::code_select on seeded operands."""

from __future__ import annotations

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge
from code_select import code_select
from config import PARAMS

from agentsparse.flow.tb import report
from agentsparse.verify.cases import Cases

DATA_W = PARAMS["DATA_W"]
N = 200


@cocotb.test()
async def test_select(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    dut.sel.value = dut.a.value = dut.b.value = dut.c.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    cases = Cases()  # seed from ASP_SEED (default 1), written to the testbench report
    sels = cases.values(width=2, n=N)
    ops = [cases.values(width=DATA_W, n=N) for _ in range(3)]
    for sel, a, b, c in zip(sels, *ops, strict=True):
        await FallingEdge(dut.clk)
        dut.sel.value, dut.a.value, dut.b.value, dut.c.value = sel, a, b, c
        await FallingEdge(dut.clk)
        want = code_select(sel, a, b, c)
        assert int(dut.y_q.value) == want, f"sel {sel}: got {int(dut.y_q.value)}, want {want}"
    report(vectors=N)
