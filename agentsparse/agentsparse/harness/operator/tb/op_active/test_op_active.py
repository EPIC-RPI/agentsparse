"""cocotb test of rtl/op_active.sv: the count after random port states equals
model/shell.py::active_cycles of the same cycles (run windows, clears, occupancy, ARVALID,
RVALID), read two cycles after the last driven cycle (the registered condition)."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.operator.model import shell
from agentsparse.harness.operator.tb.common import start_clock_and_reset


@cocotb.test()
async def active_matches_golden(dut):
    await start_clock_and_reset(dut, low=("clear", "run", "occupancy", "arvalid", "rvalid"))
    r = random.Random(3)
    for case in range(6):
        cycles = [{"clear": 1}] + [
            {"run": int(r.random() < 0.9), "occupancy": r.choice([0, 0, 0, 1, 5, 17]),
             "arvalid": int(r.random() < 0.2), "rvalid": int(r.random() < 0.3)}
            for _ in range(r.randint(1, 300))]
        for ev in cycles:
            dut.clear.value = ev.get("clear", 0)
            dut.run.value = ev.get("run", 0)
            dut.occupancy.value = ev.get("occupancy", 0)
            dut.arvalid.value = ev.get("arvalid", 0)
            dut.rvalid.value = ev.get("rvalid", 0)
            await RisingEdge(dut.clk)
        for name in ("clear", "run", "occupancy", "arvalid", "rvalid"):
            getattr(dut, name).value = 0
        await RisingEdge(dut.clk)
        await ReadOnly()
        assert int(dut.count.value) == shell.active_cycles(cycles), f"case {case}"
        await RisingEdge(dut.clk)
