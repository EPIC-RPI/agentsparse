"""lz_count against model/lz_count.py::lz_count. Each test starts with a reset
(agentsparse.flow.tb.Bench) while the count of the test before is still held: the new
test's clock rises in the time step its reset is asserted, so the gls capture samples
reset low with the count not yet cleared, while the netlist's asynchronously cleared
flops show zero (asp gls does not compare cycles with reset held)."""

from __future__ import annotations

import cocotb
from cocotb.triggers import FallingEdge, RisingEdge
from lz_count import lz_count

from agentsparse.flow.tb import Bench, report


async def _count(dut, cycles: int) -> None:
    n = 0
    for k in range(cycles):
        assert dut.count.value.to_unsigned() == n
        assert (dut.zeros.value.to_unsigned(), int(dut.empty.value)) == lz_count(n)
        en = k % 3 != 0
        dut.en.value = int(en)
        await RisingEdge(dut.clk)
        n += int(en)
        await FallingEdge(dut.clk)  # the next test starts here, clock low, count held


@cocotb.test()
async def test_count(dut):
    bench = Bench(dut)
    await bench.start(idle={"en": 0})
    await _count(dut, 120)


@cocotb.test()
async def test_count_after_reset(dut):
    bench = Bench(dut)
    await bench.start(idle={"en": 0})
    await _count(dut, 80)
    report(vectors=200)
