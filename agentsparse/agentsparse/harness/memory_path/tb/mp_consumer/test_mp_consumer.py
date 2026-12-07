"""cocotb test of rtl/mp_consumer.sv against model/consumer.py::ready_pattern for sink and
throttled modes (a pattern with bit 31 set), and drain mode following drain_ready."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.memory_path.model.config import CONSUMER_MODES
from agentsparse.harness.memory_path.model.consumer import ready_pattern
from agentsparse.harness.memory_path.tb.common import start_clock_and_reset


@cocotb.test()
async def consumer_matches_golden(dut):
    await start_clock_and_reset(dut)
    rng = random.Random(10)
    dut.in_valid.value = 1
    dut.in_data.value = 0
    dut.in_last.value = 0
    dut.drain_ready.value = 0
    for mode, pattern in (("sink", 0), ("throttled", 0x8000_0001), ("throttled", 0xB6DB_6DB6),
                          ("drain", 0)):
        dut.mode.value = CONSUMER_MODES[mode]
        dut.pattern.value = pattern
        dut.start.value = 1
        dut.run.value = 0
        await RisingEdge(dut.clk)
        dut.start.value = 0
        dut.run.value = 1
        want = ready_pattern(mode, pattern, 100)
        for k in range(100):
            dr = rng.random() < 0.5
            dut.drain_ready.value = int(dr)
            await ReadOnly()
            exp = dr if want is None else want[k]
            assert int(dut.in_ready.value) == exp, f"{mode} {pattern:#x} cycle {k}"
            assert int(dut.drain_valid.value) == (mode == "drain")
            assert int(dut.accept.value) == exp
            await RisingEdge(dut.clk)
