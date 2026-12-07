"""cocotb test of rtl/mp_counters.sv against model/counters.py::count, read with the
module's timing from model/counters.py::visible: random events, run windows and a clear
mid-way; at the end the inputs go idle and the values must equal count() of the whole
trace (the last events are not lost when run falls)."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.memory_path.model import config
from agentsparse.harness.memory_path.model.counters import count, visible
from agentsparse.harness.memory_path.tb.common import P, start_clock_and_reset

EVENTS = ("req_fire", "rsp_fire", "req_stall", "rsp_stall", "out_fire", "out_stall")


@cocotb.test()
async def counters_match_golden(dut):
    await start_clock_and_reset(dut)
    rng = random.Random(9)
    trace = []
    for cyc in range(2000):
        ev = {e: rng.random() < 0.4 for e in EVENTS}
        ev.update(start=cyc in (0, 900), run=rng.random() < 0.8,
                  req_beats=rng.randint(1, P["MAX_BURST"]),
                  occupancy=rng.randint(0, P["MAX_OUTSTANDING"]))
        trace.append(ev)
        dut.clear.value = int(ev["start"])
        dut.run.value = int(ev["run"])
        dut.req_beats.value = ev["req_beats"]
        dut.occupancy.value = ev["occupancy"]
        for e in EVENTS:
            getattr(dut, e).value = int(ev[e])
        await RisingEdge(dut.clk)
        if cyc % 97 == 0 or cyc == 1999:
            await ReadOnly()
            assert read(dut) == visible(trace, len(trace)), f"cycle {cyc}"
            await RisingEdge(dut.clk)
            trace.append(dict(ev))  # the extra edge repeats the same inputs
    # inputs idle (run low): the values settle to the whole trace, nothing lost
    dut.run.value = 0
    dut.clear.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    await ReadOnly()
    assert read(dut) == count(trace), "final values"


def read(dut) -> dict[str, int]:
    raw = int(dut.counters.value)
    return {n: (raw >> (64 * k)) & (2**64 - 1) for k, n in enumerate(config.COUNTERS)}
