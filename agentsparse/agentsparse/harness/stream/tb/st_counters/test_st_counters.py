"""cocotb test of rtl/st_counters.sv against model/counters.py::trace: random events, jobs
started and ended (out_last handshakes) at random, every cycle compared."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.stream.model import config
from agentsparse.harness.stream.model.counters import EVENT_KEYS, trace
from agentsparse.harness.stream.tb.common import P, start_clock_and_reset


@cocotb.test()
async def counters_match_golden(dut):
    await start_clock_and_reset(dut)
    rng = random.Random(4)
    cycles = []
    for cyc in range(3000):
        ev = {e: rng.random() < 0.4 for e in EVENT_KEYS}
        ev["out_last"] = ev["out_last"] and rng.random() < 0.05
        ev["start"] = cyc in (0, 5) or rng.random() < 0.01
        cycles.append(ev)
    want = trace(cycles)
    mask = (1 << P["CNT_W"]) - 1
    saw_done = 0
    for cyc, (ev, exp) in enumerate(zip(cycles, want, strict=True)):
        dut.start.value = int(ev["start"])
        for e in EVENT_KEYS:
            getattr(dut, e).value = int(ev[e])
        await ReadOnly()
        raw = int(dut.counters.value)
        got = {n: (raw >> (P["CNT_W"] * k)) & mask for k, n in enumerate(config.COUNTERS)}
        assert got == exp["counters"], f"cycle {cyc}: counters"
        assert int(dut.run.value) == exp["run"], f"cycle {cyc}: run"
        assert int(dut.done.value) == exp["done"], f"cycle {cyc}: done"
        saw_done += exp["done"]
        await RisingEdge(dut.clk)
    assert saw_done >= 3, "stimulus ended too few jobs"
