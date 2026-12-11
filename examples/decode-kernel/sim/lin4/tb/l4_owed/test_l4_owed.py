"""cocotb test of hw/rtl/l4_owed.sv against model/l4c.py::owed: random grants and ends
(never an end with nothing outstanding), both in one cycle, runs that fill the counter to
its top and empty it, and a reset with grants outstanding."""

import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import FallingEdge

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4c_tb import P, l4c  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

IDLE = {"inc": 0, "dec": 0}


def _events(rng, n, top):
    ev, count = [], 0
    for i in range(n):
        fill = (i // 80) % 2 == 0                      # climb to the top, then drain
        inc = int(count < top and rng.random() < (0.8 if fill else 0.2))
        dec = int(count > 0 and rng.random() < (0.2 if fill else 0.8))
        ev.append((inc, dec))
        count += inc - dec
    return ev


async def _check(bench, ev):
    want = l4c.owed(ev)
    for i, (inc, dec) in enumerate(ev):
        got = await bench.peek("some", {"inc": inc, "dec": dec}) if False else \
            (await bench.peek_many({"inc": inc, "dec": dec}, ("some",)))["some"]
        assert bool(got) == want[i], (i, got, want[i])


@cocotb.test()
async def owed_matches_golden(dut):
    rng = random.Random(95)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    top = (1 << P["RUNQ_W"]) - 1
    ev = _events(rng, 600, top)
    await _check(bench, ev)
    assert max(sum(i - d for i, d in ev[:k]) for k in range(len(ev))) == top
    report(vectors=len(ev))


@cocotb.test()
async def a_reset_clears_what_is_outstanding(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    await _check(bench, [(1, 0), (1, 0), (1, 0)])
    dut.rst_n.value = 0
    for _ in range(2):
        await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    await _check(bench, [(0, 0), (1, 0), (0, 1), (0, 0)])
    report(vectors=1)
