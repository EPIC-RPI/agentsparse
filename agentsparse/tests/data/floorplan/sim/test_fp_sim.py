"""cocotb bench of the simulated kernel (gen.py, sim/), the same before and after
`asp floorplan apply`: jobs started back to back (ap_start held high, a new scalar k given
in the cycle of each ap_done), the result stream stalled at random, and a second reset in
the middle of a job: every task, FIFO and relay station must come back clean (no word of
the interrupted job may appear afterwards, the jobs after it must be exact). Every output
word is checked against gen.sim_expected; the trace is written to $ASP_FP_TRACE so the
test can compare the two designs' outputs word for word."""

import importlib.util
import json
import os
import random
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge

from agentsparse.flow.tb import value_of

_spec = importlib.util.spec_from_file_location("floorplan_gen",
                                               Path(__file__).resolve().parents[1] / "gen.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)
KS = [3, 100, 7, 0, 55, 9, 1000, 2]  # before the second reset; the 5th is interrupted
KS_AFTER = [11, 4, 77, 300]  # after it
INTERRUPT_AFTER = 2  # words of the interrupted job seen before the reset
RESET_CYCLES = 3
MAX_CYCLES = 30000


class Run:
    def __init__(self, dut, r: random.Random, stall: float):
        self.dut, self.r, self.stall, self.cyc = dut, r, stall, 0

    async def cycle(self) -> tuple[int | None, bool]:
        """One cycle: the stall drawn, the word transferred (or None), ap_done."""
        await FallingEdge(self.dut.ap_clk)
        self.cyc += 1
        assert self.cyc < MAX_CYCLES, "hung"
        ready = int(self.r.random() >= self.stall)
        self.dut.res_ready.value = ready
        word = value_of(self.dut.res_data) if value_of(self.dut.res_valid) and ready else None
        return word, bool(value_of(self.dut.ap_done))

    async def jobs(self, ks: list[int]) -> list[int]:
        got, jobs = [], 0
        self.dut.k.value = ks[0]
        while jobs < len(ks):
            word, done = await self.cycle()
            if word is not None:
                got.append(word)
            if done:
                jobs += 1
                if jobs < len(ks):
                    self.dut.k.value = ks[jobs]  # sampled when the FSM starts the next job
        return got


async def reset(dut, cycles: int) -> None:
    dut.ap_rst_n.value = 0
    dut.ap_start.value = 0
    for _ in range(cycles):
        await FallingEdge(dut.ap_clk)
    dut.ap_rst_n.value = 1
    dut.ap_start.value = 1


@cocotb.test()
async def outputs_match_under_back_to_back_starts_stalls_and_a_second_reset(dut):
    r = random.Random(int(os.environ.get("ASP_FP_SEED", "5")))
    stall = float(os.environ.get("ASP_FP_STALL", "0.5"))
    cocotb.start_soon(Clock(dut.ap_clk, 10, unit="ns").start())
    dut.res_ready.value = 0
    dut.k.value = KS[0]
    await reset(dut, 6)
    run = Run(dut, r, stall)
    before = await run.jobs(KS[:4])
    # the fifth job: a few of its words, then the reset in the middle of it
    dut.k.value = KS[4]
    partial = []
    while len(partial) < INTERRUPT_AFTER:
        word, _done = await run.cycle()
        if word is not None:
            partial.append(word)
    dut.k.value = KS_AFTER[0]
    await reset(dut, RESET_CYCLES)
    after = await run.jobs(KS_AFTER)
    want_before = [w for k in KS[:4] for w in gen.sim_expected(k)]
    want_after = [w for k in KS_AFTER for w in gen.sim_expected(k)]
    if os.environ.get("ASP_FP_TRACE"):
        Path(os.environ["ASP_FP_TRACE"]).write_text(json.dumps(
            {"words": before + partial + after, "cycles": run.cyc}))
    assert before == want_before, f"before the reset: got {before}\nwant {want_before}"
    assert partial == gen.sim_expected(KS[4])[:INTERRUPT_AFTER]
    assert after == want_after, f"after the reset: got {after}\nwant {want_after}"
