"""cocotb test of hw/rtl/tkm_drain.sv: output beats and out_last from
model/tkm.py::drain_beats for random, extreme (the most negative and positive sums) and
zero accumulators, an always-ready and a throttled consumer, two frames in a row."""

import cocotb
import numpy as np
from cocotb.triggers import RisingEdge

from agentsparse.harness.operator.units.topk_matvec.model import tkm
from agentsparse.harness.operator.units.topk_matvec.tb.common import (
    MP,
    Env,
    P,
    Ram,
    clock_and_reset,
)

LANES = MP["BEAT_W"] // P["W_W"]


def ram_words(acc):
    mask = (1 << P["ACC_W"]) - 1
    return {b: sum((int(v) & mask) << (P["ACC_W"] * j)
                   for j, v in enumerate(acc[b * LANES:(b + 1) * LANES]))
            for b in range(len(acc) // LANES)}


class Go:
    def __init__(self):
        self.done = 0

    def drive(self, env):
        env.dut.go.value = int(env.cycle == 0)

    def sample(self, env):
        self.done += int(env.dut.done.value)


@cocotb.test()
async def drain_matches_golden(dut):
    await clock_and_reset(dut, {"go": 0, "out_ready": 0})
    rng = np.random.default_rng(8)
    m, lim = P["N_OUT"], 1 << (P["ACC_W"] - 1)
    cases = [rng.integers(-lim, lim, m), np.resize([-lim, lim - 1, 0, -1], m),
             np.zeros(m, dtype=int)]
    for case, acc in enumerate(cases):
        for p_out in (1.0, 0.4):
            go = Go()
            env = Env(dut, seed=case, rams=[Ram(ram_words(acc))], p_out=p_out, hooks=[go])
            await env.run(20 * m + 50, until=lambda e, g=go: g.done == 1)
            want = tkm.drain_beats(acc, MP)
            assert env.out == want, f"case {case}"
            assert env.lasts == [len(want) - 1]
            if p_out == 1.0:
                assert env.out_cycles == tkm.drain_cycles(P, MP)
            await RisingEdge(dut.clk)
