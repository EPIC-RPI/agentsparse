"""cocotb test of hw/rtl/tkm_select.sv: the kept (index, x) in order from
model/tkm.py::select_pass for both slots, top-k (k = 1, a middle k, all-tie data where
the tie rule decides, -128) and dense, with a FIFO that is always ready and one that is
often full; the decision cycle of each element from model/tkm.py::select_cycles."""

import random

import cocotb
import numpy as np
from cocotb.triggers import RisingEdge

from agentsparse.harness.operator.units.topk_matvec.model import tkm
from agentsparse.harness.operator.units.topk_matvec.tb.common import (
    Env,
    P,
    Ram,
    act_words,
    clock_and_reset,
    signed,
)


class Fifo:
    def __init__(self, slot, thr, take, dense, p, seed):
        self.cfg = (slot, thr, take, dense)
        self.p, self.rng = p, random.Random(seed)
        self.got, self.cycles, self.done = [], [], []

    def drive(self, env):
        d = env.dut
        d.go.value = int(env.cycle == 0)
        d.stop.value = 0
        d.slot.value, d.thr.value, d.take.value, d.dense.value = self.cfg
        d.sel_ready.value = int(self.rng.random() < self.p)

    def sample(self, env):
        d = env.dut
        if int(d.sel_valid.value) and int(d.sel_ready.value):
            self.got.append((int(d.sel_idx.value), signed(int(d.sel_x.value), P["ACT_W"])))
            self.cycles.append(env.cycle)
        if int(d.done.value):
            self.done.append(env.cycle)


@cocotb.test()
async def select_matches_golden(dut):
    await clock_and_reset(dut, {"go": 0, "stop": 0, "sel_ready": 0})
    rng = np.random.default_rng(5)
    n = P["N_IN"]
    xs = [rng.integers(-128, 128, n), np.full(n, -7), np.resize([-128, 3, 0, 127], n)]
    ram = Ram(act_words(xs[:2]))
    case = 0
    for f, x in enumerate(xs):
        if f == 2:
            ram.words = act_words([x, xs[1]])  # slot 0 now holds xs[2]
        for k, dense in ((1, False), (n // 4, False), (n - 1, False), (n, True)):
            for p in (1.0, 0.4):
                thr, take = tkm.front_frame(x, k, dense, P)
                fifo = Fifo(f % 2, thr, take, int(dense), p, case)
                env = Env(dut, seed=case, rams=[ram], hooks=[fifo])
                await env.run(4 * n + 50, until=lambda e, g=fifo: bool(g.done))
                want = tkm.select_pass(x, thr, take, dense)
                assert fifo.got == want, f"x{f} k={k} p={p}"
                if p == 1.0:
                    assert fifo.cycles == [tkm.select_cycles(i) for i, _ in want]
                    assert fifo.done == [tkm.select_cycles(n - 1)]
                case += 1
                await RisingEdge(dut.clk)
