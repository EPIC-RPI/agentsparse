"""cocotb test of hw/rtl/spa_smax_ref.sv: frames of entry candidates (random ones, a rise
by more than 63, rises by 1 and 63, a falling and an equal candidate, the extremes of a
41-bit reference, one query rising while another falls), each taken after a random gap;
a new frame's start between them. Checked at every take: up and resc against
model/op_spa.py::ref_update (up saturated at 63); after it, m."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, start
from op_spa import ref_update

G = PARAMS["G_MAX"]
REF_W = PARAMS["Y_W"] - PARAMS["FY"] + 1
RMASK = (1 << REF_W) - 1
UP_MAX = 63


def _signed(v, bits):
    return v - (1 << bits) if v >> (bits - 1) else v


class Feed:
    def __init__(self, mbs, seed):
        self.mbs, self.rng = list(mbs), random.Random(seed)
        self.armed, self.offer = False, False
        self.got = []  # (up, resc, m after the take)
        self.after = False

    def drive(self, env):
        d = env.dut
        self.offer = self.armed and bool(self.mbs) and self.rng.random() < 0.4
        d.take.value = int(self.offer)
        if self.mbs:
            d.mb.value = sum((int(v) & RMASK) << (REF_W * g) for g, v in enumerate(self.mbs[0]))

    def sample(self, env):
        d = env.dut
        if self.after:  # m one cycle after the take
            m = int(d.m.value)
            self.got[-1].append([_signed((m >> (REF_W * g)) & RMASK, REF_W) for g in range(G)])
            self.after = False
        if self.offer:
            up = int(d.up.value)
            self.got.append([[(up >> (6 * g)) & 63 for g in range(G)], int(d.resc.value)])
            self.mbs.pop(0)
            self.after = True


def _frames(rng):
    lo, hi = -(1 << (REF_W - 1)), (1 << (REF_W - 1)) - 1
    yield [rng.integers(-200, 200, G) for _ in range(8)]
    yield [np.full(G, -5), np.full(G, 100), np.full(G, 101), np.full(G, 164), np.full(G, 164),
           np.full(G, 0)]
    yield [np.full(G, lo), np.full(G, hi), np.full(G, lo)]
    yield [np.array([0, 10, -10, 3][:G] + [0] * (G - 4)),
           np.array([5, 2, -10, 70][:G] + [0] * (G - 4))]
    yield [np.full(G, 7)]


@cocotb.test()
async def decisions_match_golden(dut):
    await start(dut, {"start": 0, "take": 0, "mb": 0})
    rng = np.random.default_rng(17)
    for k, mbs in enumerate(_frames(rng)):
        f = Feed(mbs, k)
        env = OperatorUnitEnv(dut, k, hooks=[f])
        dut.start.value = 1
        await env.run(1)
        dut.start.value = 0
        f.armed = True
        await env.run(10_000, until=lambda e, f=f: not f.mbs and not f.after)
        m = None
        for i, (mb, (up, resc, m_after)) in enumerate(zip(mbs, f.got, strict=True)):
            m, up_want = ref_update(m, mb)
            assert up == np.minimum(up_want, UP_MAX).tolist(), (k, i)
            assert resc == int(bool((up_want > 0).any())), (k, i)
            assert m_after == m.tolist(), (k, i)
