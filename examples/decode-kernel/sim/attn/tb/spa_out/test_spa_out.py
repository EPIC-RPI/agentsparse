"""cocotb test of hw/rtl/spa_out.sv: the output words of model/op_spa.py::out_beats for
frames of g = 1 .. G_MAX queries (int64 extremes included), out_last on the frame's last
beat and done with it; random row gaps and output back-pressure; stream rules."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, start
from op_spa import out_beats
from tbkit import monitor

D, G, VL = PARAMS["D"], PARAMS["G_MAX"], PARAMS["VLANES"]
M = (1 << 64) - 1


class Rows:
    def __init__(self, rows, seed):
        self.rows, self.rng, self.offered, self.beats, self.lasts, self.done = list(rows), random.Random(seed), False, [], [], 0

    def drive(self, env):
        d = env.dut
        if not self.offered and self.rows and self.rng.random() < 0.6:
            self.offered = True
        d.r_valid.value = int(self.offered)
        if self.offered:
            row, den, ql, last = self.rows[0]
            d.r_row.value = sum((int(v) & M) << (64 * i) for i, v in enumerate(row))
            d.r_den.value, d.r_qlast.value, d.r_last.value = int(den) & M, ql, last
        d.out_ready.value = int(self.rng.random() < 0.6)

    def sample(self, env):
        d = env.dut
        if self.offered and int(d.r_ready.value):
            self.rows.pop(0)
            self.offered = False
        if int(d.out_valid.value) and int(d.out_ready.value):
            self.beats.append(int(d.out_data.value).to_bytes(32, "little"))
            self.lasts.append(int(d.out_last.value))
        self.done += int(d.done.value)


@cocotb.test()
async def words_match_golden(dut):
    await start(dut, {k: 0 for k in ("r_valid", "r_row", "r_den", "r_qlast", "r_last", "out_ready")})
    rng = np.random.default_rng(18)
    mon = None
    for k, g in enumerate([G, 1, 3, 2]):
        acc = rng.integers(-(1 << 62), 1 << 62, (G, D))
        den = rng.integers(0, 1 << 40, G)
        if k == 0:
            acc[0, :3] = [-(1 << 63), (1 << 63) - 1, -1]
        rows = []
        for q in range(g):
            for r in range(D // VL):
                last_row = r == D // VL - 1
                rows.append((acc[q, r * VL:(r + 1) * VL], den[q], int(last_row),
                             int(last_row and q == g - 1)))
        h = Rows(rows, k)
        env = OperatorUnitEnv(dut, k, hooks=[h])
        mon = mon or monitor(env, {"r": ["row", "den", "qlast", "last"]})
        await env.run(20_000, until=lambda e, h=h: h.done == 1)
        assert b"".join(h.beats) == out_beats(acc, den, g), k
        assert h.lasts == [0] * (len(h.lasts) - 1) + [1]
    mon.check()
