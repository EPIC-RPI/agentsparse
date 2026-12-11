"""cocotb test of hw/rtl/spa_cent.sv: the scores of model/op_spa.py::cent_scores for seeded
centroids and queries and the extremes (q_sum at its bounds, centroids at +-127), under
random input gaps and output back-pressure; a clear between frames; stream rules."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, signed, start
from op_spa import cent_scores

D, G_MAX, SW = PARAMS["D"], PARAMS["G_MAX"], PARAMS["SCORE_W"]
QS_W = 8 + G_MAX.bit_length()


class Beats:
    def __init__(self, cent, seed, p=0.7):
        raw = (np.asarray(cent).reshape(-1) & 0xFF).astype(np.uint8).tobytes()
        self.beats = [raw[i:i + 32] for i in range(0, len(raw), 32)]
        self.rng, self.p, self.offered, self.scores = random.Random(seed), p, False, []
        self.armed = False  # no beat in the clear cycle (the interface's rule)

    def drive(self, env):
        d = env.dut
        if self.armed and not self.offered and self.beats and self.rng.random() < self.p:
            self.offered = True
        d.c_valid.value = int(self.offered)
        if self.offered:
            d.c_data.value = int.from_bytes(self.beats[0], "little")
        d.s_ready.value = int(self.rng.random() < 0.5)

    def sample(self, env):
        d = env.dut
        if self.offered and int(d.c_ready.value):
            self.beats.pop(0)
            self.offered = False
        if int(d.s_valid.value) and int(d.s_ready.value):
            self.scores.append(signed(int(d.s_score.value), SW))


@cocotb.test()
async def scores_match_golden(dut):
    await start(dut, {"clear": 0, "q_sum": 0, "c_valid": 0, "c_data": 0, "s_ready": 0})
    rng = np.random.default_rng(4)
    cases = [(np.full((G_MAX, D), -127), np.full((5, D), 127)),
             (np.full((G_MAX, D), 127), np.full((3, D), 127)),
             (rng.integers(-127, 128, (G_MAX, D)), rng.integers(-127, 128, (40, D))),
             (rng.integers(-127, 128, (1, D)), rng.integers(-127, 128, (7, D)))]
    for k, (q, cent) in enumerate(cases):
        qq = np.zeros((G_MAX, D), dtype=np.int64)
        qq[:len(q)] = q
        qs = qq.sum(0)
        dut.q_sum.value = sum((int(v) & ((1 << QS_W) - 1)) << (QS_W * c) for c, v in enumerate(qs))
        dut.clear.value = 1
        h = Beats(cent, k)
        env = OperatorUnitEnv(dut, k, hooks=[h])
        await env.run(1)
        dut.clear.value = 0
        h.armed = True
        try:
            await env.run(20_000, until=lambda e, h=h, n=len(cent): len(h.scores) == n)
        except AssertionError:
            raise AssertionError(f"case {k}: {len(h.scores)} scores, {len(h.beats)} beats left") from None
        assert h.scores == cent_scores(qq, cent).tolist()
