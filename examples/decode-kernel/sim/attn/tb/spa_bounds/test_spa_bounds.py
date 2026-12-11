"""cocotb test of hw/rtl/spa_bounds.sv: per tier the mode (none, all, threshold) and, for
a threshold, the C_i-th largest score and its tie budget of model/op_spa.py::kth_select,
for tier tables with empty tiers, repeated boundaries, boundaries at and past n_cand, four
distinct boundaries, the kernel's budgets (B70: 16 + 54 pages, B140: 32 + 108) at
N_CAND_MAX candidates, and seeded random tables; the scores streamed on h first
(spa_select's first-digit histogram)."""

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, Ram, signed, start
from op_spa import kth_select

SW = PARAMS["SCORE_W"]
CW = (PARAMS["N_CAND_MAX"]).bit_length()


@cocotb.test()
async def modes_and_thresholds_match_golden(dut):
    await start(dut, {"start": 0, "n_cand": 0, "tier_n": 0, "rd_data": 0, "h_clear": 0,
                      "h_valid": 0, "h_score": 0})
    rng = np.random.default_rng(9)
    cases = [(rng.integers(-1000, 1000, 20).tolist(), [3, 0, 4, 100]),
             ([4, 4, 4, 4, 4, 4], [1, 1, 0, 3]),
             (rng.integers(-5, 5, 33).tolist(), [0, 0, 33, 1]),
             (rng.integers(-(1 << 23), 1 << 23, 64).tolist(), [63, 0, 0, 0]),
             ([1, 2], [1, 65535, 65535, 65535]),
             (rng.integers(-(1 << 23), 1 << 23, 90).tolist(), [2, 11, 30, 40]),
             (rng.integers(-2, 3, 77).tolist(), [1, 1, 1, 1]),
             (rng.integers(-(1 << 23), 1 << 23, PARAMS["N_CAND_MAX"]).tolist(), [16, 54, 0, 0]),
             (rng.integers(-9, 9, PARAMS["N_CAND_MAX"]).tolist(), [32, 108, 0, 0])]
    for _ in range(30):
        n = int(rng.integers(1, 200))
        cases.append((rng.integers(-(1 << int(rng.integers(1, 24))), 1 << 10, n).tolist(),
                      [int(rng.integers(0, n + 1)) if rng.random() < 0.8 else 0
                       for _ in range(4)]))
    for i, (s, ns) in enumerate(cases):
        env = OperatorUnitEnv(dut, i, rams=[Ram({a: v & ((1 << SW) - 1) for a, v in enumerate(s)})])
        dut.h_clear.value = 1  # the h stream: a clear, then one score a cycle
        await env.run(1)
        dut.h_clear.value = 0
        for v in s:
            dut.h_valid.value, dut.h_score.value = 1, v & ((1 << SW) - 1)
            await env.run(1)
        dut.h_valid.value = 0
        await env.run(2)
        dut.n_cand.value = len(s)
        dut.tier_n.value = sum(n << (16 * j) for j, n in enumerate(ns))
        dut.start.value = 1
        await env.run(1)
        dut.start.value = 0
        await env.run(400_000, until=lambda e: int(e.dut.done.value) == 1)
        mode, thr, take = int(dut.mode.value), int(dut.thr.value), int(dut.take.value)
        c = 0
        for j, n in enumerate(ns):
            c += n
            m = (mode >> (2 * j)) & 3
            if c == 0:
                assert m == 0, (i, j)
            elif c >= len(s):
                assert m == 1, (i, j)
            else:
                assert m == 2, (i, j)
                got = (signed((thr >> (SW * j)) & ((1 << SW) - 1), SW),
                       (take >> (CW * j)) & ((1 << CW) - 1))
                assert got == kth_select(s, c), (i, j, got)
