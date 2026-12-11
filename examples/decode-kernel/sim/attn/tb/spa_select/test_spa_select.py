"""cocotb test of hw/rtl/spa_select.sv: for both lanes at once, the k-th largest score and
its tie budget from model/op_spa.py::kth_select, on seeded score sets, many-way ties,
all-equal scores, the extremes of SCORE_W bits, a single score, scores that share their
high digits; every k of a set in lane 0 beside a second k in lane 1 (the same k, k = 1,
k = n, a k inside the same tie run, a random one, and k = 0: the lane idles). The score RAM
is a registered-read model (tb.common.Ram); the scores streamed on h first (the first
digit's histograms), once per set, as spa_rank streams them while it stores them: the
first select after the store scans those histograms, every later one streams its first
pass, and both are checked; the first select's cycles must be shorter by the stream."""

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, Ram, signed, start
from op_spa import kth_select

SW = PARAMS["SCORE_W"]
CW = PARAMS["N_CAND_MAX"].bit_length()
LO, HI = -(1 << (SW - 1)), (1 << (SW - 1)) - 1
LANES = 2  # spa_select's default


async def feed_scores(dut, env, scores):
    """The h stream: a clear, then one score a cycle (with gaps)."""
    dut.h_clear.value = 1
    await env.run(1)
    dut.h_clear.value = 0
    for i, v in enumerate(scores):
        dut.h_valid.value, dut.h_score.value = 1, v & ((1 << SW) - 1)
        await env.run(1)
        dut.h_valid.value = 0
        if i % 3 == 0:
            await env.run(1)
    await env.run(2)


async def _select(dut, env, ks, n):
    """One select of the lanes' ks: per lane (thr, take), and the cycles to done."""
    dut.k.value = sum(k << (CW * lane) for lane, k in enumerate(ks))
    dut.n.value, dut.start.value = n, 1
    await env.run(1)
    dut.start.value = 0
    t0 = env.cycle
    await env.run(400_000, until=lambda e: int(e.dut.done.value) == 1)
    thr, take = int(dut.thr.value), int(dut.take.value)
    got = [(signed((thr >> (SW * lane)) & ((1 << SW) - 1), SW),
            (take >> (CW * lane)) & ((1 << CW) - 1)) for lane in range(LANES)]
    return got, env.cycle - t0


def partners(rng, s, k):
    """Second-lane ks for a first-lane k: the same, the ends, one in k's tie run, random."""
    n = len(s)
    order = sorted(s, reverse=True)
    run = [j + 1 for j, v in enumerate(order) if v == order[k - 1]]
    return sorted({k, 1, n, run[0], run[-1], int(rng.integers(1, n + 1)), 0})


@cocotb.test()
async def every_k_matches_golden(dut):
    await start(dut, {"start": 0, "k": 0, "n": 0, "rd_data": 0, "h_clear": 0, "h_valid": 0,
                      "h_score": 0})
    rng = np.random.default_rng(6)
    sets = [rng.integers(LO, HI + 1, 37).tolist(),
            rng.integers(-3, 4, 29).tolist(),          # many-way ties
            [5] * 9, [LO, HI, 0, -1, LO, HI, 1], [123],
            (0x2AAA00 + rng.integers(0, 1 << 7, 45)).tolist(),  # high digits shared
            rng.integers(-50000, 50000, 300).tolist()]
    for i, s in enumerate(sets):
        ram = Ram({a: v & ((1 << SW) - 1) for a, v in enumerate(s)})
        env = OperatorUnitEnv(dut, i, rams=[ram])
        await feed_scores(dut, env, s)
        ks = range(1, len(s) + 1) if len(s) < 64 else [1, 2, 16, 150, 299, 300]
        first = None
        for k in ks:
            for k2 in partners(rng, s, k):
                got, cyc = await _select(dut, env, [k, k2], len(s))
                assert got[0] == kth_select(s, k), (i, k, k2, got)
                if k2:
                    assert got[1] == kth_select(s, k2), (i, k, k2, got)
                first = first or (k, k2, got, cyc)
        # the first select again: the same results, its first pass now streamed (n more)
        got, cyc = await _select(dut, env, list(first[:2]), len(s))
        assert got == first[2], (i, first, got)
        assert cyc >= first[3] + len(s), (i, first, cyc)
