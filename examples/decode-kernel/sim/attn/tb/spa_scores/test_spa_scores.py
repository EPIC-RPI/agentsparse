"""cocotb test of hw/rtl/spa_scores.sv: frames of scores stored into alternating halves
(given at random gaps, the extremes of SCORE_W, ties, tier tables with empty tiers and
boundaries at and past n_cand), every tier's (mode, thr, take) against
model/op_spa.py::tier_bounds at done; while a frame is collected and selected, the other
half read at random addresses through the scan's port (r_sel, r_par: the frame before
must read back unchanged), then the frame's own half read back after done; an unranked
start leaves the store idle (no done); the stream rules on the score stream.

``directed_boundaries`` and ``bulk_random`` check the tier thresholds alone (half 0, no
read of the other half) on the corners of the selection: ties across each boundary and
ending or starting at one, all scores equal, fewer candidates than either tier's budget,
exactly at it and one past, one and two candidates, N_CAND_MAX candidates, the kernel's
budgets (B35, B70, B140: 8 + 27, 16 + 54, 32 + 108 pages), three and four distinct
boundaries, scores that share their high digits, values at every digit edge, the
extremes; then seeded random frames in bulk. ``select_cycles`` reports the cycles from
start to done at 256, 1,024 and 4,096 candidates for B70 and B140, a score offered every
cycle (the store is n cycles of it), and the slope per candidate."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.flow.tb import report
from agentsparse.harness.operator.tb.common import OperatorUnitEnv, signed, start
from op_spa import tier_bounds
from tbkit import monitor

SW = PARAMS["SCORE_W"]
CW = PARAMS["N_CAND_MAX"].bit_length()
LO, HI = -(1 << (SW - 1)), (1 << (SW - 1)) - 1


class Feed:
    """Offers the frame's scores with gaps (a score offered with probability ``p`` a cycle);
    reads the other half at random addresses and checks every word against what that half
    holds."""

    def __init__(self, scores, seed, held, p=0.6):
        self.s, self.rng, self.held = list(scores), random.Random(seed), held  # held: half's words
        self.offered, self.addr, self.reads, self.p = False, None, 0, p

    def drive(self, env):
        d = env.dut
        if not self.offered and self.s and self.rng.random() < self.p:
            self.offered = True
        d.s_valid.value = int(self.offered)
        if self.offered:
            d.s_score.value = self.s[0] & ((1 << SW) - 1)
        if self.held:
            self.next = self.rng.randrange(len(self.held))
            d.r_addr.value = self.next

    def sample(self, env):
        d = env.dut
        if self.offered and int(d.s_ready.value):
            self.s.pop(0)
            self.offered = False
        if self.held:
            if self.addr is not None:
                got = signed(int(d.r_data.value), SW)
                assert got == self.held[self.addr], (env.cycle, self.addr, got)
                self.reads += 1
            self.addr = self.next


class Seen:
    """Whether done or s_ready was ever high."""

    def __init__(self):
        self.any = False

    def drive(self, env):
        pass

    def sample(self, env):
        self.any |= bool(int(env.dut.done.value) or int(env.dut.s_ready.value))


def _frames(rng):
    yield rng.integers(LO, HI + 1, 20).tolist(), [3, 0, 4, 100]
    yield [4, 4, 4, 4, 4, 4], [1, 1, 0, 3]
    yield rng.integers(-5, 5, 33).tolist(), [0, 0, 33, 1]
    yield [LO, HI, LO, HI, 0, -1, 0], [2, 3, 0, 0]
    yield rng.integers(LO, HI + 1, 64).tolist(), [63, 0, 0, 0]
    yield [1, 2], [1, 65535, 65535, 65535]
    yield rng.integers(-100, 100, PARAMS["N_CAND_MAX"]).tolist(), [16, 0, 0, 0]


@cocotb.test()
async def thresholds_and_halves_match_golden(dut):
    await start(dut, {"start": 0, "ranked": 0, "n_cand": 0, "tier_n": 0, "w_par": 0,
                      "s_valid": 0, "s_score": 0, "r_par": 0, "r_sel": 0, "r_addr": 0})
    rng = np.random.default_rng(12)
    held = {0: [], 1: []}
    mon = None
    for i, (s, ns) in enumerate(_frames(rng)):
        w, r = i % 2, 1 - i % 2
        feed = Feed(s, i, held[r])  # the other half, the frame before, read all along
        env = OperatorUnitEnv(dut, i, hooks=[feed])
        mon = mon or monitor(env, {"s": ["score"]})
        dut.n_cand.value, dut.ranked.value, dut.w_par.value = len(s), 1, w
        dut.tier_n.value = sum(n << (16 * j) for j, n in enumerate(ns))
        dut.r_par.value, dut.r_sel.value = r, int(bool(held[r]))
        dut.start.value = 1
        await env.run(1)
        dut.start.value = 0
        await env.run(400_000, until=lambda e: int(e.dut.done.value) == 1)
        mode, thr, take = int(dut.mode.value), int(dut.thr.value), int(dut.take.value)
        for j, (m, t, k) in enumerate(tier_bounds(s, ns)):
            assert (mode >> (2 * j)) & 3 == m, (i, j)
            if m == 2:
                assert (signed((thr >> (SW * j)) & ((1 << SW) - 1), SW),
                        (take >> (CW * j)) & ((1 << CW) - 1)) == (t, k), (i, j)
        assert not held[r] or feed.reads > len(s) // 2, (i, feed.reads)
        held[w] = list(s)
        # the frame's own half, read back by the scan once its thresholds are ready
        back = Feed([], 100 + i, held[w])
        env = OperatorUnitEnv(dut, 100 + i, hooks=[back])
        dut.r_par.value, dut.r_sel.value = w, 1
        await env.run(2 * len(s) + 4)
        assert back.reads >= 2 * len(s), i
    # an unranked frame: nothing stored, no done
    seen = Seen()
    env = OperatorUnitEnv(dut, 99, hooks=[seen])
    dut.ranked.value, dut.start.value = 0, 1
    await env.run(1)
    dut.start.value = 0
    await env.run(50)
    assert not seen.any
    mon.check()


IDLE_IN = {"start": 0, "ranked": 0, "n_cand": 0, "tier_n": 0, "w_par": 0, "s_valid": 0,
           "s_score": 0, "r_par": 0, "r_sel": 0, "r_addr": 0}
NMAX = PARAMS["N_CAND_MAX"]
BUDGETS = {"B35": [8, 27, 0, 0], "B70": [16, 54, 0, 0], "B140": [32, 108, 0, 0]}


async def bounds_of(dut, s, ns, seed, p=1.0):
    """One ranked frame stored into half 0 and its thresholds: (per tier (mode, thr, take),
    cycles from the start pulse to done)."""
    feed = Feed(s, seed, [], p=p)
    env = OperatorUnitEnv(dut, seed, hooks=[feed])
    dut.n_cand.value, dut.ranked.value, dut.w_par.value = len(s), 1, 0
    dut.tier_n.value = sum(n << (16 * j) for j, n in enumerate(ns))
    dut.r_par.value, dut.r_sel.value = 1, 0
    dut.start.value = 1
    await env.run(1)
    dut.start.value = 0
    t0 = env.cycle
    await env.run(40 * NMAX + 10_000, until=lambda e: int(e.dut.done.value) == 1)
    mode, thr, take = int(dut.mode.value), int(dut.thr.value), int(dut.take.value)
    got = []
    for j in range(4):
        m = (mode >> (2 * j)) & 3
        t = signed((thr >> (SW * j)) & ((1 << SW) - 1), SW) if m == 2 else 0
        k = (take >> (CW * j)) & ((1 << CW) - 1) if m == 2 else 0
        got.append((m, t, k))
    await env.run(2)
    return got, env.cycle - t0 - 2


def _ranked(rng, groups):
    """Scores in a random order from ``groups``: (count, value or None) in descending rank
    order; None draws distinct values below the group before (above the next)."""
    out, top = [], HI
    for cnt, v in groups:
        if v is None:
            vals = sorted(rng.choice(np.arange(top - 4 * cnt - 8, top - 1), cnt, replace=False),
                          reverse=True)
            out += [int(x) for x in vals]
            top = int(vals[-1])
        else:
            out += [v] * cnt
            top = v
    perm = rng.permutation(len(out))
    return [out[i] for i in perm]


def directed_cases(rng):
    b70, b140 = BUDGETS["B70"], BUDGETS["B140"]
    edges = sorted({sg * ((1 << j) + o) for j in range(SW - 1) for o in (-1, 0)
                    for sg in (1, -1)} | {LO, HI, 0})
    yield "ties across both boundaries", _ranked(rng, [(10, None), (15, 1000), (35, None),
                                                       (20, -7), (20, None)]), b70
    yield "ties ending at k, starting at k", _ranked(rng, [(12, None), (4, 900), (53, None),
                                                          (7, -900), (24, None)]), b70
    yield "all equal", [0x123456] * 200, b70
    yield "all equal at LO", [LO] * 150, b140
    yield "all equal at HI, 4 boundaries", [HI] * 10, [1, 1, 1, 1]
    yield "fewer than tier 0", rng.integers(LO, HI + 1, 10).tolist(), b70
    yield "fewer than tier 1", rng.integers(LO, HI + 1, 40).tolist(), b70
    yield "exactly tier 0", rng.integers(LO, HI + 1, 16).tolist(), b70
    yield "exactly tier 1", rng.integers(LO, HI + 1, 70).tolist(), b70
    yield "one past tier 1", rng.integers(LO, HI + 1, 71).tolist(), b70
    yield "exactly tier 1 of B140", rng.integers(-3, 4, 140).tolist(), b140
    yield "one candidate", [-5], b70
    yield "one candidate, tier 0 empty", [7], [0, 1, 0, 0]
    yield "two candidates, k = 1", [3, 3], [1, 0, 0, 0]
    yield "two candidates, k = 1, distinct", [LO, HI], [1, 5, 0, 0]
    yield "three distinct boundaries", rng.integers(-50, 50, 50).tolist(), [3, 0, 4, 5]
    yield "four distinct boundaries", rng.integers(LO, HI + 1, 100).tolist(), [5, 7, 9, 11]
    yield "four boundaries in ties", rng.integers(-1, 2, 64).tolist(), [9, 10, 11, 12]
    yield "shared high digits", (0x3FFF00 + rng.integers(0, 64, 300)).tolist(), b70
    yield "shared high digits, negative", (-0x400000 + rng.integers(0, 256, 300)).tolist(), b140
    yield "split at the lowest digit", ([0x10000 + 1] * 20 + [0x10000] * 40
                                        + [0x10000 - 1] * 40), b70
    yield "split at the top digit", [LO] * 60 + [HI] * 30 + [0] * 30, b70
    yield "sign straddle", rng.integers(-2, 2, 120).tolist(), b70
    yield "every digit edge", edges, b70
    yield "every digit edge, 4 boundaries", edges, [1, 20, 25, 30]
    yield "N_CAND_MAX B70", rng.integers(LO, HI + 1, NMAX).tolist(), b70
    yield "N_CAND_MAX B140 ties", rng.integers(-2, 3, NMAX).tolist(), b140
    yield "N_CAND_MAX all equal", [-1] * NMAX, b70
    yield "N_CAND_MAX, last boundary at n - 1", rng.integers(LO, HI + 1, NMAX).tolist(), [
        1, NMAX - 2, 0, 0]


@cocotb.test()
async def directed_boundaries(dut):
    await start(dut, IDLE_IN)
    rng = np.random.default_rng(31)
    for i, (name, s, ns) in enumerate(directed_cases(rng)):
        s = [int(v) for v in s]
        got, _ = await bounds_of(dut, s, ns, 200 + i, p=0.6 if len(s) < 1000 else 1.0)
        assert got == tier_bounds(s, ns), (name, got, tier_bounds(s, ns))


def random_case(rng):
    """One seeded frame: a count, a tier table and a score distribution."""
    u = rng.random()
    n = int(rng.integers(1, 300)) if u < 0.6 else int(rng.integers(300, 1300)) if u < 0.97 \
        else NMAX
    kind = rng.integers(0, 4)
    if kind == 0:
        ns = BUDGETS[("B35", "B70", "B140")[rng.integers(0, 3)]]
    elif kind == 1:
        ns = [int(rng.integers(0, n + 2)) if rng.random() < 0.7 else 0 for _ in range(4)]
    elif kind == 2:  # repeated boundaries: zeros between counts
        ns = [int(rng.integers(1, max(2, n // 3))), 0, int(rng.integers(0, max(2, n // 3))), 0]
    else:  # small counts, often several boundaries in the top bins
        ns = [int(rng.integers(0, 9)) for _ in range(4)]
    dist = rng.integers(0, 4)
    if dist == 0:
        s = rng.integers(LO, HI + 1, n)
    elif dist == 1:
        w = int(rng.integers(1, 20))
        s = rng.integers(-w, w + 1, n)
    elif dist == 2:  # high digits shared, the split in a low digit
        base = int(rng.integers(LO, HI - 4096))
        s = base + rng.integers(0, 1 << int(rng.integers(1, 13)), n)
    else:
        s = rng.choice([LO, HI, 0, -1, 1], n)
    return [int(v) for v in s], ns


@cocotb.test()
async def bulk_random(dut):
    await start(dut, IDLE_IN)
    rng = np.random.default_rng(32)
    for i in range(160):
        s, ns = random_case(rng)
        got, _ = await bounds_of(dut, s, ns, 1000 + i)
        assert got == tier_bounds(s, ns), (i, len(s), ns, got, tier_bounds(s, ns))


@cocotb.test()
async def select_cycles(dut):
    await start(dut, IDLE_IN)
    rng = np.random.default_rng(33)
    metrics = {}
    for b in ("B70", "B140"):
        cyc = {}
        for n in (256, 1024, NMAX):
            s = rng.integers(LO, HI + 1, n).tolist()
            got, cyc[n] = await bounds_of(dut, s, BUDGETS[b], 3000 + n)
            assert got == tier_bounds(s, BUDGETS[b]), (b, n)
            metrics[f"sel_cycles_{b.lower()}_n{n}"] = (cyc[n], "cycles")
            dut._log.info(f"{b} n = {n}: {cyc[n]} cycles from start to done")
        slope = (cyc[NMAX] - cyc[256]) / (NMAX - 256)
        metrics[f"sel_slope_{b.lower()}"] = (round(slope, 3), "cycles")
        dut._log.info(f"{b}: {slope:.3f} cycles a candidate (store included)")
    report(**metrics)
