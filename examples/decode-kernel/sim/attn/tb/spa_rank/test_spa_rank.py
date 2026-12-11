"""cocotb test of hw/rtl/spa_rank.sv: the selection of model/op_spa.py::rank_pages, in
ascending page order with every page's key and value planes, then the end marker, for
ranked frames (one to four tiers, empty tiers, boundaries past the candidates, ties of
every kind, the extreme scores), unranked frames (n_cand not above the first tier), the
dense mode (flag or call) and no candidate at all; the scores from a RAM on the scan's
read port, the thresholds of tier_bounds given after a random wait (thr_ok) and replaced
by others once taken (the scan must keep the ones it latched); under output
back-pressure; the stream rules on the page stream."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, Ram, start
from op_spa import rank_pages, tier_bounds
from tbkit import monitor
from spa_ref import frame as sf

SW = PARAMS["SCORE_W"]
LO, HI = -(1 << (SW - 1)), (1 << (SW - 1)) - 1


def _desc(nc, tiers, dense=False, page_first=1):
    return sf.FrameDesc(cent_base=0, hdr_base=0, key_base=0, val_base=0, sink_base=0,
                        tail_base=0, page_first=page_first, n_cand=nc, n_tail=0,
                        kappa_q=1 << 15, kf=20, g=1, tiers=tuple(tiers), dense=dense)


CW = PARAMS["N_CAND_MAX"].bit_length()


class Drive:
    """Output back-pressure; thr_ok after ``wait`` cycles, the thresholds replaced by
    junk once it was high (the scan latched them)."""

    def __init__(self, bounds, seed, wait):
        self.rng, self.out, self.wait, self.bounds = random.Random(seed), [], wait, bounds

    def drive(self, env):
        d = env.dut
        d.p_ready.value = int(self.rng.random() < 0.6)
        ok = self.wait <= 0
        d.thr_ok.value = int(ok)
        b = self.bounds if self.wait >= -1 else [(self.rng.randrange(3), self.rng.randrange(
            1 << SW), self.rng.randrange(1 << CW)) for _ in range(4)]
        d.mode_i.value = sum(m << (2 * j) for j, (m, _, _) in enumerate(b))
        d.thr_i.value = sum((t & ((1 << SW) - 1)) << (SW * j) for j, (_, t, _) in enumerate(b))
        d.take_i.value = sum(k << (CW * j) for j, (_, _, k) in enumerate(b))

    def sample(self, env):
        d = env.dut
        self.wait -= 1
        if int(d.p_valid.value) and int(d.p_ready.value):
            self.out.append((int(d.p_end.value), int(d.p_page.value), 2 * int(d.p_npk.value),
                             2 * int(d.p_npv.value)))


def _cases(rng):
    t4 = ((8, 8, 1), (6, 4, 2), (4, 2, 3), (2, 2, 4))
    yield _desc(12, t4), rng.integers(LO, HI + 1, 12)
    yield _desc(12, t4), rng.integers(-2, 3, 12)                      # ties everywhere
    yield _desc(9, ((4, 4, 3),)), [7] * 9                              # one value
    yield _desc(5, ((8, 8, 1), (4, 2, 2))), [7, 9, 9, -3, 7]          # the contract's
    yield _desc(6, ((8, 8, 0), (4, 4, 0), (2, 8, 3))), [LO, HI, 0, -1, HI, LO]
    yield _desc(7, ((8, 8, 2), (2, 2, 65535))), rng.integers(-9, 9, 7)  # past the end
    yield _desc(40, ((8, 8, 3), (4, 4, 16)), page_first=65000), rng.integers(LO, HI, 40)
    yield _desc(3, ((4, 2, 3),)), None                                 # unranked
    yield _desc(4, ((8, 8, 2),), dense=True), None                     # dense
    yield _desc(0, ((4, 4, 2),)), None                                 # nothing at all
    yield _desc(5, ((8, 8, 0),)), rng.integers(-9, 9, 5)              # ranked, none read


@cocotb.test()
async def selection_matches_golden(dut):
    idle = {"start": 0, "ranked": 0, "dense": 0, "n_cand": 0, "page_first": 0, "np_k": 0,
            "np_v": 0, "thr_ok": 0, "mode_i": 0, "thr_i": 0, "take_i": 0, "r_data": 0,
            "p_ready": 0}
    await start(dut, idle)
    rng = np.random.default_rng(8)
    mon = None
    for k, (desc, scores) in enumerate(_cases(rng)):
        ranked = not desc.dense and desc.n_cand > desc.tiers[0][2]
        assert ranked == (scores is not None), k
        tiers = list(desc.tiers) + [(0, 0, 0)] * (4 - len(desc.tiers))
        d = dut
        d.ranked.value, d.dense.value = int(ranked), int(desc.dense)
        d.n_cand.value, d.page_first.value = desc.n_cand, desc.page_first
        d.np_k.value = sum((kb // 2) << (3 * i) for i, (kb, _, _) in enumerate(tiers))
        d.np_v.value = sum((vb // 2) << (3 * i) for i, (_, vb, _) in enumerate(tiers))
        sc = [int(v) for v in scores] if scores is not None else []
        bounds = tier_bounds(sc, [n for _, _, n in tiers]) if sc else [(0, 0, 0)] * 4
        h = Drive(bounds, k, wait=[0, 3, 40][k % 3])
        ram = Ram({a: v & ((1 << SW) - 1) for a, v in enumerate(sc)}, rd="r")
        env = OperatorUnitEnv(dut, k, hooks=[h], rams=[ram])
        mon = mon or monitor(env, {"p": ["page", "npk", "npv", "end"]})
        d.start.value = 1
        await env.run(1)
        d.start.value = 0
        await env.run(100_000, until=lambda e, h=h: h.out and h.out[-1][0] == 1)
        want = rank_pages(desc, np.asarray(scores) if scores is not None else None)
        assert [o[1:] for o in h.out[:-1]] == want, (k, h.out, want)
        assert all(o[0] == 0 for o in h.out[:-1])
    mon.check()
