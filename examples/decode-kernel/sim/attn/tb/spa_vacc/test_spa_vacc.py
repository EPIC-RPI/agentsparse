"""cocotb test of hw/rtl/spa_vacc.sv (with spa_vmul): acc and den of model/op_spa.py::
vacc_sums after entries of value tokens (raw int8, sign-magnitude and two's complement at
every read width, weights from 0 to 2^16, scales at 65535), rescales by 1 to 63 bits and
none, frames read out for g = 1 .. G_MAX, a frame with no token (zeros), back to back
frames (the clear after each read-out); random token gaps and read-out back-pressure."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, signed, start
from op_spa import MODE_RAW, MODE_SIGNMAG, MODE_TWOS, deq_lane, vacc_sums
from tbkit import monitor

D, G, VL, EW = PARAMS["D"], PARAMS["G_MAX"], PARAMS["VLANES"], PARAMS["EXP_W"] + 1


def _pack(a, w):
    return sum((int(v) & ((1 << w) - 1)) << (w * i) for i, v in enumerate(a))


class Feed:
    def __init__(self, toks, seed):
        self.toks, self.rng, self.offered, self.rows, self.armed = list(toks), random.Random(seed), False, [], False

    def drive(self, env):
        d = env.dut
        if self.armed and not self.offered and self.toks and self.rng.random() < 0.6:
            self.offered = True
        d.w_valid.value = int(self.offered)
        if self.offered:
            t = self.toks[0]
            d.w_code.value = _pack(t["code"], 8)
            d.w_raw.value, d.w_np.value, d.w_sv.value = t["raw"], t["np"], t["sv"]
            d.w_e.value, d.w_up.value = _pack(t["e"], EW), _pack(t["up"], 6)
            d.w_resc.value, d.w_end.value = t["resc"], t["end"]
        d.r_ready.value = int(self.rng.random() < 0.5)

    def sample(self, env):
        d = env.dut
        if self.offered and int(d.w_ready.value):
            self.toks.pop(0)
            self.offered = False
        if int(d.r_valid.value) and int(d.r_ready.value):
            row = int(d.r_row.value)
            self.rows.append(([signed((row >> (64 * l)) & ((1 << 64) - 1), 64) for l in range(VL)],
                              signed(int(d.r_den.value), 64), int(d.r_qlast.value), int(d.r_last.value)))


def _frame(rng, n_ent, signmag, ext=False):
    toks, steps = [], []
    for i in range(n_ent):
        up = np.zeros(G, dtype=np.int64) if i == 0 else rng.integers(0, 64, G) * (rng.random(G) < 0.5)
        raw = int(i % 3 == 0)
        np_ = 4 if raw else int(rng.integers(1, 5))
        mode = MODE_RAW if raw else (MODE_SIGNMAG if signmag else MODE_TWOS)
        n = int(rng.integers(1, 17))
        codes = rng.integers(0, 256, (n, D))
        if ext:
            codes[:] = 0x81 if raw else 0xFF
        sv = np.full(n, 65535) if ext else rng.integers(1, 65536, n)
        e = np.full((G, n), 65536) if ext else rng.integers(0, 65537, (G, n))
        vv = deq_lane(codes, 2 * np_, mode)
        steps.append((up, e, sv, vv))
        for t in range(n):
            toks.append({"code": codes[t], "raw": raw, "np": np_, "sv": int(sv[t]),
                         "e": e[:, t], "up": up, "resc": int(t == 0 and bool(up.any())), "end": 0})
    toks.append({"code": [0] * D, "raw": 0, "np": 0, "sv": 0, "e": [0] * G, "up": [0] * G,
                 "resc": 0, "end": 1})
    return toks, steps


@cocotb.test()
async def sums_match_golden(dut):
    idle = {k: 0 for k in ("signmag", "g", "w_valid", "w_code", "w_raw", "w_np",
                           "w_sv", "w_e", "w_resc", "w_up", "w_end", "r_ready")}
    await start(dut, idle)
    rng = np.random.default_rng(16)
    mon = None
    for k, (n_ent, signmag, g, ext) in enumerate([(4, 1, G, False), (6, 0, 1, False),
                                                  (0, 1, 2, False), (3, 1, 3, True),
                                                  (2, 0, G, False)]):
        toks, steps = _frame(rng, n_ent, signmag, ext)
        f = Feed(toks, k)
        env = OperatorUnitEnv(dut, k, hooks=[f])
        mon = mon or monitor(env, {"w": ["code", "raw", "np", "sv", "e", "resc", "up", "end"],
                                   "r": ["row", "den", "qlast", "last"]})
        dut.signmag.value, dut.g.value = signmag, g
        await env.run(5)  # the clear rows after reset or the previous read-out go first
        f.armed = True
        await env.run(50_000, until=lambda e, f=f: f.rows and f.rows[-1][3] == 1)
        acc, den = vacc_sums(steps)
        rows = D // VL
        assert len(f.rows) == g * rows, k
        for q in range(g):
            got = sum((f.rows[q * rows + r][0] for r in range(rows)), [])
            assert got == acc[q].tolist(), (k, q)
            assert f.rows[q * rows][1] == den[q], (k, q)
            assert [f.rows[q * rows + r][2] for r in range(rows)] == [0] * (rows - 1) + [1]
    mon.check()
