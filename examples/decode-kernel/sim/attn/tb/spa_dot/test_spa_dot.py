"""cocotb test of hw/rtl/spa_dot.sv: every token's logits from model/op_spa.py::deq_lane and
token_logits, for tokens of every mode (raw int8, page-local levels, two's complement and
sign-magnitude truncation) at every read width, queries and keys at the extremes, kf from
KF_MIN (left shifts) to 127 (every logit 0 or -1) and kappa_q at its bounds; the tags in
order; random gaps and back-pressure; stream rules."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, Ram, signed, start
from op_spa import MODE_LEVELS, MODE_RAW, MODE_SIGNMAG, MODE_TWOS, deq_lane, token_logits
from tbkit import monitor

D, G, YW = PARAMS["D"], PARAMS["G_MAX"], PARAMS["Y_W"]


def _pack(a):
    return int.from_bytes((np.asarray(a).reshape(-1) & 0xFF).astype(np.uint8).tobytes(), "little")


class Feed:
    def __init__(self, toks, seed):
        self.toks, self.rng, self.offered, self.out = list(toks), random.Random(seed), False, []

    def drive(self, env):
        d = env.dut
        if not self.offered and self.toks and self.rng.random() < 0.7:
            self.offered = True
        d.k_valid.value = int(self.offered)
        if self.offered:
            code, t, ok, raw, np_ = self.toks[0]
            d.k_code.value, d.k_tok.value, d.k_ok.value = _pack(code), t, ok
            d.k_last.value, d.k_raw.value, d.k_np.value = int(t == 15), raw, np_
        d.y_ready.value = int(self.rng.random() < 0.5)

    def sample(self, env):
        d = env.dut
        if self.offered and int(d.k_ready.value):
            self.toks.pop(0)
            self.offered = False
        if int(d.y_valid.value) and int(d.y_ready.value):
            y = int(d.y_y.value)
            self.out.append(([signed((y >> (YW * g)) & ((1 << YW) - 1), YW) for g in range(G)],
                             int(d.y_tok.value), int(d.y_ok.value), int(d.y_last.value)))


@cocotb.test()
async def logits_match_golden(dut):
    await start(dut, {"k_valid": 0, "k_code": 0, "k_tok": 0, "k_ok": 0, "k_last": 0,
                      "k_raw": 0, "k_np": 0, "lohi": 0, "levels": 0, "signmag": 0, "q_data": 0,
                      "kappa": 0, "kf": 0, "y_ready": 0})
    rng = np.random.default_rng(14)
    mon = None
    cases = [(MODE_LEVELS, 4, 2 ** 15 + 7, 21), (MODE_LEVELS, 1, 65535, -2),
             (MODE_SIGNMAG, 2, 40000, 30), (MODE_TWOS, 3, 32768, 8), (MODE_RAW, 4, 65535, 127),
             (MODE_TWOS, 4, 1, -2)]
    for k, (mode, np_, kq, kf) in enumerate(cases):
        lo = rng.integers(-127, 1, D)
        hi = lo + rng.integers(0, 128, D)
        q = rng.integers(-127, 128, (G, D)) if k % 2 else np.where(rng.random((G, D)) < .5, -127, 127)
        codes = rng.integers(0, 256, (16, D))
        if k == 1:
            codes[:4] = 255
        keys = deq_lane(codes, 2 * np_, mode, lo, hi)
        want = token_logits(q, keys, kq, kf)
        d = dut
        d.lohi.value = _pack(np.concatenate([lo, hi]))
        d.levels.value = int(mode == MODE_LEVELS)
        d.signmag.value = int(mode == MODE_SIGNMAG)
        d.kappa.value, d.kf.value = kq, kf & 0xFF
        lanes = PARAMS["LANES"]  # the queries' chunks as spa_qbuf's RAMs return them
        chunks = {c: _pack(q[:, c * lanes:(c + 1) * lanes]) for c in range(D // lanes)}
        toks = [(codes[t], t, int(t < 11), int(mode == MODE_RAW), np_) for t in range(16)]
        f = Feed(toks, k)
        env = OperatorUnitEnv(dut, k, hooks=[f], rams=[Ram(chunks, rd="q")])
        mon = mon or monitor(env, {"k": ["code", "tok", "ok", "last", "raw", "np"],
                                   "y": ["y", "tok", "ok", "last"]})
        await env.run(20_000, until=lambda e, f=f: len(f.out) == 16)
        for t, (y, tok, ok, last) in enumerate(f.out):
            assert y == want[:, t].tolist(), (k, t)
            assert (tok, ok, last) == (t, int(t < 11), int(t == 15))
    mon.check()
