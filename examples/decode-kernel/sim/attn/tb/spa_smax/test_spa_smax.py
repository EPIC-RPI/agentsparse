"""cocotb test of hw/rtl/spa_smax.sv: for frames of several entries (logits of real
magnitude, extreme logits, a rising and a falling maximum, a partial last entry, one
entry, logits far below the maximum so the weight underflows) every weight, rescale
request and shift of model/op_spa.py::smax_weights, value tokens passed through, invalid
tokens dropped, the end marker last; the key and value streams driven independently with
random gaps (the module keeps at most two entries open); stream rules."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, start
from op_spa import smax_weights
from tbkit import monitor

G, YW, EW = PARAMS["G_MAX"], PARAMS["Y_W"], PARAMS["EXP_W"] + 1


class Feed:
    def __init__(self, ys, vs, seed):
        self.ys, self.vs, self.rng = list(ys), list(vs), random.Random(seed)
        self.yo = self.vo = False
        self.armed = False  # nothing offered in the start cycle (the frame's rule)
        self.out = []

    def drive(self, env):
        d, r = env.dut, self.rng
        if self.armed and not self.yo and self.ys and r.random() < 0.6:
            self.yo = True
        d.y_valid.value = int(self.yo)
        if self.yo:
            y, t, ok = self.ys[0]
            d.y_y.value = sum((int(v) & ((1 << YW) - 1)) << (YW * g) for g, v in enumerate(y))
            d.y_tok.value, d.y_ok.value, d.y_last.value = t, ok, int(t == 15)
        if self.armed and not self.vo and self.vs and r.random() < 0.6:
            self.vo = True
        d.v_valid.value = int(self.vo)
        if self.vo:
            code, t, ok, sv, end = self.vs[0]
            d.v_code.value, d.v_tok.value, d.v_ok.value = code, t, ok
            d.v_last.value, d.v_raw.value, d.v_np.value = int(t == 15 and not end), t % 2, 1 + t % 4
            d.v_sv.value, d.v_end.value = sv, end
        d.w_ready.value = int(r.random() < 0.6)

    def sample(self, env):
        d = env.dut
        if self.yo and int(d.y_ready.value):
            self.ys.pop(0)
            self.yo = False
        if self.vo and int(d.v_ready.value):
            self.vs.pop(0)
            self.vo = False
        if int(d.w_valid.value) and int(d.w_ready.value):
            e, up = int(d.w_e.value), int(d.w_up.value)
            self.out.append((int(d.w_code.value), int(d.w_sv.value), int(d.w_end.value),
                             [(e >> (EW * g)) & ((1 << EW) - 1) for g in range(G)],
                             int(d.w_resc.value), [(up >> (6 * g)) & 63 for g in range(G)],
                             int(d.w_raw.value), int(d.w_np.value)))


def _frames(rng):
    big = 1 << (YW - 4)
    yield [rng.integers(-20000, 20000, (G, 16)) for _ in range(5)], 16
    yield [np.full((G, 16), -big), np.full((G, 16), big)] + [
        rng.integers(-big, big, (G, 16)) for _ in range(3)], 7
    yield [rng.integers(-3000, 3000, (G, 16)) + 3000 * i for i in range(6)], 1   # rising
    yield [rng.integers(-3000, 3000, (G, 16)) - 4000 * i for i in range(4)], 9   # falling
    yield [rng.integers(-2 ** 20, 0, (G, 16))], 16


@cocotb.test()
async def weights_match_golden(dut):
    idle = {k: 0 for k in ("start", "y_valid", "y_y", "y_tok", "y_ok", "y_last", "v_valid",
                           "v_code", "v_tok", "v_ok", "v_last", "v_raw", "v_np", "v_sv",
                           "v_end", "w_ready")}
    await start(dut, idle)
    rng = np.random.default_rng(15)
    mon = None
    for k, (ents, nlast) in enumerate(_frames(rng)):
        ys, vs, valid = [], [], []
        for i, y in enumerate(ents):
            n = nlast if i == len(ents) - 1 else 16
            valid.append(y[:, :n])
            for t in range(16):
                ys.append((y[:, t].tolist(), t, int(t < n)))
                vs.append((int(rng.integers(0, 1 << 60)), t, int(t < n), int(rng.integers(1, 65536)), 0))
        vs.append((0, 0, 0, 0, 1))
        f = Feed(ys, vs, k)
        env = OperatorUnitEnv(dut, k, hooks=[f])
        mon = mon or monitor(env, {"y": ["y", "tok", "ok", "last"],
                                   "v": ["code", "tok", "ok", "last", "raw", "np", "sv", "end"],
                                   "w": ["code", "raw", "np", "sv", "e", "resc", "up", "end"]})
        dut.start.value = 1
        await env.run(1)
        dut.start.value = 0
        f.armed = True
        await env.run(50_000, until=lambda e, f=f: f.out and f.out[-1][2] == 1)
        want = smax_weights(valid)
        got = iter(f.out)
        kept = iter([v for v in vs if v[2] or v[4]])
        for i, w in enumerate(want):
            for t in range(w["e"].shape[1]):
                code, sv, end, e, resc, up, raw, np_ = next(got)
                v = next(kept)
                assert (code, sv, end) == (v[0], v[3], 0) and (raw, np_) == (t % 2, 1 + t % 4)
                assert e == w["e"][:, t].tolist(), (k, i, t)
                if t == 0:
                    assert resc == int(i > 0 and bool((w["up"] > 0).any())), (k, i)
                    if resc:
                        assert up == np.minimum(w["up"], 63).tolist(), (k, i)
        assert next(got)[2] == 1 and next(got, None) is None
    mon.check()
