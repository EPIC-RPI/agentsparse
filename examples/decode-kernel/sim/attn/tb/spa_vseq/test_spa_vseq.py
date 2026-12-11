"""cocotb test of hw/rtl/spa_vseq.sv: frames of value tokens (with and without a rescale,
weights, shifts and scales at their extremes), read out for g = 0 .. G_MAX, back to back;
random token gaps and read-out back-pressure. Checked: the operations issued and the rows
read, in order, against model/op_spa.py::vacc_ops (kind, chunk, first row), each
operation's chunk of the token's code and its fields, the read-out's row and last flags,
and that an end marker is not taken while an operation is still inside spa_vmul's three
stages; stream rules."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, start
from op_spa import vacc_ops
from tbkit import monitor

D, G, VL, EW = PARAMS["D"], PARAMS["G_MAX"], PARAMS["VLANES"], PARAMS["EXP_W"] + 1
R = D // VL
KIND = {0: "clear", 1: "shift", 2: "add"}
VMUL_STAGES = 3


def _pack(a, w):
    return sum((int(v) & ((1 << w) - 1)) << (w * i) for i, v in enumerate(a))


class Feed:
    def __init__(self, toks, g, seed):
        self.toks, self.g, self.rng = list(toks), g, random.Random(seed)
        self.offered, self.armed = False, False
        self.events = []  # ("op", kind, first, code, fields) and ("read", q, qlast, last)
        self.last_op = -10  # cycle of the last operation issued

    def drive(self, env):
        d = env.dut
        d.g.value = self.g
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
            if self.toks[0]["end"]:
                assert env.cycle - self.last_op > VMUL_STAGES, "end marker taken too early"
            self.toks.pop(0)
            self.offered = False
        if int(d.op_valid.value):
            self.last_op = env.cycle
            self.events.append(("op", KIND[int(d.op_kind.value)], int(d.op_first.value),
                                int(d.op_code.value),
                                (int(d.op_raw.value), int(d.op_np.value), int(d.op_sv.value),
                                 int(d.op_e.value), int(d.op_up.value))))
        if int(d.r_valid.value) and int(d.r_ready.value):
            assert int(d.rd_take.value)
            self.events.append(("read", int(d.rd_query.value), int(d.r_qlast.value),
                                int(d.r_last.value)))


def _frame(rng, n, ext=False):
    toks = []
    for t in range(n):
        raw = int(rng.random() < 0.3)
        toks.append({"code": rng.integers(0, 256, D), "raw": raw,
                     "np": 4 if raw else int(rng.integers(1, 5)),
                     "sv": 65535 if ext else int(rng.integers(1, 65536)),
                     "e": np.full(G, 65536) if ext else rng.integers(0, 65537, G),
                     "up": np.full(G, 63) if ext else rng.integers(0, 64, G),
                     "resc": int(rng.random() < 0.3), "end": 0})
    return toks


@cocotb.test()
async def schedule_matches_golden(dut):
    idle = {k: 0 for k in ("g", "w_valid", "w_code", "w_raw", "w_np", "w_sv", "w_e", "w_resc",
                           "w_up", "w_end", "r_ready")}
    await start(dut, idle)
    rng = np.random.default_rng(19)
    mon = None
    frames = [(_frame(rng, 6), G), (_frame(rng, 3, ext=True), 1), (_frame(rng, 0), 0),
              (_frame(rng, 5), 0), (_frame(rng, 1), G), (_frame(rng, 9), max(1, G - 1))]
    for k, (toks, g) in enumerate(frames):
        end = {"code": [0] * D, "raw": 0, "np": 0, "sv": 0, "e": [0] * G, "up": [0] * G,
               "resc": 0, "end": 1}
        f = Feed(toks + [end], g, k)
        env = OperatorUnitEnv(dut, k, hooks=[f])
        mon = mon or monitor(env, {"w": ["code", "raw", "np", "sv", "e", "resc", "up", "end"],
                                   "r": ["qlast", "last"]})
        f.armed = True
        want = vacc_ops([t["resc"] for t in toks], g, [t["up"] for t in toks])
        await env.run(20_000, until=lambda e, f=f, n=len(want): len(f.events) == n)
        await env.run(R + 2)  # nothing more after the clear pass
        assert len(f.events) == len(want), (k, len(f.events), len(want))
        # the token each chunk operation belongs to, in order
        owner = iter([i for i, t in enumerate(toks) for _ in range(R * (
            1 + max(1, int(np.minimum(t["up"], 63).max())) if t["resc"] else 1))])
        for i, (ev, w) in enumerate(zip(f.events, want, strict=True)):
            if w[0] == "read":
                q, c = w[1], w[2]
                assert ev == ("read", q, int(c == R - 1), int(c == R - 1 and q == g - 1)), (k, i)
                continue
            kind, c = w[0], w[1]
            assert ev[:3] == ("op", kind, int(c == 0)), (k, i, ev[:3], w)
            if kind == "clear":
                continue
            t = toks[next(owner)]
            assert ev[3] == _pack(t["code"][c * VL:(c + 1) * VL], 8), (k, i)
            up = _pack(w[2], 6) if kind == "shift" else 0  # a pass's one-bit shifts; ADD none
            assert ev[4] == (t["raw"], t["np"], t["sv"], _pack(t["e"], EW), up), (k, i)
    mon.check()
