"""cocotb test of hw/rtl/spa_planes.sv (sizes from config.PARAMS; at D = 64 the plane beats
as spa_psplit delivers them, model/op_spa.py::split_planes): the tokens of
model/op_spa.py::assemble_tokens for
page parts read at 2, 4, 6 and 8 bits and raw parts with 16, 5 and 1 valid tokens, the
header beats kept, each token's value scale from meta beat 0, the end marker; random
input gaps and output back-pressure; the stream rules. A second run raises meta_hold at
random: the same tokens, and the header (meta) never changes in a cycle after meta_hold
was high (the second revision: the key side's barrier for the value-side buffer)."""

import random

import cocotb
import numpy as np

from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, start
from op_spa import assemble_tokens, split_planes
from tbkit import monitor

P_META, P_PLANE, P_RAW, P_END = 0, 1, 2, 3
D, T = PARAMS["D"], PARAMS["T"]
NM = 2 * D // 32  # header beats the key side keeps (lo, hi): the module's META_BEATS
PLANE = T * D // 4  # bytes of one 2-bit plane of a page
RAW = T * D  # bytes of one side of a raw page


class Feed:
    def __init__(self, beats, seed, p_hold=0.0):
        self.beats, self.rng, self.offered, self.toks = list(beats), random.Random(seed), False, []
        self.p_hold, self.prev, self.held = p_hold, None, 0

    def drive(self, env):
        d = env.dut
        if not self.offered and self.beats and self.rng.random() < 0.7:
            self.offered = True
        d.in_valid.value = int(self.offered)
        if self.offered:
            data, kind, idx, np_, nt = self.beats[0]
            d.in_data.value = int.from_bytes(data, "little")
            d.in_kind.value, d.in_idx.value, d.in_np.value, d.in_ntok.value = kind, idx, np_, nt
        d.t_ready.value = int(self.rng.random() < 0.5)
        d.meta_hold.value = int(self.rng.random() < self.p_hold)

    def sample(self, env):
        d = env.dut
        meta, hold = int(d.meta.value), int(d.meta_hold.value)
        if self.prev is not None and self.prev[0]:
            assert meta == self.prev[1], "a header beat was taken while meta_hold was high"
        self.prev = (hold, meta)
        if hold and self.offered and d.in_kind.value == P_META:
            self.held += 1
        if self.offered and int(d.in_ready.value):
            self.beats.pop(0)
            self.offered = False
        if int(d.t_valid.value) and int(d.t_ready.value):
            self.toks.append({k: int(getattr(d, f"t_{k}").value) for k in
                              ("code", "tok", "ok", "last", "raw", "np", "sv", "end")}
                             | {"meta": int(d.meta.value)})


async def run_tokens(dut, p_hold):
    await start(dut, {"in_valid": 0, "in_data": 0, "in_kind": 0, "in_idx": 0, "in_np": 0,
                      "in_ntok": 0, "t_ready": 0, "meta_hold": 0})
    rng = np.random.default_rng(13)
    parts = []
    for np_ in (4, 1, 2, 3):
        meta = rng.integers(0, 256, NM * 32, dtype=np.uint8).tobytes()
        planes = rng.integers(0, 256, 4 * PLANE, dtype=np.uint8).tobytes()
        parts.append(("plane", np_, T, meta, planes))
    for nt in (T, 5, 1):
        parts.append(("raw", 4, nt, rng.integers(0, 256, 32, dtype=np.uint8).tobytes(),
                      rng.integers(0, 256, RAW, dtype=np.uint8).tobytes()))
    beats, want = [], []
    for kind, np_, nt, meta, body in parts:
        nm = NM if kind == "plane" else 1
        beats += [(meta[32 * i:32 * i + 32], P_META, i, np_, nt) for i in range(nm)]
        if kind == "plane":  # one token a plane beat, as spa_psplit delivers them
            beats += split_planes([(body[32 * i:32 * i + 32], P_PLANE, i, np_, nt)
                                   for i in range(np_ * PLANE // 32)])
        else:
            beats += [(body[32 * i:32 * i + 32], P_RAW, i, np_, nt) for i in range(RAW // 32)]
        codes = assemble_tokens(body[:np_ * PLANE] if kind == "plane" else body, kind, np_)
        sv = np.frombuffer(meta[:32], dtype="<u2")
        for t in range(T):
            want.append({"code": int.from_bytes(bytes(codes[t].astype(np.uint8)), "little"),
                         "tok": t, "ok": int(t < nt), "last": int(t == T - 1),
                         "raw": int(kind == "raw"), "np": np_, "sv": int(sv[t]), "end": 0,
                         "meta": int.from_bytes(meta[:32 * nm], "little") if nm == NM else None})
    beats.append((bytes(32), P_END, 0, 4, T))
    want.append(None)
    f = Feed(beats, 1, p_hold)
    env = OperatorUnitEnv(dut, 1, hooks=[f])
    mon = monitor(env, {"in": ["data", "kind", "idx", "np", "ntok"],
                        "t": ["code", "tok", "ok", "last", "raw", "np", "sv", "end"]})
    await env.run(50_000, until=lambda e: len(f.toks) == len(want))
    for i, (g, w) in enumerate(zip(f.toks, want, strict=True)):
        if w is None:
            assert g["end"] == 1 and g["ok"] == 0 and g["last"] == 0
            continue
        meta = w.pop("meta")
        if meta is not None:
            assert g["meta"] == meta, i
        else:  # raw parts keep the previous levels beats; only beat 0 is new
            assert g["meta"] & ((1 << 256) - 1) == int.from_bytes(parts[4 + (i - 4 * T) // T][3],
                                                                  "little")
        assert {k: g[k] for k in w} == w, i
    mon.check()
    return f


@cocotb.test()
async def tokens_match_golden(dut):
    await run_tokens(dut, 0.0)


@cocotb.test()
async def meta_hold_keeps_header(dut):
    f = await run_tokens(dut, 0.5)
    assert f.held > 0, "meta_hold never met a header beat"
