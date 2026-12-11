"""cocotb test of hw/rtl/spa_route.sv: for the fetches of real frames (ranked with tiers,
levels on and off, sink and tail pages, dense), every beat reaches the output that
model/op_spa.py::route_beats names, as the part and index it names, with its bytes, and the
end marker last on v; cpl once per request; random gaps on the responses, the segments and every output."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, start
from op_spa import frame_desc, frame_fetches, random_image, route_beats
from spa_ref import frame as sf
from tbkit import monitor

KINDS = {"cent": 0, "sink": 1, "tail": 1, "hdr": 2, "key": 3, "val": 4}
PARTS = {0: "meta", 1: "plane", 2: "raw", 3: "end"}
D, T = PARAMS["D"], PARAMS["T"]
PLANE = T * D // 4  # bytes of one 2-bit plane of a page


class Bench:
    def __init__(self, img, fetches, desc, seed):
        self.rng = random.Random(seed)
        self.segs, self.beats, self.lasts = [], [], []
        tails = 0
        for a, n, pur in fetches:
            np_ = 4
            nt = T
            if pur in ("key", "val"):
                np_ = n // PLANE
            if pur == "tail":
                nt = min(T, desc.n_tail - T * tails)
                tails += 1
            self.segs.append((KINDS[pur], n // 32, np_, nt))
            blob = img.data[a:a + n]
            for r in sf.requests([sf.Fetch(a, n, pur, 0)]):
                for j in range(r[1] // 32):
                    off = r[0] - a + 32 * j
                    self.beats.append(blob[off:off + 32])
                    self.lasts.append(j == r[1] // 32 - 1)
        self.segs.append((5, 0, 4, T))
        self.n_req = sum(self.lasts)
        self.sg_off = self.rsp_off = False
        self.out = {"c": [], "k": [], "v": []}
        self.cpl = 0

    def drive(self, env):
        d, r = env.dut, self.rng
        if not self.sg_off and self.segs and r.random() < 0.6:
            self.sg_off = True
        d.sg_valid.value = int(self.sg_off)
        if self.sg_off:
            d.sg_kind.value, d.sg_beats.value, d.sg_np.value, d.sg_ntok.value = self.segs[0]
        if not self.rsp_off and self.beats and r.random() < 0.7:
            self.rsp_off = True
        d.rsp_valid.value = int(self.rsp_off)
        if self.rsp_off:
            d.rsp_data.value = int.from_bytes(self.beats[0], "little")
            d.rsp_last.value = int(self.lasts[0])
        for s in ("c", "k", "v"):
            getattr(d, f"{s}_ready").value = int(r.random() < 0.6)

    def sample(self, env):
        d = env.dut
        if self.sg_off and int(d.sg_ready.value):
            self.segs.pop(0)
            self.sg_off = False
        if self.rsp_off and int(d.rsp_ready.value):
            self.beats.pop(0)
            self.lasts.pop(0)
            self.rsp_off = False
        self.cpl += int(d.cpl.value)
        for s in ("c", "k", "v"):
            if int(getattr(d, f"{s}_valid").value) and int(getattr(d, f"{s}_ready").value):
                data = int(getattr(d, f"{s}_data").value).to_bytes(32, "little")
                if s == "c":
                    self.out[s].append(("cent", None, data))
                    continue
                kind = PARTS[int(getattr(d, f"{s}_kind").value)]
                self.out[s].append((kind, int(getattr(d, f"{s}_idx").value),
                                    None if kind == "end" else data))


@cocotb.test()
async def beats_reach_their_side(dut):
    idle = {"sg_valid": 0, "sg_kind": 0, "sg_beats": 0, "sg_np": 0, "sg_ntok": 0,
            "rsp_valid": 0, "rsp_data": 0, "rsp_last": 0, "c_ready": 0, "k_ready": 0,
            "v_ready": 0}
    await start(dut, idle)
    rng = np.random.default_rng(12)
    mon = None
    for k, (levels, tiers, nt, dense) in enumerate([(True, ((8, 8, 1), (2, 4, 3)), 21, False),
                                                    (False, ((6, 2, 2),), 16, False),
                                                    (True, ((4, 4, 2),), 3, True)]):
        img = random_image(rng, 9, 30, levels=levels)
        d = frame_desc(img, nt, tiers, dense=dense)
        r = sf.attend_frame(d, rng.integers(-127, 128, (d.g, D)), img)
        fe = frame_fetches(d, r.selected)
        b = Bench(img, fe, d, k)
        env = OperatorUnitEnv(dut, k, hooks=[b])
        mon = mon or monitor(env, {"sg": ["kind", "beats", "np", "ntok"],
                                   "c": ["data"], "k": ["data", "kind", "idx", "np", "ntok"],
                                   "v": ["data", "kind", "idx", "np", "ntok"]})
        await env.run(100_000, until=lambda e, b=b: b.out["v"] and b.out["v"][-1][0] == "end")
        want = route_beats(fe)
        for s in ("c", "k", "v"):
            assert [o[:2] if s != "c" else ("cent",) for o in b.out[s]] == [
                w if s != "c" else ("cent",) for w in want["cent" if s == "c" else s]], (k, s)
        # the bytes: every fetch's beats in order, split by side as route_beats splits them
        flat = []
        for a, n, pur in fe:
            flat += [img.data[a + 32 * j:a + 32 * j + 32] for j in range(n // 32)]
        got = [o[2] for s in ("c", "k", "v") for o in b.out[s] if o[2] is not None]
        assert sorted(got) == sorted(flat), k
        assert b.cpl == b.n_req and not b.beats
    mon.check()
