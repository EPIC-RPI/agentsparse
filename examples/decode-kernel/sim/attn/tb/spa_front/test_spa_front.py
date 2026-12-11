"""cocotb test of hw/rtl/spa_front.sv: every decoded field of every frame against
model/op_spa.py::front_fields (G from 1 to G_MAX, one to four tiers, the dense flag in the
descriptor and DENSE in cfg_user, the extremes of every field) and the query beats it hands
to spa_qbuf (slot and data) against the frame's queries, job_start once per frame, held
(job_held) until job_free (given after a random delay), no input beat taken while
load_ok has not been high since the last frame left (load_ok low at random), done once per
call and only when every frame has left and idle is high (the bench's back stage holds a
freed frame for a random time; cfg_frames = 0 included), under random input gaps; the
stream rules on the input. Frames outside the domain (frame_check: unaligned bases, kf =
-128, g = 0, regions past the image) start an empty job (no candidates, no sink, no
tail), or none at all for g = 0, a frame of one beat included."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.model import feed
from agentsparse.harness.operator.tb.common import IDLE, P, OperatorUnitEnv, StreamSource, start
from op_spa import front_fields, frame_desc, random_image, random_queries
from spa_ref import frame as sf

D, G_MAX = PARAMS["D"], PARAMS["G_MAX"]
QS_W = 8 + (G_MAX + 1 - 1).bit_length()


def _source(rows):
    beats = []
    for r in rows:
        beats += feed.frames(bytes(r), len(r), P["BEAT_BYTES"])
    return StreamSource([int.from_bytes(b, "little") for b, _ in beats],
                        [last for _, last in beats])


def _signed(v, w):
    return v - (1 << w) if v >> (w - 1) & 1 else v


class Jobs:
    """Checks every job against the golden fields; frees it after 0..20 cycles; plays the
    back stage (holds a freed frame 0..30 cycles) and load_ok (low at random)."""

    def __init__(self, rows, dense_call, seed, img_bytes):
        self.want = [f for f in (front_fields(np.frombuffer(bytes(r), dtype=np.uint8),
                                              img_bytes, bool(dense_call)) for r in rows)
                     if f["reject"] != "g=0"]  # a frame with g = 0 starts no job
        self.dense_call, self.rng = dense_call, random.Random(seed)
        self.seen, self.wait, self.active, self.back, self.need_ok = 0, None, False, 0, False
        self.freed, self.ok, self.slots, self.dones = 0, True, {}, 0

    def drive(self, env):
        d = env.dut
        d.job_free.value = int(self.active and self.wait == 0)
        self.ok = self.rng.random() < 0.5
        d.load_ok.value = int(self.ok)
        d.idle.value = int(not self.active and self.back == 0)

    def sample(self, env):
        d = env.dut
        if self.need_ok and self.ok:
            self.need_ok = False
        assert not (self.need_ok and int(d.in_ready.value)), "a beat offered before load_ok"
        if int(d.in_valid.value) and int(d.in_ready.value) and int(d.in_last.value):
            self.need_ok = True
        if int(d.q_valid.value):
            self.slots[int(d.q_slot.value)] = int(d.q_data.value)
        if int(d.done.value):
            assert self.seen == len(self.want) and not self.active and self.back == 0
            self.dones += 1
        self.back -= self.back > 0
        assert int(d.job_held.value) == int(self.active or bool(int(d.job_start.value)))
        if int(d.job_free.value):
            self.active, self.wait, self.need_ok = False, None, True
            self.back, self.freed = self.rng.randint(0, 30), self.freed + 1
        elif self.active:
            self.wait -= 1
        if int(d.job_start.value):
            assert not self.active, "job_start while a job is held"
            self._check(d, self.want[self.seen])
            self.seen += 1
            self.active, self.wait = True, self.rng.randint(0, 20)
            self.slots = {}

    def _check(self, d, f):
        desc = f["desc"]
        base = int(d.job_base.value)
        names = ("cent_base", "hdr_base", "key_base", "val_base", "sink_base", "tail_base")
        assert [(base >> (32 * i)) & 0xFFFFFFFF for i in range(6)] == [getattr(desc, n)
                                                                         for n in names]
        assert int(d.job_page_first.value) == desc.page_first
        assert int(d.job_n_cand.value) == f["n_cand"] and int(d.job_n_tail.value) == f["n_tail"]
        assert int(d.job_kappa.value) == desc.kappa_q
        assert d.job_kf.value.to_signed() == desc.kf and int(d.job_g.value) == f["g"]
        dense = desc.dense or self.dense_call
        assert int(d.job_dense.value) == dense and int(d.job_sink.value) == f["sink"]
        assert int(d.job_levels.value) == desc.levels
        assert int(d.job_signmag.value) == (desc.repr == "signmag")
        assert int(d.job_ranked.value) == (not dense and f["n_cand"] > desc.tiers[0][2])
        nk, nv, nn = int(d.job_np_k.value), int(d.job_np_v.value), int(d.job_tier_n.value)
        for i in range(4):
            kb, vb, n = desc.tiers[i] if i < len(desc.tiers) else (0, 0, 0)
            assert (nn >> (16 * i)) & 0xFFFF == n
            if i < len(desc.tiers):
                assert ((nk >> (3 * i)) & 7, (nv >> (3 * i)) & 7) == (kb // 2, vb // 2)
        # the query beats handed to spa_qbuf: slot k is query k / 4, channels 32 (k mod 4) up
        lanes_b = P["BEAT_BYTES"]
        q = f["q"].astype(np.int8).reshape(-1)
        for k, v in self.slots.items():
            qq, c = divmod(k, D // lanes_b)
            if qq < f["g"]:
                want = q[qq * D + c * lanes_b:qq * D + (c + 1) * lanes_b].tobytes()
                assert v.to_bytes(lanes_b, "little") == want, (k, f["g"])
        assert all(k in self.slots for k in range(f["g"] * D // lanes_b)), sorted(self.slots)
        assert int(d.job_qen.value) == (1 << f["g"]) - 1


def _rows(rng):
    img = random_image(rng, 6, 9)
    rows = []
    tiers = [((4, 4, 3),), ((8, 8, 0), (2, 6, 65535)), ((8, 8, 5), (6, 6, 1), (4, 2, 7),
                                                       (2, 2, 65535)), ((6, 4, 2), (8, 8, 1))]
    for i in range(8):
        g = 1 + i % G_MAX
        d = frame_desc(img, int(rng.integers(0, 10)), tiers[i % 4], g=g, dense=i == 5,
                       n_cand=[5, 0, 65535, 3][i % 4])
        d.kf, d.kappa_q = [-2, 127, 21, -128][i % 4], [65535, 0, 40000, 1][i % 4]
        if i % 4 == 3:  # outside the domain: refused, an empty job
            d.cent_base, d.tail_base = 0xFFFFFFFF, 0x80000001
        d.page_first = [0, 1, 65535, 7][i % 4]
        rows.append(np.frombuffer(sf.pack_frame(d, random_queries(rng, g, extremes=i % 3 == 0)),
                                  dtype=np.uint8))
    zero = bytearray(rows[0].tobytes())
    zero[33] = 0  # g = 0: consumed, no job
    rows.insert(3, np.frombuffer(bytes(zero), dtype=np.uint8))
    # a frame of one beat after a frame with g >= 1 (a review): its descriptor's
    # second half was the previous frame's, so its g was; the golden pads it with zeros
    # (g = 0: no job)
    rows.insert(6, rows[5][:32].copy())
    return rows, len(img.data)


@cocotb.test()
async def fields_match_golden(dut):
    await start(dut, {k: IDLE[k] for k in ("start", "cfg_user", "cfg_frames", "in_valid",
                                          "in_data", "in_last")}
                | {"job_free": 0, "load_ok": 0, "idle": 1})
    rng = np.random.default_rng(3)
    rows, img_bytes = _rows(rng)
    dut.cfg_img_bytes.value = img_bytes
    for k, (sel, dense) in enumerate([(rows, 0), (rows[:0], 0), (rows[2:5], 1),
                                      (rows[3:4], 0)]):
        jobs = Jobs(sel, dense, k, img_bytes)
        env = OperatorUnitEnv(dut, k, source=_source(sel), p_in=0.6, hooks=[jobs])
        if k == 0:
            mon = env.attach_monitors(streams=("in",), reqrsp=False)
        await env.call(len(sel), dense, None, None)
        assert jobs.seen == len(jobs.want) and jobs.dones == 1
    mon.check()
