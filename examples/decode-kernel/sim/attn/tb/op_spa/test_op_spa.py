"""cocotb test of hw/rtl/op_spa.sv in the harness's unit environment: every output word of
every frame from model/op_spa.py::golden (attend_frame, or zero words for a frame
frame_check refuses) and every request (address, beats) from frame_requests: in order
for one frame in flight; with two (FLIGHT = 2) the call's requests interleave the frames'
centroid requests with their other requests, each in frame order (merges),
against a stress memory (random latency and ready gaps) with input gaps and output
back-pressure, and once against the card's memory model (OperatorMemory) with the traffic
reported; the protocol monitor on every stream and the request/response port.

The frames: the author's seeded calls (one to four tiers, empty tiers, unranked, the dense
flag, DENSE for the call, levels on and off, both value representations, no sink, empty and
partial tails, nothing selected, an empty frame, G from 1 to G_MAX mixed in one call), then
a review's adversarial families (cases c1 to c14, adopted
2026-11-23): magnitudes at the extremes, equal keys and centroids, a late-rising softmax
maximum, zero value scales, near-zero score ties, page_first other than 1, kf and kappa_q
across their ranges, n_cand = N_CAND_MAX, heavy stalls, a seeded fuzz of every descriptor
field, resets in the middle of a call, the tail at the u16 limit (n_tail = 65,535: the
review's first hang), frames outside the domain (g = 0: the second hang; every reason of
frame_check), and captured Llama-3.1-8B-Instruct frames when the captures are on this host.
The last test checks that the frames run cover the format list of a review."""

import dataclasses
import os
import struct
from pathlib import Path

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.model import feed
from agentsparse.harness.operator.tb.common import (
    IDLE,
    P,
    FixedMemory,
    OperandMemory,
    OperatorUnitEnv,
    StreamSource,
    report_traffic,
    start,
)
from op_spa import (
    PRM,
    TIER_SETS,
    cfg_user,
    frame_check,
    frame_desc,
    frame_requests,
    golden,
    merges,
    random_image,
    random_queries,
)
from spa_ref import frame as sf

BB = P["BEAT_BYTES"]
IMG = 0x4000_0000
G = PARAMS["G_MAX"]
D, T = PARAMS["D"], PARAMS["T"]
# SPA_PHASES names a probe set (phases_probe below): only that test runs, and its
# report is the record of `asp harness sim --level unit` (the second revision)
PHASES = os.environ.get("SPA_PHASES") or None


def bench_test(**kw):
    """cocotb.test, skipped while a phase probe runs (SPA_PHASES set)."""
    return cocotb.test(skip=PHASES is not None, **kw)


SEEN: set[str] = set()  # format features the frames run so far exercised (last test)
RAN: set[str] = set()  # tests that ran


def _image(img):
    raw = img.data + bytes(-len(img.data) % BB)
    return {IMG + i: raw[i:i + BB] for i in range(0, len(raw), BB)}


class Reqs:
    def __init__(self):
        self.log = []

    def drive(self, env):
        pass

    def sample(self, env):
        d = env.dut
        if int(d.req_valid.value) and int(d.req_ready.value):
            self.log.append((int(d.req_addr.value), int(d.req_beats.value)))


class Ups:
    """The rescale shifts spa_smax hands to the accumulator (a late-rising maximum)."""

    def drive(self, env):
        pass

    def sample(self, env):
        s = env.dut.u_smax
        if int(s.w_valid.value) and int(s.w_ready.value) and int(s.w_resc.value):
            w = int(s.w_up.value)
            for g in range(G):
                u = (w >> (6 * g)) & 63
                SEEN.add("rescale" if u else "rescale0")
                if u == 63:
                    SEEN.add("rescale63")


def _note(row, img, dense, res):
    """Record the format features of one frame (a review's list)."""
    data = bytes(row)
    why = frame_check(data, len(img.data), bool(dense))
    if why is not None:
        SEEN.add(f"refused:{why}")
        return
    d, _ = sf.parse_frame(data, D)
    SEEN.update({f"g{d.g}", "twos" if d.repr == "twos" else "signmag",
                 "levels" if d.levels else "nolevels", "sink" if d.sink else "nosink",
                 f"tiers{len(d.tiers)}"})
    if d.page_first not in (0, 1):
        SEEN.add("page_first_other")
    if d.dense:
        SEEN.add("dense_flag")
    if dense:
        SEEN.add("dense_call")
    for kb, vb, _ in d.tiers:
        SEEN.update({f"bits{kb}", f"bits{vb}"})
    if d.kf <= 8:
        SEEN.add("kf_left")
    if d.kf > 71:
        SEEN.add("kf_huge")
    if d.kf == PARAMS["KF_MIN"]:
        SEEN.add("kf_min")
    if d.kappa_q in (0, 65535):
        SEEN.add(f"kappa{d.kappa_q}")
    if d.n_tail == 0:
        SEEN.add("tail0")
    elif d.n_tail % T:
        SEEN.add("tail_partial")
    if d.n_tail == 65535:
        SEEN.add("tail_max")
    SEEN.add("ranked" if res.ranked else ("unranked" if not (d.dense or dense) else "dense"))
    if res.ranked:
        s = np.sort(res.scores)[::-1]
        # near the top of the score range at this head width (the range scales with D)
        if np.abs(s).max() > 0.95 * 2 ** (PARAMS["SCORE_W"] - 1) * D / 128:
            SEEN.add("score_extreme")
        c = 0
        for _, _, n in d.tiers:
            c += n
            if 0 < c < len(s) and s[c - 1] == s[c]:
                SEEN.add("boundary_tie")


def _expect(rows, img, dense):
    """The golden words of a call's rows and its requests: centroid and other requests
    (``frame_requests(split=True)``), each over the call in frame order."""
    kv = np.frombuffer(img.data, dtype=np.uint8)
    words, cent, reqs, seq, per = b"", [], [], [], []
    for r in rows:
        words += golden(np.frombuffer(r, dtype=np.uint8)[None], kv, DENSE=dense).tobytes()
        if frame_check(r, len(img.data), bool(dense)) is not None:
            _note(r, img, dense, None)
            continue  # a refused frame reads nothing
        d, q = sf.parse_frame(r, D)
        d = dataclasses.replace(d, dense=d.dense or bool(dense))
        res = sf.attend_frame(d, q, img, PRM)
        _note(r, img, dense, res)
        c, r_ = frame_requests(d, res.selected, IMG, split=True)
        cent += c
        reqs += r_
        seq += c + r_
        per.append((len(c), len(r_)))
    return words, (cent, reqs, seq, per)


def merges_per_frame(log, cent, rest, per):
    """Whether ``log`` interleaves ``cent`` and ``rest`` (each in order) so that every
    frame's own requests keep its trace's order (contract section 6, amended 2026-11-24):
    a frame's first non-centroid request (its sink, or its first page) comes after its last
    centroid request. ``per``: each frame's (centroid, other) request counts, in frame
    order. The positions reachable in ``cent`` after each prefix of ``log`` (the rest's
    position is then fixed), as ``merges`` does, with the frame rule on each step into
    ``rest``."""
    need, ci, ri = [], 0, 0  # need[j]: centroid requests issued before rest[j] may go
    for nc, nr in per:
        ci += nc
        need += [ci] * nr
        ri += nr
    if len(log) != len(cent) + len(rest):
        return False
    js = {0}
    for k, e in enumerate(log):
        nxt = set()
        for j in js:  # j centroid requests taken, k - j others
            r = k - j
            if r < len(rest) and rest[r] == e and j >= need[r]:
                nxt.add(j)
            if j < len(cent) and cent[j] == e:
                nxt.add(j + 1)
        js = nxt
        if not js:
            return False
    return True


def check_requests(name, log, want):
    """One frame in flight: the requests in the trace's order, frame after frame; two:
    the call's other requests and its centroid requests interleaved, each in order, and
    every frame's own requests in its trace's order."""
    cent, rest, seq, per = want
    if PARAMS["FLIGHT"] == 1:
        assert log == seq, f"{name}: requests differ from the golden trace"
    else:
        assert merges(log, rest, cent), f"{name}: requests are no interleave of the frames'"
        # each frame's own requests in its trace's order: its centroids before its sink and
        # pages (a review: the interleave check alone let the sink gate be cut)
        assert merges_per_frame(log, cent, rest, per), \
            f"{name}: a frame's request went before its own centroid requests"


async def run_case(dut, name, img, frames, dense=0, seed=0, mem_kw=None, p_in=0.6, p_out=0.5,
                   max_cycles=20_000_000):
    """One call: ``frames`` are (desc, q) pairs or raw input rows (bytes)."""
    mem_kw = mem_kw if mem_kw is not None else dict(latency=(1, 40), p_req=0.7, p_rsp=0.7)
    rows = [f if isinstance(f, bytes) else sf.pack_frame(*f) for f in frames]
    reqs = Reqs()
    env = OperatorUnitEnv(dut, seed, memory=FixedMemory(_image(img), BB, seed=seed, **mem_kw),
                          p_in=p_in, p_out=p_out, out_bytes=BB, hooks=[reqs, Ups()])
    mon = env.attach_monitors()
    beats = []
    for r in rows:
        beats += feed.frames(r, len(r), BB)
    env.source = StreamSource([int.from_bytes(b, "little") for b, _ in beats],
                              [last for _, last in beats])
    cycles = await env.call(len(rows), cfg_user({"DENSE": dense}), [0, IMG, 0, 0],
                            [sum(len(r) for r in rows), len(img.data), 0, 0],
                            max_cycles=max_cycles)
    want, wreq = _expect(rows, img, dense)
    nreq = len(wreq[2])
    got = b"".join(env.out)
    assert len(got) == len(want), f"{name}: {len(got)} output bytes, expected {len(want)}"
    if got != want:
        wa, ga = np.frombuffer(want, "<i8"), np.frombuffer(got, "<i8")
        idx = np.nonzero(wa != ga)[0]
        raise AssertionError(f"{name}: {len(idx)} words differ from attend_frame, first at "
                             f"{idx[:4].tolist()} (got {ga[idx[:4]].tolist()}, want "
                             f"{wa[idx[:4]].tolist()}; {int((ga == 0).sum())} zero words)")
    check_requests(name, reqs.log, wreq)
    mon.check()
    env.out.clear()
    dut._log.info(f"{name}: {len(rows)} frames, {cycles} cycles, {nreq} requests")
    return cycles, sum(n for _, n in wreq[2])


def build_image(k, v, sv, n_pages, sink=True, levels=True, repr_="signmag", cent=None,
                order=None):
    pages = (np.arange(n_pages * T) if order is None else order).reshape(n_pages, T)
    if cent is None:
        cent = np.zeros((n_pages, D), dtype=np.int64)
    return sf.write_kv_image(k, v, sv, pages, cent, boundary=n_pages * T, sink=sink,
                             levels=levels, repr=repr_, params=PRM)


def desc(img, n_tail, tiers, *, g=G, kq=32768, kf=24, dense=False, n_cand=None, pf=None):
    d = frame_desc(img, n_tail, tiers, g=g, dense=dense, n_cand=n_cand)
    d.kappa_q, d.kf = kq, kf
    if pf is not None:
        d.page_first = pf
    return d


def raw_row(d, q, **patch):
    """pack_frame's bytes with fields set past its checks (DESC_FIELDS offsets; ``tier``
    = (index, kb, vb, n)); ``cut`` keeps only that many bytes."""
    buf = bytearray(sf.pack_frame(d, q))
    cut = patch.pop("cut", None)
    for nm, val in patch.items():
        if nm == "tier":
            i, kb, vb, n = val
            struct.pack_into("<BBH", buf, sf.TIER_OFFSET + 4 * i, kb, vb, n)
            continue
        code, off = next((c, o) for f, c, o in sf.DESC_FIELDS if f == nm)
        struct.pack_into("<" + code, buf, off, val)
    return bytes(buf[:cut] if cut else buf)


def _author_calls(rng):
    for k, (levels, repr_, sink, ext) in enumerate([(True, "signmag", True, False),
                                                    (False, "signmag", True, False),
                                                    (False, "twos", False, False),
                                                    (True, "twos", True, True)]):
        img = random_image(rng, 11, 37, sink=sink, levels=levels, repr_=repr_, extremes=ext)
        frames = []
        for j, tiers in enumerate(TIER_SETS):
            g = 1 + (k + j) % G
            frames.append((frame_desc(img, (9 * j + k) % 38, tiers, g=g),
                           random_queries(rng, g, extremes=ext)))
        frames.append((frame_desc(img, 5, ((4, 4, 2),), dense=True), random_queries(rng, G)))
        yield img, frames, 0
        yield img, frames[:3], 1  # the same frames, every one dense (the baseline)
    img = random_image(rng, 0, 3, sink=False)
    yield img, [(frame_desc(img, 0, ((4, 4, 2),), g=2, n_cand=0), random_queries(rng, 2)),
                (frame_desc(img, 3, ((4, 4, 2),), g=1, n_cand=0), random_queries(rng, 1))], 0


@bench_test()
async def frames_match_golden(dut):
    RAN.add("frames_match_golden")
    await start(dut, IDLE)
    rng = np.random.default_rng(19)
    for i, (img, frames, dense) in enumerate(_author_calls(rng)):
        await run_case(dut, f"author call {i}", img, frames, dense, seed=i)


@bench_test()
async def card_memory_traffic(dut):
    RAN.add("card_memory_traffic")
    await start(dut, IDLE)
    rng = np.random.default_rng(20)
    img = random_image(rng, 40, 30)
    frames = [(frame_desc(img, 30, ((8, 8, 2), (4, 4, 6))), random_queries(rng, G))
              for _ in range(3)]
    rows = [sf.pack_frame(*f) for f in frames]
    reqs = Reqs()
    env = OperatorUnitEnv(dut, 9, memory=OperandMemory([(IMG, _image(img))],
                                                       n_ids=1 << P["TAG_W"]),
                          out_bytes=BB, hooks=[reqs])
    mon = env.attach_monitors()
    beats = []
    for r in rows:
        beats += feed.frames(r, len(r), BB)
    env.source = StreamSource([int.from_bytes(b, "little") for b, _ in beats],
                              [last for _, last in beats])
    cycles = await env.call(len(rows), 0, [0, IMG, 0, 0],
                            [sum(len(r) for r in rows), len(img.data), 0, 0],
                            max_cycles=3_000_000)
    want, wreq = _expect(rows, img, 0)
    assert b"".join(env.out) == want
    check_requests("card memory", reqs.log, wreq)
    mon.check()
    report_traffic(env, cycles, elems=len(frames))


# the kernel's sparse budgets (decode-kernel dk_pack.BUDGETS): 8-bit pages, then 4-bit
NCAND_BUDGETS = {"b70": ((8, 8, 16), (4, 4, 54)), "b140": ((8, 8, 32), (4, 4, 108))}


@bench_test()
async def ncand_cycles(dut):
    """Cycles a frame against the number of candidates: calls of three frames (two in
    flight) at 256, 1,024 and N_CAND_MAX candidates, each budget, on the card's memory
    model with the input always offered and the output always taken; every frame
    bit-exact and every request as the golden's. Reported: cycles a frame of each call
    and the slope per candidate between 1,024 and N_CAND_MAX (at 256 the back stage, the
    budget's page fetches, still sets the pace)."""
    RAN.add("ncand_cycles")
    await start(dut, IDLE)
    rng = np.random.default_rng(41)
    n_max = PARAMS["N_CAND_MAX"]
    img = random_image(rng, n_max + 1, 64)
    metrics = {}
    for b, tiers in NCAND_BUDGETS.items():
        per = {}
        for n in (256, 1024, n_max):
            frames = [(frame_desc(img, 16 * (j + 1), tiers, n_cand=n), random_queries(rng, G))
                      for j in range(3)]
            rows = [sf.pack_frame(*f) for f in frames]
            assert all(frame_check(r, len(img.data), False) is None for r in rows)  # ranked
            reqs = Reqs()
            env = OperatorUnitEnv(dut, n, memory=OperandMemory(
                [(IMG, _image(img))], n_ids=1 << P["TAG_W"]), out_bytes=BB, hooks=[reqs])
            mon = env.attach_monitors()
            beats = []
            for r in rows:
                beats += feed.frames(r, len(r), BB)
            env.source = StreamSource([int.from_bytes(x, "little") for x, _ in beats],
                                      [last for _, last in beats])
            cycles = await env.call(len(rows), 0, [0, IMG, 0, 0],
                                    [sum(len(r) for r in rows), len(img.data), 0, 0],
                                    max_cycles=3_000_000)
            want, wreq = _expect(rows, img, 0)
            assert b"".join(env.out) == want, f"ncand {b} {n}: words differ from the golden"
            check_requests(f"ncand {b} {n}", reqs.log, wreq)
            mon.check()
            per[n] = cycles / len(rows)
            metrics[f"frame_cycles_{b}_n{n}"] = (round(per[n], 1), "cycles")
            dut._log.info(f"ncand {b} n = {n}: {cycles} cycles, {per[n]:.0f} a frame")
        slope = (per[n_max] - per[1024]) / (n_max - 1024)
        metrics[f"frame_slope_{b}"] = (round(slope, 3), "cycles")
        dut._log.info(f"ncand {b}: {slope:.3f} cycles a candidate")
    from agentsparse.flow.tb import report

    report(**metrics)


@bench_test()
async def c1_max_magnitude(dut):
    """kf = KF_MIN, kappa_q = 65535, keys, queries and centroids at +-127: |y| near 2^47,
    centroid scores at +-8,258,048 with ties; two's complement; the dense flag."""
    RAN.add("c1")
    await start(dut, IDLE)
    rng = np.random.default_rng(1)
    n_pages, tail = 7, 21
    s = n_pages * T + tail
    k = np.full((s, D), 127)
    v = np.where(rng.random((s, D)) < 0.5, -127, 127)
    sv = np.full(s, 65535)
    cent = np.where(np.arange(n_pages)[:, None] % 2 == 0, 127, -127) * np.ones((1, D),
                                                                                dtype=np.int64)
    for levels in (False, True):
        img = build_image(k, v, sv, n_pages, levels=levels, repr_="twos", cent=cent)
        qp, qn = np.full((G, D), 127), np.full((G, D), -127)
        fr = [(desc(img, 21, ((8, 8, 2), (2, 2, 2)), kq=65535, kf=-2), qp),
              (desc(img, 21, ((8, 8, 2), (2, 2, 2)), kq=65535, kf=-2), qn),
              (desc(img, 17, ((8, 8, 1), (6, 6, 1), (4, 4, 1), (2, 2, 1)), kq=65535, kf=-2), qp),
              (desc(img, 5, ((8, 8, 3),), kq=65535, kf=-2, dense=True), qn)]
        await run_case(dut, f"c1 levels={levels}", img, fr, seed=1)


@bench_test()
async def c2_equal_keys_ties(dut):
    """All-equal keys (lo == hi, r = 0), all-equal centroids (every tier boundary inside a
    tie), kappa_q = 0 (every logit 0), kappa_q = 1 with kf = 127."""
    RAN.add("c2")
    await start(dut, IDLE)
    rng = np.random.default_rng(2)
    n_pages, tail = 9, 16
    s = n_pages * T + tail
    k = np.repeat(rng.integers(-127, 128, (1, D)), s, axis=0)
    v = rng.integers(-127, 128, (s, D))
    sv = rng.integers(1, 65536, s)
    img = build_image(k, v, sv, n_pages, cent=np.full((n_pages, D), 5))
    q = rng.integers(-127, 128, (G, D))
    tiers = ((8, 8, 1), (6, 4, 1), (4, 2, 1), (2, 2, 1))
    fr = [(desc(img, 16, tiers), q), (desc(img, 16, tiers, kq=0), q),
          (desc(img, 3, tiers, kq=1, kf=127), q), (desc(img, 0, ((4, 4, 3), (2, 2, 2))), q)]
    await run_case(dut, "c2", img, fr, seed=2)


@bench_test()
async def c3_late_max(dut):
    """The softmax maximum rises page by page (sink lowest, tail highest): rescale shifts of
    every size from 1 to past 63, negative acc, at several logit scales; a jump of 64."""
    RAN.add("c3")
    await start(dut, IDLE)
    rng = np.random.default_rng(3)
    n_pages, tail = 12, 40
    s = n_pages * T + tail
    k = np.zeros((s, D), dtype=np.int64)
    k[:, 1:] = rng.integers(-3, 4, (s, D - 1))
    ramp = np.linspace(-127, 120, n_pages).round().astype(int)
    for p in range(n_pages):
        k[p * T:(p + 1) * T, 0] = np.clip(ramp[p] + rng.integers(0, 3, T), -127, 127)
    k[n_pages * T:, 0] = np.linspace(100, 127, tail).round().astype(int)
    v = rng.integers(-127, 128, (s, D))
    v[:, :8] = -127
    sv = rng.integers(1, 65536, s)
    for levels in (True, False):
        img = build_image(k, v, sv, n_pages, levels=levels)
        q = np.zeros((G, D), dtype=np.int64)
        q[:, 0] = [127, 100, 60, 1]
        fr = [(desc(img, 40, ((8, 8, 64),), kq=32768, kf=kf), q) for kf in (23, 21, 19, 16)]
        fr.append((desc(img, 40, ((4, 2, 64),), kq=65535, kf=19), q))
        await run_case(dut, f"c3 levels={levels}", img, fr, seed=3)
    k2 = np.zeros((2 * T + 1, D), dtype=np.int64)
    k2[T:2 * T, 0] = 127
    k2[2 * T, 0] = 125
    v2 = rng.integers(-127, 128, (2 * T + 1, D))
    img2 = build_image(k2, v2, np.full(2 * T + 1, 7), 2, levels=False)
    q2 = np.zeros((G, D), dtype=np.int64)
    q2[:, 0] = 127
    await run_case(dut, "c3 jump64", img2, [(desc(img2, 1, ((8, 8, 1),), kf=23), q2),
                                            (desc(img2, 1, ((8, 8, 1),), kf=22), q2)], seed=4)


@bench_test()
async def c4_zero_scales(dut):
    """Value scales of 0 (u16 allows them; write_kv_image does not write them) in the sink,
    every page header and part of the tail."""
    RAN.add("c4")
    await start(dut, IDLE)
    rng = np.random.default_rng(4)
    img = random_image(rng, 8, 30)
    data = bytearray(img.data)
    hb, hs = img.base("HDR"), PRM.hdr_stride
    for p in range(img.n_pages):
        data[hb + p * hs: hb + p * hs + 2 * T] = bytes(2 * T)
    pb = img.base("POS")
    data[pb: pb + 2 * T] = bytes(2 * T)
    data[pb + PRM.raw_stride: pb + PRM.raw_stride + 10] = bytes(10)
    img = dataclasses.replace(img, data=bytes(data))
    SEEN.add("zero_sv")
    await run_case(dut, "c4", img, [(desc(img, 30, ((8, 8, 2), (4, 4, 2))),
                                     random_queries(rng, G)),
                                    (desc(img, 30, ((2, 2, 7),)), random_queries(rng, G))], seed=5)


@bench_test()
async def c5_near_zero_ties(dut):
    """Scores in {-1, 0, 1} with every tier boundary inside a tie; all scores -3 but one;
    G = 1."""
    RAN.add("c5")
    await start(dut, IDLE)
    rng = np.random.default_rng(5)
    n_pages, tail = 41, 3
    s = n_pages * T + tail
    k = rng.integers(-127, 128, (s, D))
    v = rng.integers(-127, 128, (s, D))
    sv = rng.integers(1, 65536, s)
    cent = np.zeros((n_pages, D), dtype=np.int64)
    cent[:, 0] = rng.integers(-1, 2, n_pages)
    img = build_image(k, v, sv, n_pages, cent=cent)
    q = np.zeros((G, D), dtype=np.int64)
    q[0, 0] = 1
    q2 = rng.integers(-127, 128, (G, D))
    cent2 = np.full((n_pages, D), -3)
    cent2[17] = 0
    img2 = build_image(k, v, sv, n_pages, cent=cent2)
    q3 = np.ones((G, D), dtype=np.int64)
    tiers = ((8, 8, 3), (6, 6, 5), (4, 4, 7), (2, 2, 9))
    await run_case(dut, "c5", img, [(desc(img, 3, tiers), q),
                                    (desc(img, 0, ((2, 8, 20), (8, 2, 19))), q),
                                    (desc(img, 2, tiers, g=1), q2[:1])], seed=6)
    await run_case(dut, "c5 neg", img2, [(desc(img2, 3, ((8, 8, 1), (2, 2, 30))), q3),
                                         (desc(img2, 3, ((4, 4, 39),)), q3)], seed=7)


@bench_test()
async def c6_page_first(dut):
    """Candidates from page 3, and page_first 0 with the sink (the sink page then also a
    candidate); (kappa_q, kf) at several values, left shifts included; G of 1 to 3."""
    RAN.add("c6")
    await start(dut, IDLE)
    rng = np.random.default_rng(6)
    img = random_image(rng, 12, 19)
    fr = []
    for i, (kq, kf) in enumerate([(65535, 0), (1, 8), (40000, 9), (32768, 30), (65535, 127),
                                  (12345, 3)]):
        g = 1 + i % 3
        fr.append((desc(img, 19 - 3 * i, ((8, 8, 2), (4, 2, 2)), kq=kq, kf=kf, pf=3,
                        n_cand=7, g=g), random_queries(rng, g)))
    fr.append((desc(img, 4, ((8, 8, 3), (2, 2, 3)), pf=0, n_cand=12), random_queries(rng, G)))
    await run_case(dut, "c6", img, fr, seed=8)


@bench_test()
async def c7_ncand_max(dut):
    """A ranked frame at N_CAND_MAX candidates (score RAM full), scores with many ties."""
    RAN.add("c7")
    await start(dut, IDLE)
    rng = np.random.default_rng(7)
    n = PARAMS["N_CAND_MAX"]
    n_pages, tail = n + 1, 5
    s = n_pages * T + tail
    k = rng.integers(-127, 128, (s, D))
    v = rng.integers(-127, 128, (s, D))
    sv = rng.integers(1, 65536, s)
    cent = np.zeros((n_pages, D), dtype=np.int64)
    cent[:, :2] = rng.integers(-20, 21, (n_pages, 2))
    img = build_image(k, v, sv, n_pages, cent=cent)
    q = rng.integers(-127, 128, (G, D))
    await run_case(dut, "c7", img, [(desc(img, 5, ((8, 8, 2), (4, 4, 3), (2, 2, 1))), q),
                                    (desc(img, 0, ((2, 2, 4),)), q)], seed=9,
                   mem_kw=dict(latency=(1, 10)))


@bench_test()
async def c8_heavy_stalls(dut):
    """The author's frames under heavy stalls (request ready 0.1, responses 0.1, latency to
    300, input 0.1, output 0.05); one outstanding request; latency-1 memory, output 0.02."""
    RAN.add("c8")
    await start(dut, IDLE)
    calls = list(_author_calls(np.random.default_rng(19)))
    for j, (img, frames, dense) in enumerate([calls[0], calls[6], calls[8]]):
        await run_case(dut, f"c8 heavy {j}", img, frames, dense, seed=20 + j,
                       mem_kw=dict(latency=(1, 300), p_req=0.1, p_rsp=0.1), p_in=0.1,
                       p_out=0.05)
    img, frames, dense = calls[2]
    await run_case(dut, "c8 one-outstanding", img, frames, dense, seed=30,
                   mem_kw=dict(latency=(50, 120), max_outstanding=1, p_rsp=0.5))
    await run_case(dut, "c8 fast-mem slow-out", img, frames, dense, seed=31,
                   mem_kw=dict(latency=1), p_in=1.0, p_out=0.02)


def fuzz_frames(rng, img, nf):
    fr = []
    for _ in range(nf):
        g = int(rng.integers(1, G + 1))
        bits = [8, 6, 4, 2]
        tiers = tuple((int(rng.choice(bits)), int(rng.choice(bits)), int(rng.integers(0, 6)))
                      for _ in range(int(rng.integers(1, 5))))
        pf = int(rng.integers(0, max(1, img.n_pages - 1) + 1)) if rng.random() < 0.3 \
            else img.page_first
        nc = int(rng.integers(0, img.n_pages - pf + 1)) if rng.random() < 0.5 \
            else img.n_pages - pf
        kf = int(rng.choice([-2, -1, 0, 3, 8, 9, 12, 16, 20, 23, 24, 26, 30, 40, 63, 64, 100,
                             127]))
        kq = int(rng.choice([0, 1, 255, 32768, 40000, 65535, int(rng.integers(0, 65536))]))
        tail = int(rng.integers(0, img.tokens - img.boundary + 1))
        d = desc(img, tail, tiers, g=g, kq=kq, kf=kf, dense=bool(rng.random() < 0.15),
                 n_cand=nc, pf=pf)
        mode = rng.random()
        if mode < 0.2:
            q = np.where(rng.random((g, D)) < 0.5, -127, 127)
        elif mode < 0.4:
            q = rng.integers(-2, 3, (g, D))
        else:
            q = rng.integers(-127, 128, (g, D))
        fr.append((d, q))
    return fr


def fuzz_image(rng):
    n_pages = int(rng.integers(1, 14))
    sink = bool(rng.random() < 0.7)
    tail = int(rng.integers(0, 40))
    s = n_pages * T + tail
    kind = rng.random()
    if kind < 0.25:
        k = np.where(rng.random((s, D)) < 0.5, -127, 127)
    elif kind < 0.45:  # narrow ranges per page (small r, often 0)
        k = np.clip(np.repeat(rng.integers(-127, 128, (1, D)), s, axis=0)
                    + rng.integers(0, 2, (s, D)), -127, 127)
    else:
        k = rng.integers(-127, 128, (s, D))
    v = rng.integers(-127, 128, (s, D)) if rng.random() < 0.7 else np.where(
        rng.random((s, D)) < 0.5, -127, 127)
    sv = rng.integers(1, 65536, s) if rng.random() < 0.7 else np.full(s, 65535)
    order = np.arange(n_pages * T)
    first = T if sink else 0
    order[first:] = first + rng.permutation(n_pages * T - first)
    cent = rng.integers(-127, 128, (n_pages, D)) if rng.random() < 0.5 else \
        np.tile(rng.integers(-1, 2, (n_pages, 1)), (1, D))
    return build_image(k, v, sv, n_pages, sink=sink, levels=bool(rng.random() < 0.6),
                       repr_=str(rng.choice(["signmag", "twos"])), cent=cent, order=order)


@bench_test()
async def c9_fuzz(dut):
    """Random descriptors of every field over random images, random memory pacing (40
    seeded calls; the review ran seeds 100 to 219)."""
    RAN.add("c9")
    await start(dut, IDLE)
    for c in range(int(os.environ.get("SPA_FUZZ_CALLS", "40"))):
        seed = 100 + c
        rng = np.random.default_rng(seed)
        img = fuzz_image(rng)
        fr = fuzz_frames(rng, img, int(rng.integers(1, 7)))
        dense = int(rng.random() < 0.15)
        p = float(rng.choice([1.0, 0.7, 0.3]))
        await run_case(dut, f"c9 seed {seed}", img, fr, dense, seed=seed,
                       mem_kw=dict(latency=(1, int(rng.choice([1, 40, 200]))), p_req=p,
                                   p_rsp=float(rng.choice([1.0, 0.7, 0.3]))),
                       p_in=float(rng.choice([1.0, 0.6, 0.2])),
                       p_out=float(rng.choice([1.0, 0.5, 0.1])))


@bench_test()
async def c10_reset_mid_call(dut):
    """A reset in the middle of a call (in R1, in R2, in the read-out), then a fresh call.
    The reset is held until the memory has answered every request issued before it, as the
    shell's op_soft_reset does (it drops those responses while the unit is in reset and
    releases it once the port is quiet): a response to a pre-reset request arriving after
    the reset is not one the unit can tell apart (one tag). The review's c10 released the
    reset after 3 cycles with such responses still coming, and passed at its four cut
    points by timing alone (c2af683 fails it at cuts 28, 33, 41 and 43: the unit takes a
    stale centroid beat); the cut points below include those."""
    RAN.add("c10")
    await start(dut, IDLE)
    rng = np.random.default_rng(10)
    img = random_image(rng, 10, 25)
    fr = [(desc(img, 25, ((8, 8, 2), (4, 2, 3))), random_queries(rng, G)) for _ in range(3)]
    rows = [sf.pack_frame(*f) for f in fr]
    for cut in (28, 30, 33, 34, 36, 41, 43, 400, 2500, 6000):
        env = OperatorUnitEnv(dut, cut, memory=FixedMemory(_image(img), BB, latency=(1, 40),
                                                           seed=cut), p_in=0.7, p_out=0.5,
                              out_bytes=BB)
        beats = []
        for r in rows:
            beats += feed.frames(r, len(r), BB)
        env.source = StreamSource([int.from_bytes(b, "little") for b, _ in beats],
                                  [last for _, last in beats])
        env.configure(len(rows), 0, [0, IMG, 0, 0], [sum(len(r) for r in rows),
                                                     len(img.data), 0, 0])
        await env.run(1)
        dut.start.value = 1
        await env.run(1)
        dut.start.value = 0
        await env.run(cut)
        # the old call's input goes with the reset: withdrawn in the cycle rst_n falls (the
        # stream rules allow it in reset) and never offered again, so no beat is still on
        # in_valid at the release for the next call's environment to withdraw
        env.idle()
        env.source = None
        dut.rst_n.value = 0
        quiet = 0
        for _ in range(5000):  # the old call's memory answers its requests; the unit drops them
            await env.run(1)
            quiet = 0 if int(dut.rsp_valid.value) else quiet + 1
            if quiet >= 64:
                break
        assert quiet >= 64, "the memory did not go quiet"
        dut.rst_n.value = 1
        await env.run(2)
        await run_case(dut, f"c10 after reset at {cut}", img, fr, seed=cut + 1)


@bench_test()
async def c11_long_tail(dut):
    """n_tail = 65,535, the u16 limit: 4,096 raw tail pages, the last with 15 valid tokens.
    Before the fix spa_sched's 16-bit tail counter wrapped at the 4,096th page and the
    scheduler fetched the tail again forever (a review)."""
    RAN.add("c11")
    await start(dut, IDLE)
    rng = np.random.default_rng(11)
    nt = 65535
    s = T + nt
    img = build_image(rng.integers(-127, 128, (s, D)), rng.integers(-127, 128, (s, D)),
                      rng.integers(1, 65536, s), 1, sink=True, levels=False)
    fr = [(desc(img, nt, ((8, 8, 1),), g=1, n_cand=0), random_queries(rng, 1))]
    await run_case(dut, "c11 n_tail 65535", img, fr, seed=12, mem_kw=dict(latency=1),
                   p_in=1.0, p_out=1.0, max_cycles=1_500_000)


@bench_test()
async def c12_outside_domain(dut):
    """Frames outside the domain between valid frames of one call: g = 0 (before the fix:
    no done, a review) gives no output beats, also a frame of one beat after a
    frame with g = 4 (before the fix of 2026-11-25: 33 x 4 zero beats, a review); every other reason of frame_check
    gives OUT_Q_BYTES / 32 x min(g, G_MAX) zero beats and no reads; the valid frames around them stay
    bit-exact."""
    RAN.add("c12")
    await start(dut, IDLE)
    rng = np.random.default_rng(12)
    img = random_image(rng, 10, 20)
    ok = desc(img, 20, ((8, 8, 2), (4, 4, 2)), g=4)
    q4 = random_queries(rng, 4)
    good = sf.pack_frame(ok, q4)
    bad = [raw_row(ok, q4, g=0, cut=64),  # the review's g = 0 frame: descriptor beats only
           raw_row(ok, q4, g=0),  # g = 0 with four queries' beats
           raw_row(ok, q4, g=7) + bytes(3 * D),  # g > G_MAX
           raw_row(ok, q4, cut=64 + 3 * D),  # one query's beats missing
           raw_row(ok, q4, n_tiers=0), raw_row(ok, q4, n_tiers=5),
           raw_row(ok, q4, tier=(1, 0, 4, 2)), raw_row(ok, q4, tier=(1, 4, 10, 2)),
           raw_row(ok, q4, tier=(0, 3, 8, 2)), raw_row(ok, q4, kf=-100), raw_row(ok, q4, kf=-3),
           raw_row(ok, q4, hdr_base=ok.hdr_base + 8), raw_row(ok, q4, n_tail=60),
           raw_row(ok, q4, n_cand=200),
           raw_row(ok, q4, cut=32)]  # one beat after a g = 4 frame: g = 0 (a review)
    await run_case(dut, "c12 g = 0 last", img, [good, bad[0]], seed=15, max_cycles=200_000)
    rows = [good]
    for b in bad:
        rows += [b, good]
    await run_case(dut, "c12 refused frames", img, rows, seed=13)
    await run_case(dut, "c12 refused frames, DENSE", img, rows[:9], dense=1, seed=14)


@bench_test()
async def c13_ncand_over_max(dut):
    """A ranked frame with N_CAND_MAX + 7 candidates is refused (it was computed with a
    wrapped score RAM before); the same frame unranked under DENSE is computed."""
    RAN.add("c13")
    await start(dut, IDLE)
    rng = np.random.default_rng(13)
    n_pages = PARAMS["N_CAND_MAX"] + 8
    s = n_pages * T
    img = build_image(rng.integers(-127, 128, (s, D)), rng.integers(-127, 128, (s, D)),
                      rng.integers(1, 65536, s), n_pages,
                      cent=rng.integers(-127, 128, (n_pages, D)))
    d = desc(img, 0, ((8, 8, 2), (4, 4, 2)), g=4)
    q = random_queries(rng, 4)
    ok = desc(img, 0, ((8, 8, 2), (4, 4, 2)), g=4, n_cand=9)
    await run_case(dut, "c13 n_cand over max", img, [(d, q), (ok, q)], seed=13,
                   mem_kw=dict(latency=1))


CAPS = {128: [],  # the attention study's D = 128 captures: not part of this snapshot
        64: []}[D]  # no captures at D = 64 (tb/attn_k runs the kernel emulator's own frames)


@cocotb.test(skip=PHASES is not None or not CAPS
             or not all(p.parent.is_dir() for p, _ in CAPS))
async def c14_capture_frames(dut):
    """Captured frames (captures.json; outside the repository, so skipped on a host without
    them) against attend_frame and the capture's own expected rows, under random stalls:
    Llama-3.1-8B-Instruct at D = 128 (the policy's integers); none at D = 64 (dk-attn)."""
    RAN.add("c14")
    await start(dut, IDLE)
    from agentsparse.bridge import opframes
    for stem, ci in CAPS:
        call = opframes.read(str(stem)).call(ci)
        x, kvb = call.operands
        data = bytes(np.asarray(kvb, dtype=np.uint8))
        img = sf.KVImage(data, {}, np.zeros((0, T)), [], 0, 0, True, True, "signmag", PRM)
        want = np.stack([golden(np.asarray(r)[None], np.asarray(kvb, dtype=np.uint8))[0]
                         for r in x])
        assert np.array_equal(want, call.expected), "golden differs from the capture"
        await run_case(dut, f"c14 {stem.parent.name}/{stem.name} call {ci}", img,
                       [bytes(np.asarray(r, dtype=np.uint8)) for r in x], seed=14)


# The probe sets (SPA_PHASES; ph_set in the record says which ran): 1 the 16k-token
# captures (each tier table at layers 0, 15, 31, call 0 of each: 16 frames a call), 2 the
# 4k-token captures of harness_points.json, 3 its two seeded points.
_CAPDIR = os.environ.get("SPA_CAPTURES", "captures")  # the attention study's captures (not here)
_LARGE = f"{_CAPDIR}/cap_large"
_SMALL = f"{_CAPDIR}/cap_small"
PHASE_SETS = {
    "large": (1, [(f"{_LARGE}/{t}/L{lay:02d}_c001", 0) for t in ("u4lv", "t84lv16", "u8")
                  for lay in (0, 15, 31)]),
    "small": (2, [(f"{_SMALL}/{t}/L{lay:02d}_c001", c) for t in ("u4lv", "t84lv16", "u8")
                  for lay, c in ((0, 0), (15, 3), (31, 7))]),
    "seeded": (3, [({"frames": 6, "n_pages": 12, "tail": 20, "seed": 1}, None),
                   ({"frames": 6, "n_pages": 9, "tail": 37, "seed": 2, "levels": False,
                     "repr": "twos", "sink": False}, None)]),
}
for _t in ("u4lv", "t84lv16", "u8"):  # one tier table of the 16k set (a shorter probe)
    PHASE_SETS[f"large_{_t}"] = (10 + ("u4lv", "t84lv16", "u8").index(_t),
                                 [c for c in PHASE_SETS["large"][1] if f"/{_t}/" in c[0]])


def _phase_call(src, ci):
    """(rows, image bytes, expected words or None) of one probe call."""
    if ci is None:  # a seeded point, as the harness builds it (model/op_spa.py::workload)
        from op_spa import workload
        w = workload(src, {"G": G})
        x, kvb = w["operands"]
        return [bytes(r) for r in x], bytes(kvb), None
    from agentsparse.bridge import opframes
    call = opframes.read(src).call(ci)
    x, kvb = call.operands
    return ([bytes(np.asarray(r, dtype=np.uint8)) for r in x],
            bytes(np.asarray(kvb, dtype=np.uint8)), np.asarray(call.expected))


@cocotb.test(skip=PHASES is None)
async def phases_probe(dut):
    """Where the cycles of a frame go (tb/op_spa/phases.py), on the card's memory model
    with the input always offered and the output always taken (as the shell does): the
    calls of the set SPA_PHASES names, each bit-exact against the golden and the capture's
    expected rows, requests equal to the golden trace; one report for the set."""
    from phases import Phases
    code, calls = PHASE_SETS[PHASES]
    await start(dut, IDLE)
    dense = int(PARAMS["DENSE"])
    probe = Phases()
    total, frames, env, beats_n, reqs_n, act = 0, 0, None, 0, 0, 0
    for k, (src, ci) in enumerate(calls):
        rows, data, expected = _phase_call(src, ci)
        img = sf.KVImage(data, {}, np.zeros((0, T)), [], 0, 0, True, True, "signmag", PRM)
        reqs = Reqs()
        env = OperatorUnitEnv(dut, 40 + k, memory=OperandMemory(
            [(IMG, _image(img))], n_ids=1 << P["TAG_W"]), out_bytes=BB, hooks=[reqs, probe])
        mon = env.attach_monitors()
        beats = []
        for r in rows:
            beats += feed.frames(r, len(r), BB)
        env.source = StreamSource([int.from_bytes(b, "little") for b, _ in beats],
                                  [last for _, last in beats])
        cycles = await env.call(len(rows), cfg_user({"DENSE": dense}), [0, IMG, 0, 0],
                                [sum(len(r) for r in rows), len(img.data), 0, 0],
                                max_cycles=60_000_000)
        want, wreq = _expect(rows, img, dense)
        got = b"".join(env.out)
        assert got == want, f"phases {src} call {ci}: words differ from the golden"
        if expected is not None and not dense:
            assert want == np.ascontiguousarray(expected).tobytes(), "golden differs from capture"
        check_requests(f"phases {src} call {ci}", reqs.log, wreq)
        mon.check()
        env.out.clear()
        total += cycles
        frames += len(rows)
        beats_n += env._call_stats["beats"]
        reqs_n += env._call_stats["requests"]
        act += env.active_cycles
        dut._log.info(f"phases {src} call {ci}: {len(rows)} frames, {cycles} cycles")
    m = probe.metrics()
    m["ph_set"] = (code, "count")
    # the memory counts of the whole set (traffic() alone gives the last call's)
    m.update(bytes_read=(beats_n * BB, "bytes"), requests=(reqs_n, "count"),
             beats_per_request=(beats_n / max(reqs_n, 1), "beats"),
             port_efficiency=(beats_n / max(total, 1), "fraction"),
             res_active_cycles=(act, "cycles"),
             active_port_efficiency=(beats_n / max(act, 1), "fraction"),
             preamble_cycles=(max(0, total - act), "cycles"))
    report_traffic(env, total, elems=frames, **m)


NEEDED = {"g1", "g2", "g3", "g4", "page_first_other", "twos", "signmag", "nosink", "sink",
          "unranked", "ranked", "dense", "dense_flag", "dense_call", "bits2", "bits4",
          "bits6", "bits8", "tiers1", "tiers2", "tiers3", "tiers4", "kf_left", "kf_huge",
          "kf_min", "kappa0", "kappa65535", "score_extreme", "boundary_tie", "rescale",
          "rescale63", "zero_sv", "levels", "nolevels", "tail0", "tail_partial", "tail_max",
          "refused:g=0", "refused:g>G_MAX", "refused:short", "refused:n_tiers",
          "refused:bits", "refused:kf", "refused:n_cand", "refused:align", "refused:image"}


@bench_test()
async def zz_format_coverage(dut):
    """The frames above exercise every item of a review's list and every refusal
    (checked only when every test above ran)."""
    if not {"frames_match_golden", "c1", "c3", "c4", "c5", "c6", "c11", "c12", "c13"} <= RAN:
        dut._log.info("format coverage not checked: a test filter left tests out")
        return
    missing = NEEDED - SEEN
    assert not missing, f"format features no frame exercised: {sorted(missing)}"
    dut._log.info(f"format coverage: {len(SEEN)} features, all {len(NEEDED)} needed")

