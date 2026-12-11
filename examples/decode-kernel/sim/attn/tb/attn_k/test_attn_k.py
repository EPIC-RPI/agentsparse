"""cocotb test of hw/rtl/attn_k.sv, the attention unit at the decode kernel's boundary, on
frames made of the kernel emulator's own codes (model/dk_frames.py; decode-kernel at the
pinned commit, toy-D: D = 64, G_Q = 4).

The kernel's request loop is stood in for by the harness's memory models behind the
req/rsp pair: the kernel's addresses carry the K/V port in bits 30:28 (contract C10), the
operand entry is the kernel's ``{0, 2^31}``, and the memory holds each port's images at
their tagged addresses (an address no image holds fails the test, which is the per-port
bound the unit's own check no longer gives under C10). Every output frame of every input
frame equals model/attn_k.py's golden: ``op_spa.golden`` (``attend_frame``) of the frame on
its image's own bytes, one zero beat where op_spa answers nothing (g = 0, one-beat frames);
the requests of a call are the frames' golden requests (as a multiset: two frames in
flight interleave them; the order within a frame is op_spa's own bench's to check).

Tests (``N6_CTX`` = 0, the regression; ``graph_plan`` checks the engine's plan in decode-kernel's
``dk_graph``, its last test):
- ``emulator_tail_frames``: the emulator's prefill (every position a decode row, both
  layers, both KV heads) in all-tail images (the kernel's packer today), the memory
  serving the kernel's own tail bytes (``dk_kv.pack_tail``, ``kv_app``'s appends) while
  the golden reads the unit's ``write_kv_image`` of the emulator's codes; several frames a
  call over both ports, random input gaps, output back-pressure, memory latency 1 to 40
  cycles with ready gaps; ``NC_TAIL_SM = 1`` (the negative control nc-signmag-tail)
  serves the pre-K1 tail (values sign-magnitude), which must fail;
- ``emulator_paged_frames``: layer 0 at 1,200 tokens in paged images (sink, 70 pages,
  levels), the flagship policy's tier tables (u4lv, t84lv16, u8) and the dense flag, mixed
  in one call with refused frames (g > G_MAX, kf below KF_MIN, a bad tier width), frames of
  g = 0 and of one beat (the adapter's filler), with heavy stalls;
- ``loop_latency``: the same paged frames (no refused ones) at request-loop latencies of
  86, 160 and 240 cycles (FixedMemory, no other stall), cycles of each call reported as
  ``cycles_lat<L>`` (the function record's metrics): how much the kernel's longer request
  loop costs at MAX_OUT outstanding requests.

``N6_CTX`` > 0 (``asp harness sim --level unit --set N6_CTX=4096``, kernel question N6):
``n6_cycles`` only: layer 0 of the emulator at that context, the last 64 rows decoded
sparse after a boundary at ``N6_CTX - 64`` (as the attention study's captures), rows with
16, 32, 48 and 64 tail tokens, both KV heads (one call each), tier table ``N6_ALLOC`` (0
u4lv, 1 t84lv16, 2 u8; ``DENSE = 1``: the dense baseline), on the card's memory model
(``OperandMemory``): report_traffic of each call, so the record's ``cycles_per_elem`` is
cycles a frame."""

import collections
import dataclasses
import os
import pickle
from pathlib import Path

import cocotb
import numpy as np
from config import PARAMS

import dk_frames as F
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
from attn_k import BEAT, G_BYTE, golden
from op_spa import frame_check, frame_requests
from spa_ref import frame as sf

BB = P["BEAT_BYTES"]
D, G_MAX, T = PARAMS["D"], PARAMS["G_MAX"], PARAMS["T"]
PRM = sf.FrameParams(t=T, d=D)
N6_CTX = int(PARAMS["N6_CTX"])
TAIL_SM = bool(int(PARAMS["NC_TAIL_SM"]))
DENSE = int(PARAMS["DENSE"])
KERNEL_BYTES = 1 << 31  # contract C10: operand entry 1 = {0, 2^31}
SLOT = 1 << 16  # bytes between two images of one port in the function tests


def bench_test(n6: bool = False):
    return cocotb.test(skip=(N6_CTX > 0) != n6)


class Reqs:
    def __init__(self):
        self.log = []

    def drive(self, env):
        pass

    def sample(self, env):
        d = env.dut
        if int(d.req_valid.value) and int(d.req_ready.value):
            self.log.append((int(d.req_addr.value), int(d.req_beats.value)))


@dataclasses.dataclass
class Frame:
    """One input row (tagged, as d_qkv sends it), its image's bytes and where they sit."""

    row: bytes  # the stream bytes (descriptor bases tagged and offset)
    plain: bytes  # the same frame with bases relative to its image (for the golden)
    image: bytes  # the bytes the golden reads
    served: bytes  # the bytes the memory serves (image, or the planted tail bytes)
    base: int  # absolute address of the image: port << 28 | offset


def place(desc, q, img_bytes, port, off, served=None, patch=None):
    """A frame over an image at ``port << 28 | off``: the descriptor's bases tagged and
    offset (C10: absolute bases), ``patch`` {byte offset: value} applied to both rows."""
    base = (port << F.TAG_LSB) | off
    moved = dataclasses.replace(desc, **{b: getattr(desc, b) + base for b in F.BASES})
    rows = []
    for d in (moved, desc):
        r = bytearray(sf.pack_frame(d, q))
        for k, v in (patch or {}).items():
            r[k] = v
        rows.append(bytes(r))
    return Frame(rows[0], rows[1], img_bytes, served or img_bytes, base)


def expect(frames, dense):
    """The golden output frames and request multiset of a call."""
    words, reqs = [], collections.Counter()
    for f in frames:
        words.append(golden(np.frombuffer(f.plain, dtype=np.uint8)[None],
                            np.frombuffer(f.image, dtype=np.uint8), DENSE=dense)[0].tobytes())
        if frame_check(f.plain, len(f.image), bool(dense)) is not None:
            continue
        d, q = sf.parse_frame(f.plain, D)
        d = dataclasses.replace(d, dense=d.dense or bool(dense))
        res = sf.attend_frame(d, q, f.image, PRM)
        reqs.update(frame_requests(d, res.selected, f.base))
    return words, reqs


def image_dict(frames):
    out = {}
    for f in frames:
        raw = f.served + bytes(-len(f.served) % BB)
        out.update({f.base + i: raw[i:i + BB] for i in range(0, len(raw), BB)})
    return out


def split_frames(env):
    out, cur = [], b""
    for w, last in zip(env.out, env.out_lasts, strict=True):
        cur += w
        if last:
            out.append(cur)
            cur = b""
    assert not cur, "output ends inside a frame"
    return out


async def run_call(dut, name, frames, *, seed=0, dense=0, memory=None, p_in=0.6, p_out=0.5,
                   check_reqs=True, max_cycles=20_000_000):
    reqs = Reqs()
    memory = memory or FixedMemory(image_dict(frames), BB, latency=(1, 40), p_req=0.7,
                                   p_rsp=0.7, seed=seed)
    env = OperatorUnitEnv(dut, seed, memory=memory, p_in=p_in, p_out=p_out, out_bytes=BB,
                          hooks=[reqs])
    mon = env.attach_monitors()
    beats = []
    for f in frames:
        beats += feed.frames(f.row, len(f.row), BB)
    env.source = StreamSource([int.from_bytes(b, "little") for b, _ in beats],
                              [last for _, last in beats])
    cycles = await env.call(len(frames), dense, [0, 0, 0, 0], [0, KERNEL_BYTES, 0, 0],
                            max_cycles=max_cycles)
    want, wreq = expect(frames, dense)
    got = split_frames(env)
    assert len(got) == len(want), f"{name}: {len(got)} output frames for {len(want)} frames"
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        if g != w:
            ga, wa = np.frombuffer(g, "<i8"), np.frombuffer(w, "<i8")
            n = min(len(ga), len(wa))
            idx = np.nonzero(ga[:n] != wa[:n])[0]
            raise AssertionError(f"{name}: frame {i}: {len(g)} bytes for {len(w)}; words "
                                 f"differ at {idx[:4].tolist()}")
    if check_reqs:
        assert collections.Counter(reqs.log) == wreq, f"{name}: requests differ from golden"
    mon.check()
    dut._log.info(f"{name}: {len(frames)} frames, {cycles} cycles, {len(reqs.log)} requests")
    return env, cycles


# ── frames of the emulator ──────────────────────────────────────────────────────────────


def tail_calls(seed=1, n_tokens=48, per_call=6):
    """The emulator's records in all-tail images, ``per_call`` frames a call, both ports."""
    recs = F.emulator_frames(seed, n_tokens)
    picked = recs[3::5]  # positions, layers and heads spread over the prefill
    calls, cur, slots = [], [], collections.Counter()
    for r in picked:
        img = F.image_tail(r.hist, prm=PRM)
        served = F.kernel_tail_bytes(img, r.hist, signmag=TAIL_SM)  # the kernel's own bytes
        desc, _ = F.frame_row(img, r.pos, ((4, 4, 0),), r.q, r.kappa)
        cur.append(place(desc, r.q, img.data, r.head, slots[r.head] * SLOT, served))
        slots[r.head] += 1
        if len(cur) == per_call:
            calls.append(cur)
            cur, slots = [], collections.Counter()
    return calls + ([cur] if cur else [])


def cache_path(name):
    from agentsparse import study

    d = study.build_root(Path(__file__).resolve().parents[2]) / "frames"
    d.mkdir(parents=True, exist_ok=True)
    return d / name


def layer0(seed, n_tokens, rows):
    """layer0_history, cached under the study's build directory (a 16k-token run takes
    about a minute)."""
    p = cache_path(f"layer0_s{seed}_n{n_tokens}_{'-'.join(map(str, rows))}.pkl")
    if p.exists():
        return pickle.loads(p.read_bytes())
    out = F.layer0_history(seed, n_tokens, rows)
    p.write_bytes(pickle.dumps(out))
    return out


def paged_frames(n_ctx, alloc, rows_back=(48, 32, 16, 0), seed=2, extras=False):
    """Frames of the last 64 rows after a boundary at ``n_ctx - 64``: per KV head a list."""
    boundary = n_ctx - 64
    rows = [n_ctx - 1 - b for b in rows_back]
    words, got = layer0(seed, n_ctx, rows)
    per_head = []
    for j in range(words.shape[1]):
        img = F.image_paged(words[:, j], boundary, levels=alloc != "u8", prm=PRM)
        fr = []
        for k, pos in enumerate(rows):
            q, kappa = got[pos][j]
            desc, _ = F.frame_row(img, pos, F.budget_tiers(pos, boundary, alloc), q, kappa)
            fr.append(place(desc, q, img.data, j, 0))
            if extras and k == 1:
                fr += extra_frames(img, desc, q, j)
        per_head.append(fr)
    return per_head


def extra_frames(img, desc, q, port):
    """Refused frames and frames op_spa answers with nothing, over the same image."""
    off = {nm: o for nm, _, o in sf.DESC_FIELDS}
    out = [place(desc, q, img.data, port, 0, patch={off["kf"]: 0xFD}),  # kf = -3 < KF_MIN
           place(desc, q, img.data, port, 0, patch={sf.TIER_OFFSET: 3}),  # kb = 3: no width
           place(desc, q, img.data, port, 0, patch={G_BYTE: 0})]  # g = 0: the filler
    q5 = np.concatenate([q, q[:1]])
    d5 = dataclasses.replace(desc, g=G_MAX + 1)
    out.append(place(d5, q5, img.data, port, 0))  # g > G_MAX: 17 G_MAX zero beats
    one = place(desc, q, img.data, port, 0)
    out.append(dataclasses.replace(one, row=one.row[:BEAT], plain=one.plain[:BEAT]))
    dense = dataclasses.replace(desc, dense=True)
    out.append(place(dense, q, img.data, port, 0))
    return out


@bench_test()
async def emulator_tail_frames(dut):
    await start(dut, IDLE)
    for i, frames in enumerate(tail_calls()):
        await run_call(dut, f"tail call {i}", frames, seed=i)


@bench_test()
async def emulator_paged_frames(dut):
    await start(dut, IDLE)
    for i, alloc in enumerate(("u4lv", "t84lv16", "u8")):
        h0, h1 = paged_frames(1200, alloc, extras=True)
        frames = [f for pair in zip(h0, h1, strict=False) for f in pair] + h0[len(h1):]
        await run_call(dut, f"paged {alloc}", frames, seed=10 + i, p_in=0.4, p_out=0.3)


@bench_test()
async def loop_latency(dut):
    await start(dut, IDLE)
    h0, h1 = paged_frames(1200, "u4lv")
    frames = h0 + h1
    metrics = {}
    for lat in (86, 160, 240):
        mem = FixedMemory(image_dict(frames), BB, latency=lat, seed=lat)
        _, cycles = await run_call(dut, f"latency {lat}", frames, seed=lat, memory=mem,
                                   p_in=1.0, p_out=1.0)
        metrics[f"cycles_lat{lat}"] = (cycles, "cycles")
        dut._log.info(f"loop latency {lat}: {cycles} cycles, {cycles / len(frames):.0f} a frame")
    from agentsparse.flow.tb import report

    report(**metrics)


@bench_test(n6=True)
async def n6_cycles(dut):
    """Cycles a frame at N6_CTX tokens on the card's memory model (kernel question N6)."""
    await start(dut, IDLE)
    alloc = ("u4lv", "t84lv16", "u8")[int(PARAMS["N6_ALLOC"])]
    for j, frames in enumerate(paged_frames(N6_CTX, alloc)):
        mem = OperandMemory([(frames[0].base, image_dict(frames[:1]))],
                            n_ids=1 << P["TAG_W"], seed=j)
        env, cycles = await run_call(dut, f"n6 {N6_CTX} {alloc} head {j} dense {DENSE}",
                                     frames, seed=j, dense=DENSE, memory=mem, p_in=1.0,
                                     p_out=1.0)
        report_traffic(env, cycles, elems=len(frames))
        dut._log.info(f"N6 {N6_CTX} {alloc} dense={DENSE} head {j}: {cycles} cycles, "
                      f"{cycles / len(frames):.0f} a frame")


# ── the kernel's error path: the engine's plan in dk_graph ──────────────────────────────


def graph_module():
    """decode-kernel's ``dk_graph`` (vendored, pinned): the kernel graph as a frame-count
    model, whose ``_Sim.engine`` is the attention engine's plan."""
    F._kernel_path()
    import dk_graph

    return dk_graph


@bench_test()
async def graph_plan(dut):
    """The attention engine's plan in decode-kernel's ``dk_graph`` (``_Sim.engine``):
    exactly one output frame per input frame. A ``STUB`` input (one word with ``last``)
    gives a one-word output frame and no request. A frame the unit refuses (``den0``) gives
    a whole frame, every query's ``den`` 0. A frame whose responses are zero-valued beats
    (``attn_rmux``'s answer to a refused request, a ``ZERO`` frame) is consumed, and the call
    still ends with one ``done``. The other frames are bit-exact. Kinds come from dk_graph's
    own names; the frames are the emulator's."""
    G = graph_module()
    await start(dut, IDLE)
    h0, h1 = paged_frames(1200, "u4lv")
    off = {nm: o for nm, _, o in sf.DESC_FIELDS}
    stub_row = bytes(BEAT)  # d_qkv's stub: one zero word with last
    good = [h0[0], h1[1], h0[2], h1[3]]
    refused = place(*sf.parse_frame(good[0].plain, D), good[0].image, 0, 0,
                    patch={off["kf"]: 0xFD})
    # a frame over its own copy of the image, served as zeros: every response it gets is
    # zero-valued beats of the requested count
    z = good[1]
    zbase = (1 << F.TAG_LSB) | (8 * SLOT)
    zdesc, zq = sf.parse_frame(z.plain, D)
    zero = place(zdesc, zq, z.image, 1, 8 * SLOT, served=bytes(len(z.image)))
    assert zero.base == zbase
    plan = [(G.DATA, good[0]), (G.STUB, None), ("den0", refused), (G.STUB, None),
            (G.ZERO, zero), (G.STUB, None), (G.DATA, good[2]), (G.DATA, good[3])]
    frames = []
    for kind, f in plan:
        if kind == G.STUB:
            frames.append(Frame(stub_row, stub_row, good[0].image, good[0].image, good[0].base))
        else:
            frames.append(f)
    mem = FixedMemory(image_dict(frames), BB, latency=(1, 30), p_req=0.7, p_rsp=0.7, seed=5)
    reqs = Reqs()
    env = OperatorUnitEnv(dut, 5, memory=mem, p_in=0.7, p_out=0.6, out_bytes=BB, hooks=[reqs])
    mon = env.attach_monitors()
    beats = []
    for f in frames:
        beats += feed.frames(f.row, len(f.row), BB)
    env.source = StreamSource([int.from_bytes(b, "little") for b, _ in beats],
                              [last for _, last in beats])
    await env.call(len(frames), 0, [0, 0, 0, 0], [0, KERNEL_BYTES, 0, 0])
    got = split_frames(env)
    want, wreq = expect([f for (k, _), f in zip(plan, frames, strict=True) if k != G.ZERO], 0)
    assert len(got) == len(plan), f"{len(got)} output frames for {len(plan)} input frames"
    wi = iter(want)
    for i, ((kind, _), g) in enumerate(zip(plan, got, strict=True)):
        if kind == G.STUB:
            assert g == bytes(BEAT), f"frame {i}: a stub input must give one zero word"
            next(wi)
        elif kind == G.ZERO:
            assert len(g) == 17 * G_MAX * BEAT, f"frame {i}: {len(g)} bytes"
        elif kind == "den0":
            w = next(wi)
            assert g == w and not any(np.frombuffer(g, "<i8")), f"frame {i}: not den = 0"
        else:
            assert g == next(wi), f"frame {i}: differs from attend_frame"
    # no request for a stub; the refused frame reads nothing; the zero frame the trace of
    # what it was served (its selection is made on zero centroids)
    zd, zq2 = sf.parse_frame(zero.plain, D)
    zres = sf.attend_frame(zd, zq2, zero.served, PRM)
    wreq.update(frame_requests(zd, zres.selected, zero.base))
    assert collections.Counter(reqs.log) == wreq, "requests differ from the plan"
    mon.check()
    dut._log.info(f"graph plan: {len(plan)} frames, {len(reqs.log)} requests")


@bench_test()
async def kernel_reference_frames(dut):
    """The unit on the decode kernel's own frames against the kernel's own reference:
    decode-kernel's DkEmulatorUnit (pinned; manifest system_toyD_unit.toml) runs a prefill of
    48 tokens; each attend call gives the frame d_qkv sends (the packer's descriptor
    template with the step's n_tail, kappa and g, port tag in bits 30:28) and the
    emulator's (acc, den). The memory serves the kernel packer's own K/V port buffers
    (dk_pack.kv_ports) at the tagged addresses. Every
    output frame must equal the emulator's out_words, under random stalls; calls of both
    ports and both layers, back to back without reset."""
    await start(dut, IDLE)
    frames, ports = F.kernel_unit_calls(3, 48)
    picked = frames[1::3]  # a third of the rows, every layer, head and position class
    image = {}
    for j, buf in ports.items():
        raw = buf + bytes(-len(buf) % BB)
        image.update({(j << F.TAG_LSB) + i: raw[i:i + BB] for i in range(0, len(raw), BB)})
    for c in range(0, len(picked), 8):
        call = picked[c:c + 8]
        mem = FixedMemory(image, BB, latency=(1, 40), p_req=0.7, p_rsp=0.7, seed=c)
        env = OperatorUnitEnv(dut, c, memory=mem, p_in=0.6, p_out=0.5, out_bytes=BB)
        mon = env.attach_monitors()
        beats = []
        for f in call:
            beats += feed.frames(f["row"], len(f["row"]), BB)
        env.source = StreamSource([int.from_bytes(b, "little") for b, _ in beats],
                                  [last for _, last in beats])
        await env.call(len(call), 0, [0, 0, 0, 0], [0, KERNEL_BYTES, 0, 0])
        got = split_frames(env)
        assert len(got) == len(call), f"call {c}: {len(got)} frames"
        for f, g in zip(call, got, strict=True):
            assert g == f["want"], (f"layer {f['layer']} head {f['head']} pos {f['pos']} "
                                    "differs from the kernel's DkEmulatorUnit")
        mon.check()
    dut._log.info(f"kernel reference: {len(picked)} frames")


@bench_test()
async def ends_on_owed_filler(dut):
    """A call whose last frames op_spa answers with nothing (stubs, g = 0), with the output
    stream nearly stopped: op_spa's done comes while the filler frames are still owed, and
    the call's done must wait for them (a review: the mutant done = pend_q)."""
    await start(dut, IDLE)
    h0, _ = paged_frames(1200, "u4lv")
    stub = Frame(bytes(BEAT), bytes(BEAT), h0[0].image, h0[0].image, h0[0].base)
    g0 = place(*sf.parse_frame(h0[1].plain, D), h0[1].image, 0, 0, patch={G_BYTE: 0})
    for k, frames in enumerate(([h0[0], stub, stub], [h0[2], g0, stub, g0], [stub, stub])):
        env, _ = await run_call(dut, f"ends on filler {k}", frames, seed=70 + k, p_in=1.0,
                                p_out=0.03)
        assert env.out_lasts and env.out_lasts[-1], "the last filler frame did not leave"
