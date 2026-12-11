"""Tests of model/attn_k.py (the adapter's golden functions) and model/dk_frames.py (frames
from the kernel emulator). The adapter's flags are checked against the attention unit's own
golden (``op_spa.frame_check``, which says when ``op_spa`` writes no words), not against a
second reading of the RTL."""

import dataclasses

import numpy as np
import pytest

import attn_k as A
import dk_frames as F
import op_spa
from config import PARAMS
from spa_ref import core, frame as sf

BEAT = A.BEAT
D, G_MAX = PARAMS["D"], PARAMS["G_MAX"]


def _rows(rng, n):
    """Input rows of every length class: one beat, two beats, a whole frame, longer; g from
    0 to 7 in the descriptor."""
    out = []
    for i in range(n):
        beats = [1, 2, 2 + 2 * G_MAX, 3, 2 + 2 * G_MAX + 3][i % 5]
        row = bytearray(rng.integers(0, 256, beats * BEAT, dtype=np.uint8).tobytes())
        if beats > 1:
            row[A.G_BYTE] = int(rng.integers(0, 8)) if i % 3 else 0
        out.append(bytes(row))
    return out


def test_g_byte_is_the_descriptor_field():
    off = {nm: o for nm, _, o in sf.DESC_FIELDS}
    assert off["g"] == A.G_BYTE == PARAMS["AK_G_BYTE"]
    assert BEAT <= A.G_BYTE < 2 * BEAT  # in the descriptor's second beat (ak_gtap's G_LSB)


def test_flags_are_op_spa_no_output():
    """A flag is 1 exactly when op_spa's golden writes no words for the frame."""
    rng = np.random.default_rng(5)
    rows = _rows(rng, 400)
    flags = A.gtap_flags(rows)
    for r, f in zip(rows, flags, strict=True):
        assert f == int(op_spa.frame_check(r, 1 << 31) == "g=0"), (len(r), r[A.G_BYTE:A.G_BYTE + 1])
    assert 0 < sum(flags) < len(flags)


def test_fill_stream_by_hand():
    """Contract section 1's example: frames A (g = 4), B (g = 0), C (one beat), D (g = 2)
    give flags 0, 1, 1, 0 and outputs A's frame, a zero beat, a zero beat, D's frame."""
    a, d = b"A" * (17 * 4 * BEAT), b"D" * (17 * 2 * BEAT)
    assert A.fill_stream([a, d], [0, 1, 1, 0]) == [a, bytes(BEAT), bytes(BEAT), d]
    with pytest.raises(ValueError):
        A.fill_stream([a, d], [0, 1])
    with pytest.raises(StopIteration):
        A.fill_stream([a], [0, 0])


def _call(g, n=3, seed=2):
    rng = np.random.default_rng(seed)
    img = op_spa.random_image(rng, 12, 20)
    descs = [op_spa.frame_desc(img, int(rng.integers(0, 21)), op_spa.TIER_SETS[i], g=max(g, 1))
             for i in range(n)]
    qs = [op_spa.random_queries(rng, max(g, 1)) for _ in range(n)]
    x = op_spa.pack_rows(descs, qs, max(g, 1))
    if g == 0:
        x = np.ascontiguousarray(x.copy())
        x[:, A.G_BYTE] = 0
    return x, np.frombuffer(img.data, dtype=np.uint8)


def test_golden_is_op_spa_where_it_answers():
    x, img = _call(4)
    assert np.array_equal(A.golden(x, img), op_spa.golden(x, img))


def test_golden_fills_g0_frames():
    x, img = _call(0)
    y = A.golden(x, img)
    assert y.shape == (3, BEAT) and not y.any()
    assert op_spa.golden(x, img).shape == (3, 0)


# ── frames from the kernel emulator ─────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def recs():
    return F.emulator_frames(1, 40)


def test_emulator_frames_shape(recs):
    assert len(recs) == 40 * 2 * 2  # positions x layers x KV heads
    r = recs[-1]
    assert (r.pos, r.layer, r.head) == (39, 1, 1)
    assert r.q.shape == (4, D) and r.hist.shape == (40, 1 + 2 * D)
    assert np.abs(r.q).max() <= 127 and r.hist[:, 0].min() >= 1


def test_layer0_history_is_the_prefill_s(recs):
    """Layer 0's history at long context, attention stubbed, equals the emulator's own
    prefill history (layer 0 does not depend on its attention output)."""
    w, got = F.layer0_history(1, 40, [39])
    for j in range(2):
        r = next(x for x in recs if (x.pos, x.layer, x.head) == (39, 0, j))
        assert np.array_equal(w[:, j], r.hist)
        assert np.array_equal(got[39][j][0], r.q) and got[39][j][1] == r.kappa


def test_tail_image_holds_the_emulator_values(recs):
    """The unit's image of the emulator's codes reads back exactly; the kernel's own tail
    bytes (dk_kv.pack_tail, K1: two's-complement values) are the unit's raw tail byte for
    byte; the pre-K1 sign-magnitude tail reads back wrong wherever a value is negative."""
    hd = D
    for r in recs[::9]:
        img = F.image_tail(r.hist)
        back = sf.read_kv_image(img)
        assert np.array_equal(back["keys"], r.hist[:, 1:1 + hd])
        assert np.array_equal(back["values"], r.hist[:, 1 + hd:])
        assert np.array_equal(back["sv16"], r.hist[:, 0])
        assert F.kernel_tail_bytes(img, r.hist) == img.data
    r = recs[-1]
    img = F.image_tail(r.hist)
    bad = dataclasses.replace(img, data=F.kernel_tail_bytes(img, r.hist, signmag=True))
    vb = sf.read_kv_image(bad)["values"]
    neg = r.hist[:, 1 + hd:] < 0
    assert neg.any() and np.array_equal(vb[~neg], r.hist[:, 1 + hd:][~neg])
    assert not np.any(vb[neg] == r.hist[:, 1 + hd:][neg])


def test_attend_frame_differs_from_p5(recs):
    """The emulator's dense attend (P5) is not the unit's arithmetic (contract 6.1 says so):
    on the emulator's own frames attend_frame differs; recorded so that a change on either
    side is noticed."""
    same = 0
    for r in recs[::7]:
        img = F.image_tail(r.hist)
        desc, _ = F.frame_row(img, r.pos, ((4, 4, 0),), r.q, r.kappa)
        res = sf.attend_frame(desc, r.q, img)
        same += np.array_equal(res.acc, r.acc_p5) and np.array_equal(res.den, r.den_p5)
    assert same == 0


def test_kappa_fixed_is_the_units(recs):
    """dk_fp.kappa_fixed (the kernel's, K1: half up) gives spa_core.kappa_fixed's pair (the
    unit's, which contract C21 names) on the emulator's kappas and on exact halves, where
    the pre-K1 half-to-even rule differed (e.g. 1 + 2^-16: the kept 16 bits even)."""
    F._kernel_path()
    import dk_fp

    for r in recs:
        assert dk_fp.kappa_fixed(r.kappa) == core.kappa_fixed(float(r.kappa))
    for frac in (0x80, 0x180, 0x7FFF80, 0x280):
        half = np.array([(127 << 23) | frac], dtype=np.uint32).view(np.float32)[0]
        assert dk_fp.kappa_fixed(half) == core.kappa_fixed(float(half)), hex(frac)


def test_budget_tiers_stay_in_the_budget():
    """A paged frame with the policy's tier counts reads no more than the Quest 8-bit read
    of 16 pages (the budget the counts are cut to)."""
    w, got = F.layer0_history(2, 1200, [1199])
    for alloc in ("u4lv", "t84lv16", "u8"):
        img = F.image_paged(w[:, 0], 1136, levels=alloc != "u8")
        tiers = F.budget_tiers(1199, 1136, alloc)
        q, kappa = got[1199][0]
        desc, _ = F.frame_row(img, 1199, tiers, q, kappa)
        res = sf.attend_frame(desc, q, img)
        page8 = core.page_bytes(16, D, 8)
        ncq = 1199 // 16 - 1
        assert res.ranked and res.bytes_read <= 2 * D * ncq + (16 + 2) * page8
        assert sum(n for *_, n in tiers) > 0


def test_tag_sets_bits_30_28():
    img = F.image_tail(np.ones((20, 1 + 2 * D), dtype=np.int64))
    desc = img.descriptor(19, ((4, 4, 0),), 40000, 20, 4)
    t = F.tag(desc, 5)
    for b in F.BASES:
        assert getattr(t, b) == getattr(desc, b) | (5 << 28)


def test_golden_is_the_kernels_reference():
    """The unit's golden (op_spa.golden: attend_frame) on the kernel's own frames and K/V
    port buffers (the packer's descriptor templates, dk_kv.pack_tail) equals decode-kernel's
    DkEmulatorUnit answer frame for frame (the port tag stripped, as kv_mem sees it)."""
    import struct

    frames, ports = F.kernel_unit_calls(3, 48)
    assert len(frames) == 48 * 2 * 2
    for f in frames:
        img = np.frombuffer(ports[f["head"]], dtype=np.uint8)
        row = bytearray(f["row"])
        for off in range(0, 24, 4):  # the six region bases
            v = struct.unpack_from("<I", row, off)[0]
            struct.pack_into("<I", row, off, v & ((1 << F.TAG_LSB) - 1))
        got = op_spa.golden(np.frombuffer(bytes(row), dtype=np.uint8)[None], img)[0]
        assert got.tobytes() == f["want"], (f["layer"], f["head"], f["pos"])
