"""Tests of model/op_spa.py: the contract's phase-2 example by hand, and every module's
golden function recomposed into attend_frame on seeded frames of every shape the formats
allow (ranked and unranked, dense, empty, every bit width, G below G_MAX)."""

from __future__ import annotations

import numpy as np
import op_spa as m
import pytest
from config import PARAMS
from spa_ref import core, frame

D, T, G_MAX = PARAMS["D"], PARAMS["T"], PARAMS["G_MAX"]


def _example():
    rng = np.random.default_rng(0)
    img = m.random_image(rng, 6, 20)
    cent = np.zeros((6, D), dtype=np.int64)
    cent[1:, 0] = [7, 9, 9, -3, 7]
    raw = bytearray(img.data)
    cb = img.base("CENT")
    raw[cb:cb + cent.size] = (cent.reshape(-1) & 0xFF).astype(np.uint8).tobytes()
    img.data = bytes(raw)
    desc = m.frame_desc(img, 20, ((8, 8, 1), (4, 2, 2)), g=1)
    q = np.zeros((1, D), dtype=np.int64)
    q[0, 0] = 1
    return img, desc, q


def test_contract_example():
    img, desc, q = _example()
    r = frame.attend_frame(desc, q, img)
    assert r.scores.tolist() == [7, 9, 9, -3, 7]
    assert r.selected == [(1, 4, 2), (2, 8, 8), (3, 4, 2)]
    # by hand at both legal head widths (contract section 4, D = 64 amendment 2026-11-24):
    # centroids 5 D, raw page 2 T + 2 T D, header 2 T + 2 D, a plane T D / 4 bytes
    want = {128: ([640, 4128, 288, 1024, 512, 288, 2048, 2048, 288, 1024, 512, 4128, 4128],
                  21056),
            64: ([320, 2080, 160, 512, 256, 160, 1024, 1024, 160, 512, 256, 2080, 2080],
                 10624)}[D]
    assert [(f.purpose, f.nbytes) for f in r.trace] == list(zip(
        ["cent", "sink", "hdr", "key", "val", "hdr", "key", "val", "hdr", "key", "val",
         "tail", "tail"], want[0], strict=True))
    assert r.bytes_read == want[1]
    assert m.rank_pages(desc, r.scores) == r.selected
    assert m.frame_requests(desc, r.selected, cent_chunk=0) == [
        (a, n // 32) for a, n, _ in frame.requests(r.trace)]


def test_kth_select_by_hand():
    s = [7, 9, 9, -3, 7]
    assert m.kth_select(s, 1) == (9, 1)
    assert m.kth_select(s, 2) == (9, 2)
    assert m.kth_select(s, 3) == (7, 1)
    assert m.kth_select(s, 5) == (-3, 1)
    with pytest.raises(ValueError):
        m.kth_select(s, 0)


def test_deq_lane_by_hand():
    # contract amendment 2026-11-21: lo -90, hi 37, x 20 -> code 221
    assert core.level_code(np.array([20]), np.array([-90]), np.array([37]))[0] == 221
    assert [int(m.deq_lane(221, b, m.MODE_LEVELS, -90, 37)) for b in (2, 4, 6, 8)] == \
        [21, 17, 20, 20]
    assert int(m.deq_lane(0b10001010, 4, m.MODE_SIGNMAG)) == -7  # -10 at 4 bits
    assert int(m.deq_lane(0b00010100, 4, m.MODE_SIGNMAG)) == 23  # 20 at 4 bits
    assert int(m.deq_lane(0xF6, 4, m.MODE_TWOS)) == -16 + 7  # -10 at 4 bits
    assert int(m.deq_lane(0x81, 8, m.MODE_RAW)) == -127


def _frames(seed):
    """Seeded frames of every shape: (img, desc, q, dense_call)."""
    rng = np.random.default_rng(seed)
    out = []
    for i, (levels, repr_, sink) in enumerate([(True, "signmag", True),
                                               (False, "signmag", True),
                                               (False, "twos", False),
                                               (True, "twos", False)]):
        img = m.random_image(rng, 9, 37, sink=sink, levels=levels, repr_=repr_,
                             extremes=i == 3)
        for j, tiers in enumerate(m.TIER_SETS):
            g = 1 + (i + j) % G_MAX
            out.append((img, m.frame_desc(img, (7 * j) % 38, tiers, g=g), m.random_queries(
                rng, g, extremes=i == 3), False))
        out.append((img, m.frame_desc(img, 3, ((4, 4, 2),), dense=True), m.random_queries(
            rng, G_MAX), False))
        out.append((img, m.frame_desc(img, 0, ((4, 4, 2),), g=2), m.random_queries(rng, 2),
                    True))
    img = m.random_image(rng, 1, 0, sink=True)  # only the sink page: nothing to rank
    out.append((img, m.frame_desc(img, 0, ((4, 4, 2),)), m.random_queries(rng, G_MAX), False))
    img = m.random_image(rng, 0, 0, sink=False)  # an empty frame: no entry at all
    out.append((img, m.frame_desc(img, 0, ((4, 4, 2),), g=1, n_cand=0), m.random_queries(rng, 1),
                False))
    return out


@pytest.mark.parametrize("seed", [1, 2])
def test_module_goldens_recompose_attend_frame(seed):
    for img, desc, q, dense_call in _frames(seed):
        if dense_call:
            desc.dense = True
        r = frame.attend_frame(desc, q, img)
        f = m.front_fields(np.frombuffer(frame.pack_frame(desc, q), dtype=np.uint8))
        assert f["g"] == desc.g and np.array_equal(f["q"][:desc.g], q)
        if r.ranked:
            cent = np.frombuffer(img.data, dtype=np.int8)[
                desc.cent_base + desc.page_first * D:][:desc.n_cand * D].reshape(-1, D)
            sc = m.cent_scores(f["q"], cent)
            assert np.array_equal(sc, r.scores)
        else:
            sc = None
        assert m.rank_pages(desc, sc) == r.selected
        fe = m.frame_fetches(desc, r.selected, cent_chunk=0)
        assert fe == [(t.addr, t.nbytes, t.purpose) for t in r.trace]
        rt = m.route_beats(fe)
        rc = m.route_beats(m.frame_fetches(desc, r.selected))  # chunks: the same beats
        assert (rc["k"], rc["v"], len(rc["cent"])) == (rt["k"], rt["v"], len(rt["cent"]))
        assert sum(len(v) for v in rt.values()) == r.bytes_read // 32 + 1
        # the entries' tokens through spa_planes, spa_deq, spa_dot, spa_smax, spa_vacc
        entries, vals = [], []
        data = img.data
        for t in r.trace:
            blob = data[t.addr:t.addr + t.nbytes]
            if t.purpose in ("sink", "tail"):
                n = T if t.purpose == "sink" else min(T, desc.n_tail - T * (t.page - (
                    1 if desc.sink else 0)))
                kk = m.deq_lane(m.assemble_tokens(blob[32:32 + T * D], "raw"), 8, m.MODE_RAW)
                vv = m.deq_lane(m.assemble_tokens(blob[32 + T * D:], "raw"), 8, m.MODE_RAW)
                sv = np.frombuffer(blob[:32], dtype="<u2").astype(np.int64)
                entries.append((kk[:n], vv[:n], sv[:n]))
            elif t.purpose == "hdr":
                h = blob
            elif t.purpose == "key":
                kc = m.assemble_tokens(blob, "plane", t.bits // 2)
                if desc.levels:
                    lo = np.frombuffer(h[32:32 + D], dtype=np.int8).astype(np.int64)
                    hi = np.frombuffer(h[32 + D:32 + 2 * D], dtype=np.int8).astype(np.int64)
                    kk = m.deq_lane(kc, t.bits, m.MODE_LEVELS, lo, hi)
                else:
                    kk = m.deq_lane(kc, t.bits, m.MODE_SIGNMAG if desc.repr == "signmag"
                                    else m.MODE_TWOS)
            elif t.purpose == "val":
                vc = m.assemble_tokens(blob, "plane", t.bits // 2)
                vv = m.deq_lane(vc, t.bits, m.MODE_SIGNMAG if desc.repr == "signmag"
                                else m.MODE_TWOS)
                entries.append((kk, vv, np.frombuffer(h[:32], dtype="<u2").astype(np.int64)))
        qq = f["q"]
        ys = [m.token_logits(qq, kk, desc.kappa_q, desc.kf) for kk, _, _ in entries]
        for w, (_kk, vv, sv) in zip(m.smax_weights(ys), entries, strict=True):
            vals.append((w["up"], w["e"], sv, vv))
        acc, den = m.vacc_sums(vals)
        assert np.array_equal(acc[:desc.g], r.acc) and np.array_equal(den[:desc.g], r.den)
        assert m.out_beats(acc, den, desc.g) == frame.out_words(r.acc, r.den, m.PRM)


def test_golden_rows_and_dense_flag():
    rng = np.random.default_rng(5)
    img = m.random_image(rng, 7, 9)
    descs = [m.frame_desc(img, 9, t, g=3) for t in m.TIER_SETS[:3]]
    qs = [m.random_queries(rng, 3) for _ in descs]
    x = m.pack_rows(descs, qs, 3)
    kv = np.frombuffer(img.data, dtype=np.uint8)
    y = m.golden(x, kv, G=3)
    assert y.shape == (3, 3 * m.OUT_Q_BYTES)
    for row, d, q in zip(y, descs, qs, strict=True):
        r = frame.attend_frame(d, q, img)
        assert row.tobytes() == frame.out_words(r.acc, r.den, m.PRM)
    yd = m.golden(x, kv, G=3, DENSE=1)
    for row, d, q in zip(yd, descs, qs, strict=True):
        d.dense = True
        r = frame.attend_frame(d, q, img)
        assert row.tobytes() == frame.out_words(r.acc, r.den, m.PRM)


def test_workload_matches_the_signature():
    call = m.workload({"frames": 7, "seed": 3}, PARAMS)
    x, kv = call["operands"]
    assert x.dtype == np.uint8 and x.shape == (7, 64 + PARAMS["G"] * D)
    assert m.golden(x, kv, **PARAMS).shape == (7, PARAMS["G"] * m.OUT_Q_BYTES)


def test_layout_constants():
    # D = 128: one token per plane beat; D = 64: two (the amendment of 2026-11-24)
    want = {128: ((9, 129, 16, 4), 1056), 64: ((5, 65, 8, 2), 544)}[D]
    assert (m.HDR_BEATS, m.RAW_BEATS, m.PLANE_BEATS, m.TOKEN_BEATS) == want[0]
    assert m.OUT_Q_BYTES == PARAMS["OUT_Q_BYTES"] == want[1]


def test_vmul_products_by_hand():
    # 20 at 4 bits in sign-magnitude reads 23 (contract amendment); e 2, sv 3
    got = m.vmul_products([0b00010100, 0x80 | 10], 4, m.MODE_SIGNMAG, 3, [2, 0, 1, 65536])
    assert got.tolist() == [[138, -42], [0, 0], [69, -21], [65536 * 69, -65536 * 21]]


def test_level_product_is_level_values_product():
    rng = np.random.default_rng(22)
    for _ in range(50):
        lo = int(rng.integers(-127, 128))
        hi = int(rng.integers(lo, 128))
        c = np.arange(256)
        for b in (2, 4, 6, 8):
            rl = m.level_product(c, b, lo, hi)
            assert np.array_equal(lo + (2 * rl + 255) // 510, core.level_value(c, b, lo, hi, 0.5))


def test_exp_entry_by_hand():
    # LUT[i] = round(2^16 2^(-i/64)): the contract's worked example reads 64132, 62757;
    # 2^16 2^(-63/64) = 33124.98
    assert [m.exp_entry(i) for i in (0, 2, 4, 63)] == [65536, 64132, 62757, 33125]


def test_smax_units_by_hand():
    """The walkthrough's worked example (spa_smax), unit by unit: entry A of the frame
    sets the reference, entry B raises it by 3."""
    a, b = np.array([[520, 300, -100, 512]]), np.array([[1300, 900, 1290, 640]])
    assert m.entry_ref(a).tolist() == [3] and m.entry_ref(b).tolist() == [6]
    assert m.entry_ref(np.array([[-256, -257]])).tolist() == [-1]  # ceil of a negative
    ref, up = m.ref_update(None, [3])
    assert (ref.tolist(), up.tolist()) == ([3], [0])
    ref, up = m.ref_update(ref, [6])
    assert (ref.tolist(), up.tolist()) == ([6], [3])
    assert [x.tolist() for x in m.ref_update(ref, [2])] == [[6], [0]]  # a falling maximum
    assert m.token_weights(a, [3]).tolist() == [[33486, 18457, 6248, 32768]]
    assert m.token_weights(b, [6]).tolist() == [[34591, 11711, 33850, 5792]]
    assert m.token_weights(np.array([[256 * 3 - 256 * 18]]), [3]).tolist() == [[0]]
    w = m.smax_weights([a, b])
    assert [x["up"].tolist() for x in w] == [[0], [3]]
    assert w[1]["e"].tolist() == m.token_weights(b, [6]).tolist()


def test_vacc_ops_by_hand():
    """spa_vseq's schedule at R = D / VLANES rows (4 at D = 128, 2 at D = 64): a token
    without and one with a rescale, a read-out of two queries, the clear pass; an empty
    frame with g = 0 only clears."""
    r = D // PARAMS["VLANES"]
    assert r == {128: 4, 64: 2}[D]
    one = (1,) * G_MAX
    ops = m.vacc_ops([0, 1], 2)
    assert ops[:r] == [("add", c) for c in range(r)]
    assert ops[r:3 * r] == [("shift", c, one) for c in range(r)] + [("add", c) for c in range(r)]
    assert ops[3 * r:5 * r] == [("read", q, c) for q in range(2) for c in range(r)]
    assert ops[5 * r:] == [("clear", c) for c in range(r)]
    assert m.vacc_ops([], 0) == [("clear", c) for c in range(r)]
    # shifts (2, 0, 1, 0...): two one-bit passes, query 0 in both, query 2 in the first
    up = [2, 0, 1] + [0] * (G_MAX - 3)
    ops = m.vacc_ops([1], 1, [up])
    s0, s1 = (1, 0, 1) + (0,) * (G_MAX - 3), (1,) + (0,) * (G_MAX - 1)
    assert ops[:2 * r] == [("shift", c, s0) for c in range(r)] + [("shift", c, s1)
                                                                   for c in range(r)]
    assert ops[2 * r:3 * r] == [("add", c) for c in range(r)]
    # a rescale with no shift left still runs one (empty) pass; 63 and above: 63 passes
    assert m.vacc_ops([1], 0, [[0] * G_MAX])[:r] == [("shift", c, (0,) * G_MAX) for c in range(r)]
    assert len(m.vacc_ops([1], 0, [[99] * G_MAX])) == 63 * r + r + r


def _row(desc, q, **patch):
    """pack_frame's bytes with fields patched past its checks (byte offsets of DESC_FIELDS)."""
    import struct
    buf = bytearray(frame.pack_frame(desc, q))
    for name, val in patch.items():
        if name == "tier1":
            struct.pack_into("<BBH", buf, frame.TIER_OFFSET + 4, *val)
            continue
        code, off = next((c, o) for nm, c, o in frame.DESC_FIELDS if nm == name)
        struct.pack_into("<" + code, buf, off, val)
    return np.frombuffer(bytes(buf), dtype=np.uint8)


def test_frame_check_by_hand():
    """Each reason of the domain amendment (contract section 5, 2026-11-23) on one valid
    frame with one field changed; the valid frame and every seeded frame pass."""
    rng = np.random.default_rng(31)
    img = m.random_image(rng, 6, 20)
    d = m.frame_desc(img, 20, ((8, 8, 2), (4, 4, 2)), g=2)
    q = m.random_queries(rng, 2)
    n = len(img.data)
    assert m.frame_check(_row(d, q), n) is None
    for s in (1, 2):
        for im, dd, qq, dc in _frames(s):
            assert m.frame_check(frame.pack_frame(dd, qq), len(im.data), dc) is None
    full = _row(d, q)
    assert m.frame_check(_row(d, q, g=0), n) == "g=0"
    assert m.frame_check(_row(d, q, g=5), n) == "g>G_MAX"
    assert m.frame_check(full[:64 + D], n) == "short"  # g = 2 but one query's beats
    assert m.frame_check(_row(d, q, n_tiers=0), n) == "n_tiers"
    assert m.frame_check(_row(d, q, n_tiers=5), n) == "n_tiers"
    for kb, vb in ((0, 4), (4, 0), (3, 4), (10, 2), (16, 8)):
        assert m.frame_check(_row(d, q, tier1=(kb, vb, 2)), n) == "bits"
    assert m.frame_check(_row(d, q, kf=-3), n) == "kf"
    assert m.frame_check(_row(d, q, kf=-2), n) is None
    big = m.random_image(rng, PARAMS["N_CAND_MAX"] + 2, 0, sink=True)
    db = m.frame_desc(big, 0, ((8, 8, 2),), g=2)
    assert db.n_cand == PARAMS["N_CAND_MAX"] + 1
    assert m.frame_check(_row(db, q), len(big.data)) == "n_cand"
    assert m.frame_check(_row(db, q, n_cand=PARAMS["N_CAND_MAX"]), len(big.data)) is None
    assert m.frame_check(_row(db, q), len(big.data), dense_call=True) is None  # unranked
    assert m.frame_check(_row(d, q, tail_base=d.tail_base + 16), n) == "align"
    assert m.frame_check(_row(d, q, n_tail=33), n) == "image"  # a third tail page
    assert m.frame_check(_row(d, q), n - 1) == "image"
    assert m.frame_check(_row(d, q, n_cand=40), n) == "image"  # planes past the image


def test_refused_frames_are_zero_words():
    rng = np.random.default_rng(32)
    img = m.random_image(rng, 6, 20)
    d = m.frame_desc(img, 20, ((8, 8, 2), (4, 4, 2)), g=3)
    q = m.random_queries(rng, 3)
    kv = np.frombuffer(img.data, dtype=np.uint8)
    y = m.golden(_row(d, q, kf=-5)[None], kv)
    assert y.shape == (1, 3 * m.OUT_Q_BYTES) and not y.any()
    assert m.golden(_row(d, q, g=0)[None], kv).shape == (1, 0)


def test_long_tail_requests():
    """n_tail at the u16 limit: 4,096 raw tail pages, the last with 15 valid tokens
    (spa_sched's tail counter must reach 65,536 without wrapping, a review)."""
    rng = np.random.default_rng(33)
    for nt in (65520, 65521, 65535):
        img = m.random_image(rng, 1, nt, sink=True, levels=False)
        d = m.frame_desc(img, nt, ((8, 8, 1),), g=1, n_cand=0)
        q = m.random_queries(rng, 1)
        assert m.frame_check(frame.pack_frame(d, q), len(img.data)) is None
        r = frame.attend_frame(d, q, img)
        fe = m.frame_fetches(d, r.selected, cent_chunk=0)
        assert fe == [(t.addr, t.nbytes, t.purpose) for t in r.trace]
        assert sum(p == "tail" for _, _, p in fe) == -(-nt // T)
        assert m.frame_requests(d, r.selected, cent_chunk=0) == [
            (a, k // 32) for a, k, _ in frame.requests(r.trace)]


def test_query_store_by_hand():
    # two queries received, g = 1: query 1 is zeroed; the stale slots of query 3 too
    q0 = np.arange(D, dtype=np.int64) % 7 - 3
    q1 = np.full(D, -128, dtype=np.int64)
    kept = np.full((G_MAX, D), 5, dtype=np.int64)
    raw = np.concatenate([q0, q1]).astype(np.int8).tobytes()
    qq, qs = m.query_store(raw, 1, kept)
    assert np.array_equal(qq[0], q0) and not qq[1:].any()
    assert np.array_equal(qs, q0)
    qq, qs = m.query_store(raw, 2, kept)  # g = 2: both received, the slots past them kept
    assert np.array_equal(qq[1], q1) and np.array_equal(qs, q0 + q1)
    if G_MAX > 2:  # g past the queries received keeps the stale slots, as the register does
        qq, qs = m.query_store(raw, G_MAX, kept)
        assert np.array_equal(qq[2], kept[2]) and np.array_equal(qs, q0 + q1 + 5 * (G_MAX - 2))



def test_cent_fetches_by_hand():
    """Two frames in flight (the two-frame revision): the centroids in chunks cut where the
    page index is a multiple of the chunk, the same bytes as the trace's one fetch."""
    img, desc, _ = _example()  # page_first 1, 5 candidates
    cb = desc.cent_base
    assert m.cent_fetches(desc, 0) == [(cb + D, 5 * D)]
    assert m.cent_fetches(desc, 4) == [(cb + D, 3 * D), (cb + 4 * D, 2 * D)]
    assert m.cent_fetches(desc, 2) == [(cb + D, D), (cb + 2 * D, 2 * D), (cb + 4 * D, 2 * D)]
    assert m.cent_fetches(desc, 8) == [(cb + D, 5 * D)]
    with pytest.raises(ValueError):
        m.cent_fetches(desc, 3)
    r = frame.attend_frame(desc, np.zeros((1, D), dtype=np.int64), img)
    c, rest = m.frame_requests(desc, r.selected, cent_chunk=4, split=True)
    assert sum(n for _, n in c) == 5 * D // 32 and len(c) == 2
    c0, rest0 = m.frame_requests(desc, r.selected, cent_chunk=0, split=True)
    assert rest == rest0 and c0 + rest0 == m.frame_requests(desc, r.selected, cent_chunk=0)
    # D = 128: 640 bytes from offset 128, 512 + 128; D = 64: 320 bytes from offset 64, one
    assert len(c0) == {128: 2, 64: 1}[D]


def test_page_commands_by_hand():
    img, desc, q = _example()
    r = frame.attend_frame(desc, q, img)  # pages 1 (4/2), 2 (8/8), 3 (4/2); 20 tail tokens
    cmds = m.page_commands(desc, r.selected)
    assert [c[0] for c in cmds] == [1, 2, 3, 4, 2, 3, 4, 2, 3, 4, 1, 1, 5]
    # beats of a raw page, a header, two key planes, one value plane
    assert [c[2] for c in cmds[:4]] == {128: [129, 9, 32, 16], 64: [65, 5, 16, 8]}[D]
    assert [c[3] for c in cmds[1:4]] == [4, 2, 1]
    assert [c[4] for c in cmds[-3:]] == [16, 4, 16]
    fe = [f for f in m.frame_fetches(desc, r.selected) if f[2] != "cent"]
    assert [(c[1], c[2] * 32) for c in cmds[:-1]] == [(a, n) for a, n, _ in fe]


def test_merges_and_issue_pick():
    a, b = [1, 2, 3], [7, 8]
    assert m.merges([1, 7, 2, 8, 3], a, b) and m.merges([7, 8, 1, 2, 3], a, b)
    assert not m.merges([1, 8, 2, 7, 3], a, b) and not m.merges([1, 2, 3, 7], a, b)
    assert m.merges([5, 5, 5], [5, 5], [5])  # equal elements: some interleave works
    assert m.issue_pick(0, True, True, 0) == ("c", 0)
    assert m.issue_pick(0, True, True, 2) == ("p", 1)
    assert m.issue_pick(1, True, True, 2) == ("p", 2)
    assert m.issue_pick(2, True, True, 2) == ("c", 0)
    assert m.issue_pick(0, False, True, 2) == ("c", 0)
    assert m.issue_pick(2, True, False, 2) == ("p", 2)
    assert m.issue_pick(1, False, False, 2) == (None, 1)


def test_tier_bounds_by_hand():
    s = [7, 9, 9, -3, 7]  # the contract's example: tiers 1 then 2 pages
    assert m.tier_bounds(s, [1, 2]) == [(2, 9, 1), (2, 7, 1), (2, 7, 1), (2, 7, 1)]
    assert m.tier_bounds(s, [0, 5, 3]) == [(0, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0)]
    assert m.tier_bounds(s, [2, 0, 1, 9]) == [(2, 9, 2), (2, 9, 2), (2, 7, 1), (1, 0, 0)]


def test_frame_stages_two_in_flight():
    """Frame A ranked (selection 3 cycles), frame B loaded while A is in the back."""
    fs = m.FrameStages(2)
    o = fs.step(True, True, True, False, True, False)  # A enters the front, back free
    assert o["kload"] and not o["f_free"] and o["load_ok"] and o["fpar"] == 0
    o = fs.step(True, False, False, False, True, False)
    assert o["k_start"] and o["cent_wait"] and not o["k_thr"] and not o["kload"]
    o = fs.step(True, False, False, True, False, False)  # A's selection done
    assert not o["cent_wait"] and not o["k_thr"] and not o["f_free"]
    o = fs.step(True, False, False, False, False, False)
    assert o["f_free"] and o["k_thr"]
    o = fs.step(False, False, False, False, False, False)
    assert o["fpar"] == 1 and o["kpar"] == 0 and o["load_ok"] and not o["idle"]
    o = fs.step(True, True, True, False, True, False)  # B in the front, A still in the back
    assert not o["kload"] and o["k_thr"] and not o["cent_wait"] and o["fpar"] == 1
    for _ in range(3):
        o = fs.step(True, False, False, False, False, False)
    o = fs.step(True, False, False, True, False, True)  # B's selection and A's end
    assert not o["kload"] and not o["f_free"]
    o = fs.step(True, False, False, False, False, False)
    assert o["kload"] and not o["f_free"]
    o = fs.step(True, False, False, False, False, False)
    assert o["k_start"] and o["f_free"] and o["kpar"] == 1


def test_frame_stages_one_at_a_time():
    fs = m.FrameStages(1)
    fs.step(True, True, False, False, False, False)  # unranked: no selection
    o = fs.step(True, False, False, False, False, False)
    assert o["f_free"] and o["k_start"] and not o["load_ok"]
    o = fs.step(False, False, False, False, False, False)
    assert not o["load_ok"] and not o["idle"]
    o = fs.step(False, False, False, False, False, True)  # its last beat
    o = fs.step(False, False, False, False, False, False)
    assert o["load_ok"] and o["idle"]


def test_frame_stages_replay():
    ev = [(True, True, False, False, False, False), (True, False, False, False, False, False),
          (False, False, False, False, False, False)]
    out = m.frame_stages(ev, 2)
    assert [o["kload"] for o in out] == [True, False, False]
    assert [o["f_free"] for o in out] == [False, True, False]
    assert out[2]["fpar"] == 1 and out[2]["kpar"] == 0


def test_split_planes_by_hand():
    """spa_psplit (the D = 64 amendment, 2026-11-24): at D = 128 every beat unchanged; at
    D = 64 a plane beat becomes two (bytes 0..15, then 16..31, each zero-padded), indices
    2 i and 2 i + 1; header, raw and end beats unchanged. Recomposed: the split plane beats
    of a page, one token's plane per beat, give assemble_tokens' codes."""
    beat = bytes(range(32))
    beats = [(beat, m.P_META, 3, 4, 16), (beat, m.P_PLANE, 5, 2, 16), (beat, m.P_RAW, 7, 4, 9),
             (bytes(32), m.P_END, 0, 4, 16)]
    got = m.split_planes(beats)
    if D == 128:
        assert got == beats
    else:
        assert D == 64
        assert got == [beats[0], (beat[:16] + bytes(16), m.P_PLANE, 10, 2, 16),
                       (beat[16:] + bytes(16), m.P_PLANE, 11, 2, 16), beats[2], beats[3]]
    rng = np.random.default_rng(41)
    for np_ in (1, 2, 3, 4):
        body = rng.integers(0, 256, np_ * T * D // 4, dtype=np.uint8).tobytes()
        pb = [(body[32 * i:32 * i + 32], m.P_PLANE, i, np_, T) for i in range(len(body) // 32)]
        split = m.split_planes(pb)
        assert len(split) == np_ * T and [b[2] for b in split] == list(range(np_ * T))
        codes = m.assemble_tokens(body, "plane", np_)
        for t in range(T):  # token t's plane j is split beat j T + t, in its low D / 4 bytes
            planes = [np.frombuffer(split[j * T + t][0][:D // 4], dtype=np.uint8)
                      for j in range(np_)]
            lanes = [((p[:, None] >> (2 * np.arange(4))) & 3).reshape(-1) for p in planes]
            code = sum(ln.astype(np.int64) << (6 - 2 * j) for j, ln in enumerate(lanes))
            assert code.tolist() == codes[t].tolist()


def test_golden_takes_the_call_width():
    """golden at the call's D (the harness runs a --set D point in a process whose config is
    the base point's): frames at the other legal width against attend_frame directly."""
    d2 = 64 if D == 128 else 128
    p2 = m.frame_params({**PARAMS, "D": d2})
    rng = np.random.default_rng(43)
    s, n_pages = 9 * T + 21, 9
    k, v = rng.integers(-127, 128, (s, d2)), rng.integers(-127, 128, (s, d2))
    pages = np.arange(n_pages * T).reshape(n_pages, T)
    img = frame.write_kv_image(k, v, rng.integers(1, 65536, s), pages,
                               rng.integers(-127, 128, (n_pages, d2)), boundary=n_pages * T,
                               params=p2)
    rows, want = [], []
    for tiers in (((8, 8, 2), (4, 2, 3)), ((8, 8, 0),)):
        desc = img.descriptor(s - 1, tiers, 40000, 30, G_MAX)
        q = rng.integers(-127, 128, (G_MAX, d2))
        rows.append(np.frombuffer(frame.pack_frame(desc, q), dtype=np.uint8))
        r = frame.attend_frame(desc, q, img, p2)
        want.append(np.frombuffer(frame.out_words(r.acc, r.den, p2), dtype=np.uint8))
    got = m.golden(np.stack(rows), np.frombuffer(img.data, dtype=np.uint8), D=d2, G=G_MAX)
    assert got.shape == (2, G_MAX * p2.out_bytes())
    assert np.array_equal(got, np.stack(want))
