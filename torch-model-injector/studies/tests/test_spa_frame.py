"""units.spa_frame: the fused-frame golden, the KV image and the frame words, by hand and
against the per-token golden functions."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from tmi_studies.units import spa_core as sc
from tmi_studies.units import spa_frame as sf

TINY = sf.FrameParams(t=2, d=4)


def tiny_image(levels: bool = True) -> sf.KVImage:
    """Seven tokens of D = 4, pages of T = 2: the sink page (tokens 0, 1), clustered pages
    1 (tokens 3, 2) and 2 (tokens 4, 5), the boundary at 6, the tail token 6."""
    k = np.zeros((7, 4), dtype=np.int64)
    k[:, 0] = [2, 0, 1, 3, -4, 6, 1]
    v = np.array([[8, 0, 0, 0], [0, 8, 0, 0], [1, 2, 3, 4], [10, 20, 30, 40],
                  [100, -5, 0, 64], [-127, 10, 63, 1], [0, 0, 0, 16]])
    sv = np.array([1, 1, 1, 2, 1, 1, 1])
    pages = np.array([[0, 1], [3, 2], [4, 5]])
    cent = np.array([[0, 0, 0, 0], [10, 0, 0, 0], [-3, 0, 0, 0]])
    return sf.write_kv_image(k, v, sv, pages, cent, boundary=6, sink=True, levels=levels,
                             repr="signmag", params=TINY)


def test_the_golden_imports_no_torch() -> None:
    # a plain import (the package __init__s are lazy), with torch made unimportable
    code = ("import sys; sys.modules['torch'] = None; sys.path[:0] = ['.', 'studies']\n"
            "from tmi_studies.units import spa_core, spa_frame\n"
            "print(spa_frame.BEAT)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         check=True, cwd=__file__.rsplit("/studies/tests/", 1)[0])
    assert out.stdout.strip() == "32"


def test_one_frame_by_hand() -> None:
    img = tiny_image()
    # y = s << 8 (kappa_q 1, kf 0): the base-2 logit is the integer score itself, so
    # e = 2^16 >> (m - s); the query reads channel 0 only
    desc = img.descriptor(6, ((8, 8, 1), (2, 2, 1)), kappa_q=1, kf=0, g=1)
    r = sf.attend_frame(desc, [[1, 0, 0, 0]], img.data, TINY)
    # R1: page 1 scores 10, page 2 scores -3: page 1 at 8 bits, page 2 at 2 bits
    assert r.ranked and r.scores.tolist() == [10, -3]
    assert r.selected == [(1, 8, 8), (2, 2, 2)]
    # sink (s 2, 0): m 2, e 65536, 16384      acc [524288, 131072, 0, 0], den 81920
    # page 1 (s 3, 1): m 3, shift 1, sv 2 on token 3
    #   acc [262144, 65536, 0, 0] + 131072 [10, 20, 30, 40] + 16384 [1, 2, 3, 4]
    # page 2 at 2 bits: lo -4, hi 6, r 10; codes 0 and 255 -> L 31, 223 -> keys -3, 5;
    #   values sign-magnitude at 2 bits: sign (m & 64 | 31)
    #   s -3, 5: m 5, shift 2; e 256, 65536; v' [95, -31, 31, 95], [-95, 31, 31, 31]
    # tail (s 1): e 65536 >> 4 = 4096, value [0, 0, 0, 16]
    assert r.acc.tolist() == [[-5804288, 2703616, 3034880, 3448576]]
    assert r.den.tolist() == [100608]
    # every fetch by hand: T 2, D 4 -> plane 2 B, page planes 8 B, header 12 B (stride
    # 32), raw page 20 B (stride 32); regions at 0, 4096, 8192, 12288, 16384
    assert [(f.purpose, f.addr, f.nbytes, f.page) for f in r.trace] == [
        ("cent", 4, 8, 1), ("sink", 16384, 20, 0),
        ("hdr", 4128, 12, 1), ("key", 8200, 8, 1), ("val", 12296, 8, 1),
        ("hdr", 4160, 12, 2), ("key", 8208, 2, 2), ("val", 12304, 2, 2),
        ("tail", 16416, 20, 1)]
    assert r.bytes_read == 92 and len(img.data) == 16384 + 64


def test_unranked_and_dense_frames() -> None:
    img = tiny_image()
    # two candidates fit the first tier: no centroid read, both at its bits
    r = sf.attend_frame(img.descriptor(6, ((4, 2, 2),), 1, 0, 1), [[1, 0, 0, 0]], img)
    assert not r.ranked and r.selected == [(1, 4, 2), (2, 4, 2)]
    assert "cent" not in r.bytes_by()
    d = sf.attend_frame(img.descriptor(6, ((2, 2, 1),), 1, 0, 1, dense=True),
                        [[1, 0, 0, 0]], img)
    assert d.selected == [(1, 8, 8), (2, 8, 8)] and not d.ranked
    # without levels the header is the 2 T bytes of scales
    nl = tiny_image(levels=False)
    r2 = sf.attend_frame(nl.descriptor(6, ((8, 8, 2),), 1, 0, 1), [[1, 0, 0, 0]], nl)
    assert [f.nbytes for f in r2.trace if f.purpose == "hdr"] == [4, 4]
    assert np.array_equal(r2.acc, d.acc) and np.array_equal(r2.den, d.den)


def test_planes_by_hand() -> None:
    codes = np.zeros((2, 4), dtype=np.int64)
    codes[0, 0] = 0b11100100  # planes 3, 2, 1, 0
    codes[1, 3] = 0b01000000  # token 1 channel 3: plane 0 = 1
    pl = sf._planes(codes)
    # plane j: token-major, channel e at bits 2 (e % 4) of byte e // 4 of the token
    assert [list(p) for p in pl] == [[3, 64], [2, 0], [1, 0], [0, 0]]
    assert np.array_equal(sf._unplanes(b"".join(pl), 4, 2, 4), codes)
    assert np.array_equal(sf._unplanes(b"".join(pl), 1, 2, 4), codes & 0xC0)


def test_layout_at_the_study_size() -> None:
    p = sf.FrameParams()
    assert (p.plane, p.page_planes, p.hdr_bytes(True), p.hdr_bytes(False)) == (512, 2048, 288,
                                                                               32)
    assert (p.hdr_stride, p.raw_page, p.raw_stride, p.out_bytes()) == (288, 4128, 4128,
                                                                       33 * 32)
    # a selected page read at b bits costs what the policy prices it at (levels: 2 D more)
    for b in sc.BITS:
        assert p.hdr_bytes(True) + 2 * (b // 2) * p.plane == sc.page_bytes(16, 128, b) + 256
    assert p.raw_page == sc.page_bytes(16, 128, 8)


def test_words_round_trip() -> None:
    rng = np.random.default_rng(3)
    q = rng.integers(-127, 128, (4, 128))
    desc = sf.FrameDesc(cent_base=0, hdr_base=4096, key_base=1 << 20, val_base=2 << 20,
                        sink_base=3 << 20, tail_base=(3 << 20) + 4128, page_first=1,
                        n_cand=1018, n_tail=64, kappa_q=40000, kf=-3, g=4,
                        tiers=((8, 8, 3), (4, 2, 40)), levels=True, repr="signmag")
    w = sf.pack_frame(desc, q)
    assert len(w) == 64 + 512 and w[52:64] == bytes(12)
    d2, q2 = sf.parse_frame(w, 128)
    assert d2 == desc and np.array_equal(q2, q)
    acc = rng.integers(-(1 << 62), 1 << 62, (4, 128))
    den = rng.integers(0, 1 << 40, 4)
    o = sf.out_words(acc, den, sf.FrameParams())
    assert len(o) == 4 * 1056
    a2, d3 = sf.parse_out(o, 4, sf.FrameParams())
    assert np.array_equal(a2, acc) and np.array_equal(d3, den)
    with pytest.raises(ValueError):
        sf.pack_frame(sf.FrameDesc(**{**desc.__dict__, "tiers": ((3, 8, 1),)}), q)


def test_requests_cut_at_bursts_and_4k() -> None:
    tr = [sf.Fetch(4000, 1300, "key", 0), sf.Fetch(8192, 512, "val", 0)]
    assert sf.requests(tr) == [(4000, 96, "key"), (4096, 512, "key"), (4608, 512, "key"),
                               (5120, 180, "key"), (8192, 512, "val")]


def random_head(rng, s: int, boundary: int, t: int, d: int, sink: bool = True):
    k = rng.integers(-127, 128, (s, d))
    v = rng.integers(-127, 128, (s, d))
    sv = rng.integers(1, 65536, s)
    order = np.arange(boundary)
    if sink:
        order = np.concatenate([order[:t], rng.permutation(order[t:])])
    else:
        order = rng.permutation(order)
    pages = order.reshape(-1, t)
    cent = rng.integers(-127, 128, (len(pages), d))
    if sink:
        cent[0] = 0
    return k, v, sv, pages, cent


@pytest.mark.parametrize("levels", [True, False])
@pytest.mark.parametrize("repr_", sc.REPRS)
def test_image_round_trip(levels, repr_) -> None:
    rng = np.random.default_rng(1)
    t, d = 16, 64
    k, v, sv, pages, cent = random_head(rng, 200, 128, t, d)
    img = sf.write_kv_image(k, v, sv, pages, cent, boundary=128, levels=levels, repr=repr_,
                            params=sf.FrameParams(t=t, d=d))
    back = sf.read_kv_image(img)
    assert np.array_equal(back["keys"], k) and np.array_equal(back["values"], v)
    assert np.array_equal(back["sv16"], sv) and np.array_equal(back["cent"], cent)
    if levels:
        for i, tok in enumerate(pages):
            assert np.array_equal(back["lo"][i], k[tok].min(0))
            assert np.array_equal(back["hi"][i], k[tok].max(0))
    for nm, (base, length, _) in img.regions.items():
        assert base % 4096 == 0 and base + length <= len(img.data), nm
    assert img.pos_first == [0, *range(128, 200, 16)]


def test_the_frame_is_the_per_token_golden() -> None:
    """``attend_frame`` against the per-token golden functions (``truncate_levels``,
    ``truncate``, ``spa_core.attend`` online with one entry per page) on random frames."""
    from tmi_studies.units import scaled_page as sp

    rng = np.random.default_rng(7)
    t, d, g = 16, 32, 3
    prm = sf.FrameParams(t=t, d=d)
    for trial in range(40):
        nseg = int(rng.integers(1, 5))
        bnd = 64 * nseg
        s = bnd + int(rng.integers(1, 70))
        sink = bool(trial % 4)
        k, v, sv, pages, cent = random_head(rng, s, bnd, t, d, sink)
        levels = bool(trial % 3)
        rp = sc.REPRS[trial % 2]
        img = sf.write_kv_image(k, v, sv, pages, cent, boundary=bnd, sink=sink, levels=levels,
                                repr=rp, params=prm)
        pos = int(rng.integers(bnd, s))
        nc = len(pages) - img.page_first
        tiers = [(int(b), int(b2), int(rng.integers(0, nc + 1)))
                 for b, b2 in ((8, 8), (int(rng.choice(sc.BITS)), int(rng.choice(sc.BITS))))]
        if sum(n for *_, n in tiers) == 0:
            tiers[0] = (8, 8, 1)
        q = rng.integers(-127, 128, (g, d))
        kq, kf = sc.kappa_fixed(float(rng.uniform(1e-4, 2e-2)))
        r = sf.attend_frame(img.descriptor(pos, tiers, kq, kf, g), q, img)
        # the same frame from per-token functions
        ncnd = np.arange(img.page_first, len(pages))
        if nc > tiers[0][2]:
            rank = sc.rank_blocks(sc.centroid_score(q, cent[ncnd]), np.ones(nc, dtype=bool))
        else:
            rank = np.arange(nc)
        kb, vb = sf.tier_bits(rank, tiers)
        tok, kr, vr, ent = [], [], [], []
        if sink:
            tok += list(range(t))
            kr.append(k[:t])
            vr.append(v[:t])
            ent += [0] * t
        for i in np.nonzero(kb)[0]:
            tk = pages[ncnd[i]]
            kk = k[tk]
            if levels:
                kr.append(sp.truncate_levels(kk, int(kb[i]), kk.min(0), kk.max(0)))
            else:
                kr.append(sc.truncate(kk, int(kb[i]), rp))
            vr.append(sc.truncate(v[tk], int(vb[i]), rp))
            tok += list(tk)
            ent += [1 + int(i)] * t
        for j, f in enumerate(range(bnd, pos + 1, t)):
            tk = np.arange(f, min(f + t, pos + 1))
            kr.append(k[tk])
            vr.append(v[tk])
            tok += list(tk)
            ent += [10_000 + j] * len(tk)
        kk, vv = np.concatenate(kr), np.concatenate(vr)
        for gi in range(g):
            a, dn = sc.attend(q[gi] @ kk.T, sv[tok], vv, kq, kf, form="online",
                              block_of=np.array(ent))
            assert np.array_equal(r.acc[gi], a) and r.den[gi] == dn, trial


def test_bad_images_are_refused() -> None:
    rng = np.random.default_rng(0)
    k, v, sv, pages, cent = random_head(rng, 80, 64, 16, 8)
    with pytest.raises(ValueError):  # a token missing from the pages
        sf.write_kv_image(k, v, sv, pages[1:], cent[1:], boundary=64,
                          params=sf.FrameParams(t=16, d=8))
    with pytest.raises(ValueError):  # the sink page out of order
        sf.write_kv_image(k, v, sv, pages[::-1], cent, boundary=64,
                          params=sf.FrameParams(t=16, d=8))
    img = sf.write_kv_image(k, v, sv, pages, cent, boundary=64, params=sf.FrameParams(t=16, d=8))
    with pytest.raises(ValueError):  # a row before the boundary
        img.descriptor(10, ((8, 8, 1),), 1, 0, 1)
    with pytest.raises(ValueError):  # a fetch past the image
        sf.attend_frame(img.descriptor(70, ((8, 8, 1),), 1, 0, 1), np.zeros((1, 8)),
                        img.data[:100], img.params)


def test_no_pages_means_no_tokens_before_the_boundary() -> None:
    """p = 0 pages with boundary > 0 leaves tokens 0 .. boundary-1 nowhere; the writer must
    refuse it as it refuses any other token missing from the pages (before: written, and
    the reader then failed with "the image does not cover every token")."""
    from tmi_studies.units.spa_image_torch import write_kv_image_torch

    k = np.zeros((20, 4), dtype=np.int64)
    v = np.zeros((20, 4), dtype=np.int64)
    sv = np.ones(20, dtype=np.int64)
    none = np.zeros((0, 2), dtype=np.int64)
    for writer in (sf.write_kv_image, write_kv_image_torch):  # the reference, its twin
        with pytest.raises(ValueError, match="every token before the boundary"):
            writer(k, v, sv, none, np.zeros((0, 4), dtype=np.int64), boundary=16,
                   sink=False, params=TINY)
        img = writer(k, v, sv, none, np.zeros((0, 4), dtype=np.int64), boundary=0,
                     sink=False, params=TINY)  # all tail: still fine
        assert img.boundary == 0 and len(img.pos_first) == 10
