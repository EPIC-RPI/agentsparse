"""``units.spa_golden_torch`` (the fused frame on plain tensors) against the reference
``units.spa_frame.attend_frame`` from the KV image, bit for bit: dense and sparse tiers,
ranked and unranked, levels and sink on and off, both value representations, the int8
extremes, ``kf`` either side of 8, per-frame tier counts, and the clamp of -128."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from tmi_studies.units import spa_core as sc
from tmi_studies.units import spa_frame as sf
from tmi_studies.units.spa_golden_torch import FrameHeads, attend_frames_torch

DEVS = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def random_heads(rng, h: int, s: int, boundary: int, t: int, d: int, sink: bool = True,
                 extreme: bool = False):
    lo, hi = (-127, 128)
    if extreme:  # mostly the ends of the range: the widest scores and level spans
        k = rng.choice([-127, 127, 0, -126, 126], (h, s, d))
        v = rng.choice([-127, 127, -1, 1], (h, s, d))
        sv = rng.choice([1, 65535], (h, s))
    else:
        k = rng.integers(lo, hi, (h, s, d))
        v = rng.integers(lo, hi, (h, s, d))
        sv = rng.integers(1, 65536, (h, s))
    pages, cents = [], []
    for _ in range(h):
        order = np.arange(boundary)
        if sink:
            order = np.concatenate([order[:t], rng.permutation(order[t:])])
        else:
            order = rng.permutation(order)
        pages.append(order.reshape(-1, t))
        c = rng.integers(lo, hi, (boundary // t, d))
        if extreme:
            c = rng.choice([-127, 127], c.shape)
        cents.append(c)
    return k, v, sv, np.stack(pages), np.stack(cents)


def reference(k, v, sv, pages, cent, frames, *, boundary, sink, levels, repr_, prm):
    out = []
    imgs = [sf.write_kv_image(k[i], v[i], sv[i], pages[i], cent[i], boundary=boundary,
                              sink=sink, levels=levels, repr=repr_, params=prm)
            for i in range(k.shape[0])]
    for hd, pos, tiers, kq, kf, q, dense in frames:
        img = imgs[hd]
        out.append(sf.attend_frame(img.descriptor(pos, tiers, kq, kf, q.shape[0], dense=dense),
                                   q, img))
    return out


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("trial", range(12))
def test_plain_tensor_frames_are_attend_frame(dev, trial) -> None:
    rng = np.random.default_rng(100 + trial)
    t, d, g, h = 16, 32, 4, 3
    prm = sf.FrameParams(t=t, d=d)
    sink, levels = bool(trial % 4), bool(trial % 3)
    rp = sc.REPRS[trial % 2]
    extreme = trial in (5, 10)
    nseg = int(rng.integers(1, 5))
    bnd = 64 * nseg
    s = bnd + int(rng.integers(1, 70))
    k, v, sv, pages, cent = random_heads(rng, h, s, bnd, t, d, sink, extreme)
    nc = bnd // t - (1 if sink else 0)
    bits = [(8, 8), (int(rng.choice(sc.BITS)), int(rng.choice(sc.BITS))), (2, 4)]
    frames = []
    for i in range(10):
        n_t = int(rng.integers(1, len(bits) + 1))
        tiers = [(*bits[j], int(rng.integers(0, nc + 1))) for j in range(n_t)]
        if i == 0:
            tiers = [(8, 8, nc + 3)]  # unranked: the first tier holds every candidate
        if i == 1:
            tiers = [(4, 4, 0), (2, 2, 5)]  # ranked, the first tier empty
        kq, kf = sc.kappa_fixed(float(rng.uniform(1e-4, 4e-2)))
        if i == 2:
            kq, kf = 65535, 5  # kf below 8: a left shift
        q = (rng.choice([-127, 127], (g, d)) if extreme
             else rng.integers(-127, 128, (g, d)))
        frames.append((int(rng.integers(h)), int(rng.integers(bnd, s)), tiers, kq, kf, q,
                       i == 3))
    ref = reference(k, v, sv, pages, cent, frames, boundary=bnd, sink=sink, levels=levels,
                    repr_=rp, prm=prm)
    heads = FrameHeads(torch.as_tensor(k), torch.as_tensor(v), sv, pages, cent, boundary=bnd,
                       sink=sink, levels=levels, repr=rp, params=prm, device=dev)
    # every frame alone (its own tier table), then all frames with per-frame counts
    for fr, r in zip(frames, ref, strict=True):
        hd, pos, tiers, kq, kf, q, dense = fr
        o = heads.attend(q[None], head=hd, pos=pos, kappa_q=kq, kf=kf, tiers=tiers,
                         dense=dense)
        assert np.array_equal(o.acc[0].cpu().numpy(), r.acc), (trial, fr[:5])
        assert np.array_equal(o.den[0].cpu().numpy(), r.den)
        assert int(o.bytes_read[0]) == r.bytes_read and bool(o.ranked[0]) == r.ranked
        sel = [(p, int(o.selected[0, p])) for p in range(heads.n_pages)
               if int(o.selected[0, p])]
        assert sel == [(p, kb) for p, kb, _ in r.selected]
    # a batch: one bits list (padded to three tiers) with per-frame counts
    cnt = np.zeros((len(frames), 3), dtype=np.int64)
    bl = [(8, 8), (4, 4), (2, 2)]
    batch = []
    for i, (hd, pos, _tiers, kq, kf, q, dense) in enumerate(frames):
        cnt[i] = rng.integers(0, nc + 1, 3)
        batch.append((hd, pos, [(*bl[j], int(cnt[i, j])) for j in range(3)], kq, kf, q, dense))
    ref = reference(k, v, sv, pages, cent, batch, boundary=bnd, sink=sink, levels=levels,
                    repr_=rp, prm=prm)
    o = heads.attend(np.stack([b[5] for b in batch]), head=[b[0] for b in batch],
                     pos=[b[1] for b in batch], kappa_q=[b[3] for b in batch],
                     kf=[b[4] for b in batch], tiers=[(*x, 0) for x in bl], counts=cnt,
                     dense=[b[6] for b in batch])
    for i, r in enumerate(ref):
        assert np.array_equal(o.acc[i].cpu().numpy(), r.acc), (trial, i)
        assert np.array_equal(o.den[i].cpu().numpy(), r.den)
        assert int(o.bytes_read[i]) == r.bytes_read


@pytest.mark.parametrize("dev", DEVS)
def test_study_size_frames(dev) -> None:
    """D = 128, G = 4, T = 16, page-local levels, signmag, the 4-bit budget tiers: a frame
    the size the engine runs."""
    rng = np.random.default_rng(3)
    t, d, g, h, bnd, s = 16, 128, 4, 2, 640, 700
    prm = sf.FrameParams(t=t, d=d)
    k, v, sv, pages, cent = random_heads(rng, h, s, bnd, t, d)
    frames = [(hd, pos, [(4, 4, n)], 40000 + pos, 23, rng.integers(-127, 128, (g, d)), False)
              for hd in range(h) for pos, n in ((bnd, 7), (s - 1, 30), (660, 39))]
    ref = reference(k, v, sv, pages, cent, frames, boundary=bnd, sink=True, levels=True,
                    repr_="signmag", prm=prm)
    o = attend_frames_torch(np.stack([f[5] for f in frames]), k, v, sv, pages, cent,
                            boundary=bnd, pos=[f[1] for f in frames],
                            head=[f[0] for f in frames], kappa_q=[f[3] for f in frames],
                            kf=23, tiers=[(4, 4, 0)], counts=[[f[2][0][2]] for f in frames],
                            params=prm, device=dev)
    for i, r in enumerate(ref):
        assert np.array_equal(o.acc[i].cpu().numpy(), r.acc)
        assert np.array_equal(o.den[i].cpu().numpy(), r.den)


def test_the_clamp_of_minus_128() -> None:
    """-128 is refused by default (as ``write_kv_image`` and ``attend_frame`` refuse it);
    with ``clamp=True`` it reads as -127: ``attend_frame`` of the clamped tensors."""
    rng = np.random.default_rng(11)
    t, d, g, bnd, s = 16, 32, 4, 128, 150
    prm = sf.FrameParams(t=t, d=d)
    k, v, sv, pages, cent = random_heads(rng, 1, s, bnd, t, d)
    k[0, :40:3, ::5] = -128
    v[0, 130:, :4] = -128
    cent[0, 2, :] = -128
    q = rng.integers(-128, 128, (g, d))
    q[0, :3] = -128
    with pytest.raises(ValueError, match="-128"):
        FrameHeads(k, v, sv, pages, cent, boundary=bnd, params=prm)
    heads = FrameHeads(k, v, sv, pages, cent, boundary=bnd, params=prm, clamp=True)
    n_in = int((k == -128).sum() + (v == -128).sum() + (cent == -128).sum())
    assert heads.clamped == n_in
    tiers = [(8, 8, 1), (4, 4, 3)]
    o = heads.attend(q[None], head=0, pos=s - 1, kappa_q=50000, kf=22, tiers=tiers)
    assert o.clamped == 3
    kc, vc, cc, qc = (np.maximum(a, -127) for a in (k, v, cent, q))
    (r,) = reference(kc, vc, sv, pages, cc, [(0, s - 1, tiers, 50000, 22, qc, False)],
                     boundary=bnd, sink=True, levels=True, repr_="signmag", prm=prm)
    assert np.array_equal(o.acc[0].numpy(), r.acc) and np.array_equal(o.den[0].numpy(), r.den)
    with pytest.raises(ValueError, match="int8"):
        FrameHeads(k - 1, v, sv, pages, cent, boundary=bnd, params=prm, clamp=True)


def test_bad_inputs_are_refused() -> None:
    rng = np.random.default_rng(0)
    k, v, sv, pages, cent = random_heads(rng, 1, 80, 64, 16, 8)
    prm = sf.FrameParams(t=16, d=8)
    with pytest.raises(ValueError, match="pages"):
        FrameHeads(k, v, sv, pages[:, 1:], cent[:, 1:], boundary=64, params=prm)
    heads = FrameHeads(k, v, sv, pages, cent, boundary=64, params=prm)
    q = np.zeros((1, 4, 8), dtype=np.int64)
    with pytest.raises(ValueError, match="tail"):
        heads.attend(q, head=0, pos=63, kappa_q=1, kf=8, tiers=[(4, 4, 1)])
    with pytest.raises(ValueError, match="bits"):
        heads.attend(q, head=0, pos=70, kappa_q=1, kf=8, tiers=[(3, 4, 1)])
    with pytest.raises(ValueError, match="head"):
        heads.attend(q, head=1, pos=70, kappa_q=1, kf=8, tiers=[(4, 4, 1)])


def test_the_golden_is_its_own_module() -> None:
    """The plain-tensor golden reads no image and imports no policy."""
    from pathlib import Path

    import tmi_studies.units.spa_golden_torch as m

    src = Path(m.__file__).read_text()
    assert "scaled_page" not in src.split('"""', 2)[2]
    assert "write_kv_image(" not in src.split('"""', 2)[2]
