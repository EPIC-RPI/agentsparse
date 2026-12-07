"""units.spa_image_torch: the torch image writer gives the NumPy reference's bytes
(``spa_frame.write_kv_image``) on random images of every format option, refuses what the
reference refuses, and the image it writes is the one attend_frame reads."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from tmi_studies.units import spa_core as sc
from tmi_studies.units import spa_frame as sf
from tmi_studies.units.spa_image_torch import write_kv_image_torch

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def random_head(rng, s, bnd, t, d, sink=True, sv_max=65535):
    """A random KV head: int8 keys and values, value scales, clustered packed pages
    holding every token before ``bnd`` once (the sink page first when ``sink``)."""
    k = rng.integers(-127, 128, (s, d))
    v = rng.integers(-127, 128, (s, d))
    if rng.random() < 0.3:  # a channel constant within pages: r = 0 in the levels
        k[:, 0] = 5
    sv = rng.integers(1, sv_max + 1, s)
    rest = np.arange(t if sink else 0, bnd)
    rng.shuffle(rest)
    pages = rest.reshape(-1, t)
    if sink:
        pages = np.concatenate([np.arange(t)[None], pages])
    cent = rng.integers(-127, 128, (len(pages), d))
    return k, v, sv, pages, cent


def both(k, v, sv, pages, cent, dev, **kw):
    ref = sf.write_kv_image(k, v, sv, pages, cent, **kw)
    got = write_kv_image_torch(*(torch.as_tensor(a, device=dev) for a in (k, v, sv, pages,
                                                                            cent)), **kw)
    return ref, got


def same(ref: sf.KVImage, got: sf.KVImage) -> None:
    assert got.data == ref.data
    assert got.regions == ref.regions
    assert np.array_equal(got.pages, ref.pages) and got.pages.dtype == ref.pages.dtype
    assert got.pos_first == ref.pos_first
    for nm in ("boundary", "tokens", "sink", "levels", "repr", "params"):
        assert getattr(got, nm) == getattr(ref, nm), nm


@pytest.mark.parametrize("dev", DEVICES)
def test_random_images_are_the_reference_bytes(dev) -> None:
    rng = np.random.default_rng(3)
    for trial in range(48):
        t, d = ((16, 128), (16, 32), (4, 8), (2, 4))[trial % 4]
        sink = bool(trial % 3)
        nseg = int(rng.integers(1, 5))
        bnd = t * int(rng.integers(1 if sink else 0, 6)) * nseg
        if sink:
            bnd = max(bnd, t)
        s = bnd + int(rng.integers(0, 3 * t + 2))
        k, v, sv, pages, cent = random_head(rng, s, bnd, t, d, sink)
        kw = dict(boundary=bnd, sink=sink, levels=bool(trial % 2),
                  repr=sc.REPRS[(trial // 2) % 2], params=sf.FrameParams(t=t, d=d))
        ref, got = both(k, v, sv, pages, cent, dev, **kw)
        same(ref, got)


@pytest.mark.parametrize("dev", DEVICES)
def test_a_long_head_and_extremes(dev) -> None:
    """A long-context head (the study's shape) with the int8 and scale extremes."""
    rng = np.random.default_rng(11)
    k, v, sv, pages, cent = random_head(rng, 4096 + 37, 4096, 16, 128)
    k[:16] = 127
    k[16:32] = -127
    v[-1] = -127
    sv[:3] = (1, 65535, 256)
    ref, got = both(k, v, sv, pages, cent, dev, boundary=4096)
    same(ref, got)
    # and it is the image attend_frame reads
    q = rng.integers(-127, 128, (4, 128))
    desc = got.descriptor(got.tokens - 1, ((4, 4, 16),), 3000, 10, 4)
    a, b = sf.attend_frame(desc, q, ref), sf.attend_frame(desc, q, got)
    assert np.array_equal(a.acc, b.acc) and np.array_equal(a.den, b.den)


def test_refuses_what_the_reference_refuses() -> None:
    rng = np.random.default_rng(0)
    prm = sf.FrameParams(t=16, d=8)
    k, v, sv, pages, cent = random_head(rng, 80, 64, 16, 8)
    bad = [
        dict(pages=pages[1:], cent=cent[1:]),  # a token missing from the pages
        dict(pages=pages[::-1].copy()),  # the sink page out of order
        dict(k=np.where(k == k.max(), 128, k)),  # not symmetric int8
        dict(sv=np.where(sv == sv.max(), 0, sv)),  # a scale of 0
    ]
    for case in bad:
        a = {**dict(k=k, v=v, sv=sv, pages=pages, cent=cent), **case}
        args = (a["k"], a["v"], a["sv"], a["pages"], a["cent"])
        with pytest.raises(ValueError):
            sf.write_kv_image(*args, boundary=64, params=prm)
        with pytest.raises(ValueError):
            write_kv_image_torch(*(torch.as_tensor(x) for x in args), boundary=64, params=prm)
