"""Packed KV images (``units.spa_pack``): several layers' (and heads') images in one region,
byte-identical to each single image at its offset, the descriptors carrying the offsets,
the golden reading the region, and the capacity check against one 256 MiB channel."""

from __future__ import annotations

import numpy as np
import pytest
from tmi_studies.units import spa_frame as sf
from tmi_studies.units import spa_pack as pk


def head_image(rng, s: int, boundary: int, t: int = 16, d: int = 32, levels: bool = True):
    k = rng.integers(-127, 128, (s, d))
    v = rng.integers(-127, 128, (s, d))
    sv = rng.integers(1, 65536, s)
    order = np.concatenate([np.arange(t), t + rng.permutation(boundary - t)])
    pages = order.reshape(-1, t)
    cent = rng.integers(-127, 128, (len(pages), d))
    return sf.write_kv_image(k, v, sv, pages, cent, boundary=boundary, levels=levels,
                             repr="signmag", params=sf.FrameParams(t=t, d=d))


def test_layers_of_heads_in_one_region() -> None:
    rng = np.random.default_rng(4)
    imgs = {(layer, h): head_image(rng, 150 + 7 * layer, 128)
            for layer in range(3) for h in range(2)}
    pack = pk.pack_kv_images(imgs)
    assert pk.check_packed(pack) == []
    assert list(pack.offsets) == sorted(imgs)
    assert all(o % 4096 == 0 for o in pack.offsets.values())
    assert pack.nbytes == pk.packed_size(len(imgs[k].data) for k in sorted(imgs))
    back = pk.read_packed(pack)
    for key, img in imgs.items():
        one = sf.read_kv_image(img)
        assert all(np.array_equal(back[key][n], one[n]) for n in one)
        off = pack.offsets[key]
        assert pack.data[off:off + len(img.data)] == img.data
        q = rng.integers(-127, 128, (4, 32))
        for pos, tiers in ((img.boundary, [(8, 8, 2), (4, 4, 3)]),
                           (img.tokens - 1, [(4, 4, 50)])):
            d1 = img.descriptor(pos, tiers, 40000, 22, 4)
            dp = pack.descriptor(key, pos, tiers, 40000, 22, 4)
            assert dp == pk.shift_desc(d1, off)
            r1 = sf.attend_frame(d1, q, img)
            rp = sf.attend_frame(dp, q, pack.data, img.params)  # the bytes of the region
            assert np.array_equal(r1.acc, rp.acc) and np.array_equal(r1.den, rp.den)
            assert [f.addr - off for f in rp.trace] == [f.addr for f in r1.trace]
            assert [f.nbytes for f in rp.trace] == [f.nbytes for f in r1.trace]


def test_capacity_and_groups() -> None:
    rng = np.random.default_rng(2)
    imgs = {layer: head_image(rng, 140, 128) for layer in range(5)}
    size = len(imgs[0].data)
    stride = -(-size // 4096) * 4096
    cap = 2 * stride + size  # three images
    with pytest.raises(pk.CapacityError, match="plan_groups"):
        pk.pack_kv_images(imgs, capacity=cap)
    groups = pk.plan_groups([(k, len(imgs[k].data)) for k in sorted(imgs)], capacity=cap)
    assert groups == [[0, 1, 2], [3, 4]]
    for g in groups:
        p = pk.pack_kv_images({k: imgs[k] for k in g}, capacity=cap)
        assert p.nbytes <= cap and pk.check_packed(p) == []
    with pytest.raises(pk.CapacityError):
        pk.plan_groups([("big", cap + 1)], capacity=cap)
    assert pk.CHANNEL_BYTES == 256 * 2 ** 20
    # 8B at 3,700 tokens: 256 images of about 282 B a token fill one channel
    per = 282 * 3700
    assert pk.packed_size([per] * 256) <= pk.CHANNEL_BYTES < pk.packed_size([per * 1.1] * 256)


def test_mixed_parameters_are_refused() -> None:
    rng = np.random.default_rng(1)
    a = head_image(rng, 140, 128)
    b = head_image(rng, 140, 128, levels=False)
    with pytest.raises(ValueError, match="parameters"):
        pk.pack_kv_images({0: a, 1: b})
