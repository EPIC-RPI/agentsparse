"""Several KV images in one resident region (``units.spa_frame.KVImage``, from either
writer): the images of the layers of one KV head, or of several heads, each at its own
4 KiB aligned offset, so one engine call can run the frames of all of them (every
descriptor base is a 32-bit offset from the operand's base, so an image placed at an
offset is addressed by adding that offset to its bases).

``pack = pack_kv_images({key: image, ...}, capacity=CHANNEL_BYTES)`` lays the images out in
key order; ``pack.data`` is the region, ``pack.offsets[key]`` where each starts. The bytes
at ``offsets[key]`` are the single image's bytes, unchanged (``check_packed``).
``pack.member(key)`` is that image as a ``KVImage`` *of the packed region*: the same index,
its region bases moved by the offset and ``data`` the whole region, so the golden reads it
as it reads a single image: ``member.descriptor(...)`` carries the offset in every base,
``attend_frame(member.descriptor(...), q, member)`` is the frame of the single image, and
``read_kv_image(member)`` returns the single image's tokens.

Capacity: the region of one engine call lives in one HBM pseudo-channel (256 MiB on the
U280, ``CHANNEL_BYTES``), and every base must fit the descriptor's 32 bits. A pack larger
than ``capacity`` raises :class:`CapacityError`; ``plan_groups`` splits keys, in order,
into consecutive groups that each fit (the fallback: one call per group of layers).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import spa_frame as sf

CHANNEL_BYTES = 256 << 20  #: one U280 HBM pseudo-channel
DESC_LIMIT = 1 << 32  #: descriptor bases are u32 offsets from the region's base


class CapacityError(ValueError):
    """The images do not fit the region (one channel, or the descriptor's 32 bits)."""


def layout(sizes: Iterable[tuple[Hashable, int]], align: int = sf.REGION_ALIGN
           ) -> tuple[dict[Hashable, int], int]:
    """``[(key, nbytes), ...]`` in order -> ``(offsets, end)``: each image starts on
    ``align`` after the one before; ``end`` is the last image's last byte + 1. The one
    layout of a region (``pack_kv_images`` and the engine's ``FrameEngine.placement``)."""
    offsets: dict[Hashable, int] = {}
    end = 0
    for key, n in sizes:
        offsets[key] = sf._up(end, align)
        end = offsets[key] + int(n)
    return offsets, end


def packed_size(nbytes: Iterable[int], align: int = sf.REGION_ALIGN) -> int:
    """Bytes of a region holding images of these sizes in order, each on ``align``."""
    return layout(enumerate(nbytes), align)[1]


def plan_groups(sizes: Sequence[tuple[Hashable, int]], capacity: int = CHANNEL_BYTES,
                align: int = sf.REGION_ALIGN) -> list[list[Hashable]]:
    """``[(key, nbytes), ...]`` in order -> consecutive groups of keys whose packed region
    fits ``capacity`` (greedy: each group as long as it fits). One image above
    ``capacity`` raises."""
    groups: list[list[Hashable]] = []
    cur: list[Hashable] = []
    end = 0
    for key, n in sizes:
        if int(n) > capacity:
            raise CapacityError(f"image {key!r}: {int(n)} bytes, more than the region's "
                                f"{capacity}")
        nxt = sf._up(end, align) + int(n)
        if cur and nxt > capacity:
            groups.append(cur)
            cur, nxt = [], int(n)
        cur.append(key)
        end = nxt
    if cur:
        groups.append(cur)
    return groups


@dataclass
class PackedImage:
    """One region holding several KV images (module docstring)."""

    data: bytes
    offsets: dict[Hashable, int]
    images: dict[Hashable, sf.KVImage]
    capacity: int

    @property
    def nbytes(self) -> int:
        return len(self.data)

    def member(self, key: Hashable) -> sf.KVImage:
        """Image ``key`` as a ``KVImage`` of the whole region (bases moved by its
        offset)."""
        img, off = self.images[key], self.offsets[key]
        regions = {nm: (b + off, n, st) for nm, (b, n, st) in img.regions.items()}
        return dataclasses.replace(img, data=self.data, regions=regions)

    def descriptor(self, key: Hashable, pos: int, tiers: Sequence[Sequence[int]],
                   kappa_q: int, kf: int, g: int, dense: bool = False) -> sf.FrameDesc:
        """The descriptor of image ``key``'s frame at ``pos``, bases in the region."""
        return self.member(key).descriptor(pos, tiers, kappa_q, kf, g, dense)

    def array(self) -> np.ndarray:
        return np.frombuffer(self.data, dtype=np.uint8)


def pack_kv_images(images: Mapping[Hashable, sf.KVImage], capacity: int = CHANNEL_BYTES,
                   align: int = sf.REGION_ALIGN, order: Sequence[Hashable] | None = None
                   ) -> PackedImage:
    """The images in one region (in ``order``, default the keys sorted), each on ``align``
    (4 KiB: the image's own regions are 4 KiB aligned from its start). Raises
    :class:`CapacityError` above ``capacity`` or the descriptor's 32 bits."""
    keys = list(order) if order is not None else sorted(images)
    if set(keys) != set(images) or len(keys) != len(images):
        raise ValueError("order names every image once")
    if align % sf.REGION_ALIGN:
        raise ValueError(f"align is a multiple of {sf.REGION_ALIGN}")
    params = {(i.params, i.levels, i.repr) for i in images.values()}
    if len(params) > 1:
        raise ValueError("images made for different parameters")
    offsets, total = layout(((k, len(images[k].data)) for k in keys), align)
    if total > min(capacity, DESC_LIMIT):
        raise CapacityError(f"{len(keys)} images need {total} bytes, more than the "
                            f"region's {min(capacity, DESC_LIMIT)} (plan_groups splits them)")
    buf = np.zeros(total, dtype=np.uint8)
    for k in keys:
        b = images[k].data
        buf[offsets[k]:offsets[k] + len(b)] = np.frombuffer(b, dtype=np.uint8)
    return PackedImage(buf.tobytes(), offsets, {k: images[k] for k in keys}, int(capacity))


def check_packed(pack: PackedImage) -> list[str]:
    """Why the region is not every image byte for byte at its offset (empty: it is)."""
    bad = []
    for k, img in pack.images.items():
        o = pack.offsets[k]
        if o % sf.REGION_ALIGN:
            bad.append(f"{k!r}: offset {o} not 4 KiB aligned")
        if pack.data[o:o + len(img.data)] != img.data:
            bad.append(f"{k!r}: the bytes at {o} are not the image's")
    return bad


def read_packed(pack: PackedImage) -> dict[Hashable, dict[str, np.ndarray]]:
    """``read_kv_image`` of every member, read from the region."""
    return {k: sf.read_kv_image(pack.member(k)) for k in pack.images}


def shift_desc(desc: sf.FrameDesc, off: int) -> sf.FrameDesc:
    """``desc`` with every base moved by ``off`` (an image placed at ``off``)."""
    return dataclasses.replace(
        desc, cent_base=desc.cent_base + off, hdr_base=desc.hdr_base + off,
        key_base=desc.key_base + off, val_base=desc.val_base + off,
        sink_base=desc.sink_base + off, tail_base=desc.tail_base + off)


def describe(pack: PackedImage) -> dict[str, Any]:
    return {"images": len(pack.images), "bytes": pack.nbytes, "capacity": pack.capacity,
            "offsets": {str(k): o for k, o in pack.offsets.items()}}


__all__ = ["CHANNEL_BYTES", "DESC_LIMIT", "CapacityError", "PackedImage", "check_packed",
           "describe", "layout", "pack_kv_images", "packed_size", "plan_groups", "read_packed",
           "shift_desc"]
