"""Golden model of ``rtl/mp_index_gather.sv``, the open example unit of the memory-path
harness.

The host writes a list of block indices into the side table (one index per word). The unit
fetches block ``i`` from ``cfg_base + i * BLOCK * BEAT_BYTES`` for every index in list order
and forwards the beats in that order; a block is ``BLOCK = 2**cfg_user[3:0]`` beats. With
``cfg_user[4]`` set, an index that follows its predecessor (``i == prev + 1``) joins the
predecessor's request while the request stays within ``MAX_BURST`` beats and does not
reach a page start. ``cfg_len`` is the number of indices.
"""

from __future__ import annotations

import random
from typing import Any

from .job import Job, pad_out
from .passthrough import image_for

LOG2_BLOCK_BITS = 4  # cfg_user[3:0]
COALESCE_BIT = 4  # cfg_user[4]


def cfg_user(block_beats: int, coalesce: bool) -> int:
    log2b = block_beats.bit_length() - 1
    if block_beats != 1 << log2b:
        raise ValueError("block_beats must be a power of two")
    return log2b | (int(coalesce) << COALESCE_BIT)


def runs(indices: list[int], block_beats: int, coalesce: bool, p: dict[str, Any]
         ) -> list[tuple[int, int]]:
    """(first index, blocks) of every request, in issue order."""
    if block_beats > p["MAX_BURST"]:
        raise ValueError("a block must fit in one request")
    out: list[tuple[int, int]] = []
    for idx in indices:
        if out:
            first, blocks = out[-1]
            joins = (
                coalesce
                and idx == first + blocks
                and (blocks + 1) * block_beats <= p["MAX_BURST"]
                and (idx * block_beats) % p["PAGE_BEATS"] != 0
            )
            if joins:
                out[-1] = (first, blocks + 1)
                continue
        out.append((idx, 1))
    return out


def requests(indices: list[int], block_beats: int, coalesce: bool, p: dict[str, Any],
             base: int = 0) -> list[tuple[int, int]]:
    """(byte address, beats) of every request, in issue order."""
    step = block_beats * p["BEAT_BYTES"]
    return [(base + first * step, blocks * block_beats)
            for first, blocks in runs(indices, block_beats, coalesce, p)]


def output(image: bytes, indices: list[int], block_beats: int, p: dict[str, Any]) -> bytes:
    """The output stream: the indexed blocks, in list order, unchanged."""
    step = block_beats * p["BEAT_BYTES"]
    return b"".join(image[i * step:(i + 1) * step] for i in indices)


def prefetch(indices: list[int], block_beats: int, p: dict[str, Any], base: int = 0
             ) -> list[tuple[bool, int, int]]:
    """What the prefetch stage hands on, in list order: (page start, byte address, index)
    per index; page start is true when the block begins a page."""
    step = block_beats * p["BEAT_BYTES"]
    return [((i * block_beats) % p["PAGE_BEATS"] == 0, base + i * step, i) for i in indices]


PREFETCH_FIRST_READ = 1  # cycles from start to the first side-table read
PREFETCH_LATENCY = 4  # table read, capture, offset + low address half, high half into FIFO


def prefetch_head_cycles(n: int) -> list[int]:
    """Timing of ``rtl/mp_index_prefetch.sv`` with an always-ready consumer: the cycle
    (counted from the start cycle = 0) in which entry k is first at the FIFO head. Entries
    then follow one per cycle (the FIFO keeps room for every word in flight)."""
    first = PREFETCH_FIRST_READ + PREFETCH_LATENCY
    return [first + k for k in range(n)]


def run(image: bytes, indices: list[int], block_beats: int, coalesce: bool,
        p: dict[str, Any], base: int = 0) -> tuple[list[tuple[int, int]], bytes]:
    """The unit's whole behaviour for one job: (requests in issue order, output stream)."""
    return (requests(indices, block_beats, coalesce, p, base),
            output(image, indices, block_beats, p))


def make_indices(pattern: str, n: int, seed: int = 0, stride: int = 2, start: int = 0,
                 span: int | None = None) -> list[int]:
    """Index lists: ``contiguous`` (start, start+1, ...), ``strided`` (start + k*stride),
    ``scattered`` (``n`` distinct indices drawn from ``span`` blocks, default ``4 n``, in
    seeded random order), ``runs`` (seeded random runs of 1..8 adjacent indices)."""
    rng = random.Random(seed)
    if pattern == "contiguous":
        return list(range(start, start + n))
    if pattern == "strided":
        return [start + k * stride for k in range(n)]
    if pattern == "scattered":
        return rng.sample(range(span or 4 * n), n)
    if pattern == "runs":
        out: list[int] = []
        nxt = start
        while len(out) < n:
            length = rng.randint(1, 8)
            out += list(range(nxt, nxt + length))
            nxt += length + rng.randint(1, 8)
        return out[:n]
    raise ValueError(f"unknown index pattern {pattern!r}")


def job(point: dict[str, Any], p: dict[str, Any]) -> Job:
    """Point knobs: ``pattern`` (see :func:`make_indices`, default scattered), ``n``
    (indices, default 1024), ``block_beats`` (default 4), ``coalesce`` (default true),
    ``stride``, ``span``, ``seed``; or ``indices`` (an explicit list)."""
    block = int(point.get("block_beats", 4))
    coalesce = bool(point.get("coalesce", True))
    seed = int(point.get("seed", 0))
    pattern = point.get("pattern", "scattered")
    if "indices" in point:
        indices = [int(i) for i in point["indices"]]
        pattern = "list"
    else:
        indices = make_indices(pattern, int(point.get("n", 1024)), seed,
                               int(point.get("stride", 2)), int(point.get("start", 0)),
                               point.get("span"))
    blocks = max(indices, default=-1) + 1
    image = image_for(blocks * block, p, seed + 1)
    knobs = {"pattern": pattern, "n": len(indices), "block_beats": block,
             "coalesce": coalesce, "seed": seed}
    if pattern == "strided":
        knobs["stride"] = int(point.get("stride", 2))
    return Job(
        unit="mp_index_gather",
        image=image,
        cfg_len=len(indices),
        cfg_user=cfg_user(block, coalesce),
        expected=pad_out(output(image, indices, block, p), p),
        table=indices,
        requests=requests(indices, block, coalesce, p),
        point=knobs,
    )
