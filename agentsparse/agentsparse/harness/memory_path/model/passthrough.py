"""Golden model of ``rtl/mp_passthrough.sv``, the memory-path baseline unit.

The baseline reads ``cfg_len`` beats from ``cfg_base`` in maximum-length sequential
requests (never across a page) and forwards every beat unchanged. ``cfg_user`` and the
side table are unused.
"""

from __future__ import annotations

import random
from typing import Any

from .job import Job, pad_out


def requests(cfg_len: int, p: dict[str, Any], base: int = 0) -> list[tuple[int, int]]:
    """(byte address, beats) of every request, in issue order."""
    bb, page_beats = p["BEAT_BYTES"], p["PAGE_BEATS"]
    out = []
    addr, left = base, cfg_len
    while left:
        to_page = page_beats - (addr // bb) % page_beats
        beats = min(p["MAX_BURST"], left, to_page)
        out.append((addr, beats))
        addr += beats * bb
        left -= beats
    return out


def output(image: bytes, cfg_len: int, p: dict[str, Any]) -> bytes:
    """The output stream: the first ``cfg_len`` beats of the image, unchanged (packed
    ``OUT_BEATS`` to an output beat by the library's ``asp_width``: :func:`job.pad_out`)."""
    return image[: cfg_len * p["BEAT_BYTES"]]


def run(image: bytes, cfg_len: int, p: dict[str, Any], base: int = 0
        ) -> tuple[list[tuple[int, int]], bytes]:
    """The unit's whole behaviour for one job: (requests in issue order, output stream)."""
    return requests(cfg_len, p, base), output(image, cfg_len, p)


def image_for(n_beats: int, p: dict[str, Any], seed: int) -> bytes:
    """Seeded random data of ``n_beats`` beats (shared by the units' job builders)."""
    return random.Random(seed).randbytes(n_beats * p["BEAT_BYTES"])


def job(point: dict[str, Any], p: dict[str, Any]) -> Job:
    """Point knobs: ``beats`` (job length, default 8192), ``seed`` (data, default 0)."""
    n = int(point.get("beats", 8192))
    image = image_for(n, p, int(point.get("seed", 0)))
    return Job(
        unit="mp_passthrough",
        image=image,
        cfg_len=n,
        cfg_user=0,
        expected=pad_out(output(image, n, p), p),
        requests=requests(n, p),
        point={"beats": n, "seed": int(point.get("seed", 0))},
    )
