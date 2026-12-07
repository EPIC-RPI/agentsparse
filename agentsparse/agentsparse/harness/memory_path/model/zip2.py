"""Golden model of ``rtl/mp_zip2.sv`` (with ``rtl/mp_zip_issue.sv``), the harness's
multi-stream example unit and the reference for units that read several streams.

The unit reads ``S`` regions (``S`` = 1, 2 or 4; 2 is the zip the name says) as ``S``
streams on their own tags: stream ``s`` reads ``cfg_len`` beats from ``cfg_base + s *
stride`` pages (``stride`` = ``cfg_user[31:16]``) in maximum-length sequential requests cut
at page ends, on tag ``s``. It emits the streams' beats interleaved, ``a0 b0 a1 b1 ...``
(``a0 b0 c0 d0 a1 ...`` for four), ``OUT_BEATS`` consecutive beats to an output beat, lane
0 low. ``cfg_user[1:0]`` is log2 of ``S``; ``cfg_user[15:8]`` caps each stream's beats in
flight or buffered (its credit; 0 = the gather FIFO's ``ZIP_FIFO_DEPTH``; values below
``MAX_BURST`` act as ``MAX_BURST``). Each tag's requests are in a fixed order; the order
across tags is the unit's timing (credits, turn taking) and is not part of its function.
"""

from __future__ import annotations

from typing import Any

from .job import Job
from .passthrough import image_for, requests

STREAMS = (1, 2, 4)


def max_streams(p: dict[str, Any]) -> int:
    return min(p["ZIP_MAX_STREAMS"], 1 << p["TAG_W"])


def cfg_user(streams: int, p: dict[str, Any], credit: int = 0, stride_pages: int = 0) -> int:
    if streams not in STREAMS or streams > max_streams(p):
        raise ValueError(f"streams {streams}: one of {STREAMS}, at most {max_streams(p)} "
                         f"with TAG_W={p['TAG_W']}")
    if p["OUT_BEATS"] > streams:
        raise ValueError(f"OUT_BEATS={p['OUT_BEATS']} needs at least that many streams")
    if not 0 <= credit < 1 << p["ZIP_CREDIT_W"]:
        raise ValueError(f"credit {credit} does not fit {p['ZIP_CREDIT_W']} bits")
    if not 0 <= stride_pages < 1 << p["ZIP_STRIDE_W"]:
        raise ValueError(f"stride {stride_pages} pages does not fit {p['ZIP_STRIDE_W']} bits")
    return ((streams.bit_length() - 1) | credit << p["ZIP_CREDIT_LSB"]
            | stride_pages << p["ZIP_STRIDE_LSB"])


def credit_limit(credit: int, p: dict[str, Any]) -> int:
    """Beats one stream may have requested and not yet emitted."""
    if credit == 0 or credit > p["ZIP_FIFO_DEPTH"]:
        return p["ZIP_FIFO_DEPTH"]
    return max(credit, p["MAX_BURST"])


def region_base(s: int, stride_pages: int, p: dict[str, Any], base: int = 0) -> int:
    return base + s * stride_pages * p["PAGE_BYTES"]


def issue(cfg_len: int, streams: int, stride_pages: int, p: dict[str, Any], base: int = 0
          ) -> dict[int, list[tuple[int, int]]]:
    """Per tag, the (byte address, beats) of its requests in issue order."""
    return {s: requests(cfg_len, p, region_base(s, stride_pages, p, base))
            for s in range(streams)}


def output(image: bytes, cfg_len: int, streams: int, stride_pages: int, p: dict[str, Any]
           ) -> bytes:
    """The output stream: beat k of every stream in stream order, for k = 0, 1, ..."""
    bb = p["BEAT_BYTES"]
    offs = [region_base(s, stride_pages, p) for s in range(streams)]
    return b"".join(image[o + k * bb:o + (k + 1) * bb] for k in range(cfg_len) for o in offs)


def run(image: bytes, cfg_len: int, streams: int, stride_pages: int, p: dict[str, Any],
        base: int = 0) -> tuple[dict[int, list[tuple[int, int]]], bytes]:
    """The unit's whole behaviour for one job: (per-tag requests, output stream)."""
    return (issue(cfg_len, streams, stride_pages, p, base),
            output(image, cfg_len, streams, stride_pages, p))


def job(point: dict[str, Any], p: dict[str, Any]) -> Job:
    """Point knobs: ``streams`` (default 2), ``beats`` per stream (default 4096),
    ``stride_pages`` between two regions (default: the regions back to back), ``credit``
    (default 0 = the FIFO depth), ``seed``."""
    streams = int(point.get("streams", 2))
    n = int(point.get("beats", 4096))
    region_pages = -(-n * p["BEAT_BYTES"] // p["PAGE_BYTES"])
    stride = int(point.get("stride_pages", region_pages))
    credit = int(point.get("credit", 0))
    seed = int(point.get("seed", 0))
    user = cfg_user(streams, p, credit, stride)
    span = region_base(streams - 1, stride, p) + n * p["BEAT_BYTES"]
    image = image_for(span // p["BEAT_BYTES"], p, seed + 1)
    tag_requests, expected = run(image, n, streams, stride, p)
    knobs = {"streams": streams, "beats": n, "stride_pages": stride, "credit": credit,
             "seed": seed}
    return Job(unit="mp_zip2", image=image, cfg_len=n, cfg_user=user, expected=expected,
               tag_requests=tag_requests, point=knobs)
