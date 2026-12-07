"""Golden model of ``rtl/st_passthrough.sv``, the stream harness's baseline: every input word
leaves unchanged, re-cut from ``IN_W`` to ``OUT_W`` bits (``model/words.py::recut``: a
frame that ends inside a packed output word zero-fills it)."""

from __future__ import annotations

from typing import Any

from .job import StreamJob, input_frame
from .words import recut


def run(words: list[int], p: dict[str, Any], cfg_user: int = 0) -> list[int]:
    """The output frame for one input frame (``cfg_user`` is not used)."""
    return recut(words, p["IN_W"], p["OUT_W"])


def latency(n: int, p: dict[str, Any]) -> int:
    """First input handshake to first output handshake of an ``n``-word frame at full rate
    into a sink: one cycle for the skid register; packing ``K`` words into one waits for
    the first ``K`` (or the whole frame if shorter), registers the result and passes it
    through a 2-word FIFO."""
    k = p["OUT_W"] // p["IN_W"]
    return 1 + (min(k, n) + 1 if k > 1 else 0)


def cycles(n: int, p: dict[str, Any]) -> int:
    """Busy cycles of an ``n``-word frame at full rate into a sink: the longer of the two
    sides (input words, or output words when serialising), one cycle for the skid register
    and two more when packing (the packed word's register and the FIFO)."""
    n_out = len(recut([0] * n, p["IN_W"], p["OUT_W"]))
    return max(n, n_out) + 1 + 2 * (p["OUT_W"] > p["IN_W"])


def job(point: dict[str, Any], p: dict[str, Any]) -> StreamJob:
    """The harness job: knobs ``n`` (default 4096) and ``seed``, or a ``capture``."""
    frame, workload = input_frame(point, p)
    knobs = {k: v for k, v in point.items() if k in ("n", "seed", "capture", "role", "limit")}
    if "capture" not in knobs:
        knobs = {"n": len(frame), "seed": int(point.get("seed", 0))}
    return StreamJob(unit="st_passthrough", words=frame, cfg_user=0,
                     expected=run(frame, p), point=knobs, workload=workload)
