"""Golden model of ``rtl/mp_dup.sv``, the harness's expanding example unit.

The unit reads ``cfg_len`` beats from ``cfg_base`` in maximum-length sequential requests
(as the pass-through) and emits every beat twice: the stream ``x0 x0 x1 x1 ...``,
``OUT_BEATS`` beats to an output beat (lane 0 low; a partial last output beat is
zero-filled). At ``OUT_BEATS = 1`` it produces two output beats per beat read, so the
consumer caps its port efficiency at 0.5; at ``OUT_BEATS = 2`` one output beat ``{x, x}``
per beat read, and the port is the limit again.
"""

from __future__ import annotations

from typing import Any

from . import passthrough
from .job import Job, pad_out


def output(image: bytes, cfg_len: int, p: dict[str, Any]) -> bytes:
    """Every one of the first ``cfg_len`` beats twice, packed into output beats."""
    bb = p["BEAT_BYTES"]
    return pad_out(b"".join(image[k * bb:(k + 1) * bb] * 2 for k in range(cfg_len)), p)


def run(image: bytes, cfg_len: int, p: dict[str, Any], base: int = 0
        ) -> tuple[list[tuple[int, int]], bytes]:
    """The unit's whole behaviour for one job: (requests in issue order, output stream)."""
    return passthrough.requests(cfg_len, p, base), output(image, cfg_len, p)


def job(point: dict[str, Any], p: dict[str, Any]) -> Job:
    """Point knobs: ``beats`` read (default 8192), ``seed``."""
    n, seed = int(point.get("beats", 8192)), int(point.get("seed", 0))
    image = passthrough.image_for(n, p, seed)
    reqs, expected = run(image, n, p)
    return Job(unit="mp_dup", image=image, cfg_len=n, cfg_user=0, expected=expected,
               requests=reqs, point={"beats": n, "seed": seed})


def same_information_baseline(job: Job, p: dict[str, Any]) -> Job:
    """A custom baseline (``[harness] baseline_job = "...::same_information_baseline"``):
    without the unit the consumer reads the ``cfg_len`` beats themselves and repeats them
    on its side, so the reference is a pass-through of the beats read, not of the doubled
    output volume. Same delivered information, half the bytes of the default baseline."""
    return passthrough.job({"beats": job.cfg_len, "seed": int(job.point.get("seed", 0))}, p)
