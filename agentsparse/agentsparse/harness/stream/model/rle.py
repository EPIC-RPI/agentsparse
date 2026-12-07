"""Golden model of ``rtl/st_rle.sv``, the stream harness's reference unit: a run-length
encoder. Consecutive equal input words collapse into one output word ``{count, value}``:
``value`` in the low ``IN_W`` bits, the run length (1..``2**(OUT_W-IN_W) - 1``) above it. A
run at the maximum length is closed and the next equal word starts a new one."""

from __future__ import annotations

import random
from typing import Any

from .job import StreamJob, input_frame


def count_bits(p: dict[str, Any]) -> int:
    cw = p["OUT_W"] - p["IN_W"]
    if cw < 1:
        raise ValueError(f"st_rle needs OUT_W > IN_W (count field = OUT_W - IN_W bits); "
                         f"have IN_W={p['IN_W']}, OUT_W={p['OUT_W']}")
    return cw


def run(words: list[int], p: dict[str, Any], cfg_user: int = 0) -> list[int]:
    """The encoded frame for one input frame (``cfg_user`` is not used)."""
    cw = count_bits(p)
    most = (1 << cw) - 1
    out: list[int] = []
    val, cnt = None, 0
    for w in words:
        if val is not None and (w != val or cnt == most):
            out.append(cnt << p["IN_W"] | val)
            val, cnt = None, 0
        if val is None:
            val, cnt = w, 1
        else:
            cnt += 1
    if val is not None:
        out.append(cnt << p["IN_W"] | val)
    return out


def runs_frame(n: int, mean_run: float, width: int, seed: int) -> list[int]:
    """``n`` words in runs of geometric length (mean ``mean_run``), each run a new value."""
    rng = random.Random(seed)
    stop = 1.0 / max(mean_run, 1.0)
    out: list[int] = []
    val = rng.getrandbits(width)
    while len(out) < n:
        out.append(val)
        if rng.random() < stop:
            nxt = rng.getrandbits(width)
            val = nxt if nxt != val else val ^ 1
    return out


def job(point: dict[str, Any], p: dict[str, Any]) -> StreamJob:
    """The harness job: knobs ``n`` (default 4096), ``mean_run`` (default 4) and ``seed``,
    or a ``capture`` (its words as they come)."""
    if point.get("capture"):
        frame, workload = input_frame(point, p)
        knobs = {k: v for k, v in point.items() if k in ("capture", "role", "limit")}
    else:
        n, mean = int(point.get("n", 4096)), float(point.get("mean_run", 4))
        seed = int(point.get("seed", 0))
        frame, workload = runs_frame(n, mean, p["IN_W"], seed), None
        knobs = {"n": n, "mean_run": mean, "seed": seed}
    return StreamJob(unit="st_rle", words=frame, cfg_user=0, expected=run(frame, p),
                     point=knobs, workload=workload)
