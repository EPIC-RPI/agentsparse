"""Golden model of the worked example: a streaming threshold sparsifier.

Elements whose magnitude is below a threshold are zeroed, survivors are flagged, and the
survivors are counted. One function per hardware module (rtl) or stage (hls); each
module's header names its function here, and its testbench takes every expected value
from it. This file is the definition of correct: the hardware is right exactly when it
agrees with it bit for bit.

    magnitude        hw/rtl/abs_mag.sv        hw/hls/sparsify_stages.h  magnitude()
    keep_filter      hw/rtl/keep_filter.sv
    kept_count       hw/rtl/kept_counter.sv
    sparsify_stream  hw/rtl/sparsify_unit.sv  hw/hls/sparsify_stages.h  keep_filter()
                     (hls: and hw/rtl/sparsify_hls.sv, the wrapper of the generated RTL)
    stage_timing     hw/rtl/keep_filter.sv, hw/rtl/sparsify_unit.sv (Golden-timing)
    RESET_OUTPUTS    what keep_filter and sparsify_unit show after reset
"""

from __future__ import annotations

import numpy as np
from config import PARAMS

DATA_W = PARAMS["DATA_W"]
COUNT_W = PARAMS["COUNT_W"]
DATA_MIN = -(1 << (DATA_W - 1))
DATA_MAX = (1 << (DATA_W - 1)) - 1
THRESH_MAX = (1 << PARAMS["THRESH_W"]) - 1  # a threshold is a non-negative magnitude

# Outputs after reset: no element held, the count at zero, and the output register's data
# and keep bits at zero too (a defined value, so a netlist and the RTL agree from reset).
RESET_OUTPUTS = {"out_valid": 0, "out_data": 0, "out_keep": 0}
RESET_COUNT = 0


def _check_elements(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64)
    if x.size and (x.min() < DATA_MIN or x.max() > DATA_MAX):
        raise ValueError(f"elements must fit the signed {DATA_W}-bit range")
    return x


def magnitude(x: np.ndarray) -> np.ndarray:
    """|x| for signed DATA_W-bit elements. The result needs DATA_W + 1 bits (MAG_W):
    |DATA_MIN| = DATA_MAX + 1 does not fit in DATA_W bits."""
    return np.abs(_check_elements(x))


def keep_filter(x: np.ndarray, threshold: int) -> tuple[np.ndarray, np.ndarray]:
    """Zero every element with ``|x| < threshold``; ``keep`` flags the survivors.

    ``0 <= threshold <= THRESH_MAX``. Threshold 0 keeps everything. DATA_MIN survives
    every representable threshold, because its magnitude exceeds THRESH_MAX.
    """
    x = _check_elements(x)
    if not 0 <= threshold <= THRESH_MAX:
        raise ValueError(f"threshold must be in [0, {THRESH_MAX}], got {threshold}")
    keep = magnitude(x) >= threshold
    return np.where(keep, x, 0), keep


def kept_count(keep: np.ndarray, start: int = 0) -> int:
    """Number of set keep flags added to ``start``, wrapping at 2**COUNT_W."""
    return (start + int(np.count_nonzero(keep))) % (1 << COUNT_W)


def sparsify_stream(x: np.ndarray, threshold: int) -> tuple[np.ndarray, np.ndarray, int]:
    """The whole unit on one stream: (out, keep, kept count)."""
    out, keep = keep_filter(x, threshold)
    return out, keep, kept_count(keep)


def stage_timing(n: int, gaps: list[bool], stalls: list[bool]) -> tuple[list[int], list[int]]:
    """Cycle of every input and output transfer of one registered stream stage (the
    ``keep_filter`` register) for ``n`` elements, counted from the first cycle.

    The source offers its next element in cycle ``k`` unless ``gaps[k]`` (an offered
    element stays offered until accepted); the sink is ready in cycle ``k`` unless
    ``stalls[k]``; past the end of a list there is no gap and no stall. The stage holds at
    most one element and accepts one when it is empty or is being drained in the same
    cycle; an accepted element can leave from the next cycle. Returns (input transfer
    cycles, output transfer cycles).
    """
    def flag(xs: list[bool], k: int) -> bool:
        return k < len(xs) and bool(xs[k])

    ins: list[int] = []
    outs: list[int] = []
    full = offered = False
    k = 0
    while len(outs) < n:
        ready_out = not flag(stalls, k)
        in_ready = not full or ready_out
        offered = len(ins) < n and (offered or not flag(gaps, k))
        drain = full and ready_out
        take = offered and in_ready
        if drain:
            outs.append(k)
        if take:
            ins.append(k)
            offered = False
        full = take or (full and not drain)
        k += 1
        if k > 4 * (n + len(gaps) + len(stalls)) + 8:
            raise RuntimeError("stage_timing did not finish")  # a bug in this model
    return ins, outs
