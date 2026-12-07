"""Golden model of ``rtl/asp_histogram.sv``: one counter per bin, counts wrap at CNT_W
bits, a magnitude at or above N_BINS is counted nowhere."""

from __future__ import annotations

from collections.abc import Iterable


def histogram(mags: Iterable[int], n_bins: int, cnt_w: int) -> list[int]:
    """Count of each value 0..n_bins-1 in ``mags`` (modulo 2**cnt_w); values outside
    0..n_bins-1 are not counted."""
    out = [0] * n_bins
    for m in mags:
        if 0 <= int(m) < n_bins:
            out[int(m)] = (out[int(m)] + 1) & ((1 << cnt_w) - 1)
    return out
