"""Golden model of ``rtl/asp_tie_select.sv``: keep, in arrival order, every element whose
magnitude is above ``thr`` and the first ``take`` elements equal to ``thr``."""

from __future__ import annotations

from collections.abc import Iterable


def tie_select(elems: Iterable[tuple[int, int]], thr: int, take: int) -> list[int]:
    """The payloads of the kept ``(mag, payload)`` elements, in order."""
    out, left = [], take
    for mag, data in elems:
        if mag > thr:
            out.append(data)
        elif mag == thr and left > 0:
            out.append(data)
            left -= 1
    return out


def top_k(mags: list[int], k: int, n_bins: int) -> list[int]:
    """Indices of the k largest magnitudes, ties to the lower index: what the trio
    (histogram, k-th scan, tie select) computes, for checking the three together."""
    order = sorted(range(len(mags)), key=lambda i: (-mags[i], i))
    return sorted(order[:k])
