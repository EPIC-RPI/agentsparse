"""Golden model of ``rtl/asp_kth_scan.sv``: the k-th largest value from a histogram, the
number of elements equal to it that belong to the top k, and the scan's cycle count."""

from __future__ import annotations

from collections.abc import Sequence


def kth_scan(hist: Sequence[int], k: int) -> tuple[int, int, bool]:
    """``(thr, take, fewer)``: walking the bins from the top down, ``thr`` is the first bin
    at which the bins passed hold at least ``k`` elements and ``take = k - (elements above
    thr)``. ``k = 0`` stops at the top bin with ``take = 0``. When the bins hold fewer than
    ``k`` elements the walk ends at bin 0 with ``fewer`` set and ``take`` = the count of
    bin 0 (every element is then in the top k)."""
    above = 0
    for b in range(len(hist) - 1, -1, -1):
        if above + int(hist[b]) >= k:
            return b, k - above, False
        above += int(hist[b])
    return 0, int(hist[0]), True


def scan_cycles(hist: Sequence[int], k: int) -> int:
    """Cycles from ``start`` to ``done``: two pipeline cycles plus one per bin visited
    (from the top bin down to ``thr``)."""
    thr, _, _ = kth_scan(hist, k)
    return (len(hist) - 1 - thr + 1) + 2
