"""Golden model of ``rtl/asp_burst_cut.sv``: a contiguous read of whole beats cut into
requests of at most ``max_burst`` beats that never cross a ``page_bytes`` boundary."""

from __future__ import annotations


def bursts(addr: int, beats: int, *, max_burst: int, page_bytes: int, beat_bytes: int,
           addr_w: int = 64) -> list[tuple[int, int]]:
    """``(byte address, beats)`` of each request, in address order. ``addr`` is
    beat-aligned (its low bits below a beat are kept as they are and ignored by the
    cut); addresses wrap at ``addr_w`` bits like the hardware's."""
    out: list[tuple[int, int]] = []
    page_beats = page_bytes // beat_bytes
    left = beats
    while left > 0:
        to_page = page_beats - (addr % page_bytes) // beat_bytes
        n = min(left, max_burst, to_page)
        out.append((addr, n))
        addr = (addr + n * beat_bytes) % (1 << addr_w)
        left -= n
    return out


def max_in_flight(issue: list[int], complete: list[int]) -> int:
    """Largest number of requests issued and not yet completed, from the cycle of each
    request's issue and of each completion pulse (a completion in the issue cycle of
    another request counts first)."""
    events = sorted([(c, 1) for c in issue] + [(c, 0) for c in complete])
    cur = peak = 0
    for _, kind in events:
        cur += 1 if kind else -1
        peak = max(peak, cur)
    return peak
