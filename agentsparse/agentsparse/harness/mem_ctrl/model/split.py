"""Golden model of ``rtl/mc_split.sv``: a user request as DRAM transactions."""

from __future__ import annotations

from typing import Any


def split(addr: int, beats: int, tag: int, p: dict[str, Any]) -> list[tuple[int, int, bool]]:
    """``(transaction address, tag, last)`` of each beat of a request, in order. The
    transaction address is the byte address inside the channel shifted by ``BB_BITS``.
    A request never crosses a page (the memory-path rule): only the in-page bits count,
    and a request that does cross is refused."""
    first = (addr & ((1 << p["DEV_AW"]) - 1)) >> p["BB_BITS"]
    per_page = p["PAGE_BYTES"] // p["BEAT_BYTES"]
    if first % per_page + beats > per_page:
        raise ValueError(f"request at {addr:#x} of {beats} beats crosses a page")
    return [(first + k, tag, k == beats - 1) for k in range(beats)]
