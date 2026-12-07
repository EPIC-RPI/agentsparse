"""Golden model of ``rtl/asp_ram_sdp.sv``: a simple dual-port RAM with a registered read."""

from __future__ import annotations

from collections.abc import Iterable


def ram_trace(
    inputs: Iterable[tuple[bool, int, int, int]], aw: int
) -> list[int | None]:
    """``rd_data`` for each cycle of ``(wr_en, wr_addr, wr_data, rd_addr)`` inputs.

    ``rd_data`` in cycle t is the word stored at cycle t-1's ``rd_addr`` before cycle t-1's
    write (read-old-data); ``None`` where that word was never written or for cycle 0.
    """
    words = 1 << aw
    mem: dict[int, int] = {}
    out: list[int | None] = []
    prev: int | None = None
    for wr_en, wr_addr, wr_data, rd_addr in inputs:
        out.append(prev)
        prev = mem.get(rd_addr % words)
        if wr_en:
            mem[wr_addr % words] = wr_data
    return out
