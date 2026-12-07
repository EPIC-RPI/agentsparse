"""Golden models of the read side: ``rtl/mc_rd_track.sv`` (label DRAM beats with their
queue entry) and ``rtl/mc_return.sv`` (return entries in arrival order)."""

from __future__ import annotations

from collections.abc import Iterable


def track(rd_slots: Iterable[int], beats: Iterable[bytes]) -> list[tuple[int, bytes]]:
    """The DRAM returns data in RD order, so the k-th beat belongs to the k-th RD:
    ``(slot, beat)`` pairs. More beats than RDs is the error mc_rd_track flags as lost."""
    slots, data = list(rd_slots), list(beats)
    if len(data) > len(slots):
        raise ValueError("a read beat arrived with no RD outstanding")
    return list(zip(slots, data, strict=False))


def return_stream(entries: Iterable[tuple[bytes | None, int, bool]]
                  ) -> list[tuple[bytes, int, bool]]:
    """The response stream for queue entries in arrival order, each ``(beat, tag, last)``
    with ``beat`` None for a reused entry (it repeats the beat returned before it)."""
    out: list[tuple[bytes, int, bool]] = []
    prev = b""
    for beat, tag, last in entries:
        data = prev if beat is None else beat
        out.append((data, tag, last))
        prev = data
    return out
