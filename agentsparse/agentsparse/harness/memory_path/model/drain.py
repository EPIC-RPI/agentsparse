"""Golden model of ``rtl/mp_drain.sv``: the write bursts that copy the output stream to
memory in drain mode.

The drain writes the stream to ``out_base`` (page aligned) in order: a burst of
``MAX_BURST`` beats whenever that many are buffered, and one final burst with what is left
once the job's last beat has arrived. Full bursts tile pages exactly, so no burst crosses
one.
"""

from __future__ import annotations

from typing import Any


def write_bursts(n_beats: int, p: dict[str, Any], out_base: int = 0) -> list[tuple[int, int]]:
    """(byte address, beats) of every write burst, in issue order."""
    full, rest = divmod(n_beats, p["MAX_BURST"])
    sizes = [p["MAX_BURST"]] * full + ([rest] if rest else [])
    out, addr = [], out_base
    for beats in sizes:
        out.append((addr, beats))
        addr += beats * p["BEAT_BYTES"]
    return out


def memory_after(stream: bytes, p: dict[str, Any], out_base: int = 0) -> dict[int, bytes]:
    """The beats the drain leaves in memory: address -> beat."""
    bb = p["BEAT_BYTES"]
    return {out_base + i: stream[i:i + bb] for i in range(0, len(stream), bb)}
