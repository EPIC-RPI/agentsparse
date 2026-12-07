"""Golden model of ``rtl/mc_rd_mask.sv``, the read-slot reference unit: clear the K low
bits of every 16-bit element of a beat (precision scaling)."""

from __future__ import annotations

from typing import Any


def mask_beat(beat: bytes, cfg: int, p: dict[str, Any]) -> bytes:
    """``beat`` with the low ``K = cfg & (2**MASK_K_W - 1)`` bits of each little-endian
    ``LANE_W``-bit element cleared (``K >= LANE_W`` clears the element)."""
    lw = p["LANE_W"]
    k = cfg & ((1 << p["MASK_K_W"]) - 1)
    keep = 0 if k >= lw else (((1 << lw) - 1) << k) & ((1 << lw) - 1)
    lane_bytes = lw // 8
    out = bytearray()
    for i in range(0, len(beat), lane_bytes):
        v = int.from_bytes(beat[i:i + lane_bytes], "little") & keep
        out += v.to_bytes(lane_bytes, "little")
    return bytes(out)


def mask_stream(data: bytes, cfg: int, p: dict[str, Any]) -> bytes:
    """A whole output stream, beat by beat (what a consumer behind the controller sees
    when every beat it reads passed through the unit)."""
    bb = p["BEAT_BYTES"]
    return b"".join(mask_beat(data[i:i + bb], cfg, p) for i in range(0, len(data), bb))
