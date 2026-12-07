"""Golden model of ``rtl/st_axil_rd.sv``: the stream kernel's read-only status window.

32-bit words from ``STAT_BASE`` (byte offset 0xC00 of the kernel's AXI-Lite space), for the
unit ``UNIT_SEL`` selects (a slot; the memory-path pass-through reads zeros):

=============  =====================================================================
STAT_BASE+0x0  ``STAT_MAGIC`` ("STR1"): this bitstream has the window
STAT_BASE+0x4  ``N_COUNTERS``
STAT_BASE+0x8  counter k (``config.COUNTERS`` order): low word at +0x8+8k, high at +0xC+8k
after them     the unit-side output checksum, low then high word
=============  =====================================================================

Reads below ``STAT_BASE`` are the memory-path registers (``memory_path/model/csr.py``);
writes anywhere go to them (the window is read-only).
"""

from __future__ import annotations

from typing import Any

from .config import COUNTERS, FIXED

HEAD = 2  # magic, counter count


def counter_offset(name: str) -> int:
    return FIXED["STAT_BASE"] + 4 * HEAD + 8 * COUNTERS.index(name)


CHECKSUM = FIXED["STAT_BASE"] + 4 * HEAD + 8 * len(COUNTERS)


def stat_vector(counters: dict[str, int], checksum: int, p: dict[str, Any]) -> int:
    """The ``stat`` input of the window: counters (counter k at bit CNT_W*k), checksum."""
    v = 0
    for k, name in enumerate(COUNTERS):
        v |= (counters[name] & ((1 << p["CNT_W"]) - 1)) << (p["CNT_W"] * k)
    return v | checksum << (p["CNT_W"] * len(COUNTERS))


def read(addr: int, stat: int, p: dict[str, Any]) -> int | None:
    """The word a read of byte address ``addr`` returns from the window, or ``None`` when
    the address is below it (the memory-path registers answer)."""
    if addr < p["STAT_BASE"]:
        return None
    idx = (addr - p["STAT_BASE"]) // 4
    if idx == 0:
        return p["STAT_MAGIC"]
    if idx == 1:
        return p["N_COUNTERS"]
    k = idx - HEAD
    if k < p["STAT_W"] // 32:
        return (stat >> (32 * k)) & 0xFFFFFFFF
    return 0
