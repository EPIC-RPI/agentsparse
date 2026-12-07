"""Golden model of ``rtl/mp_csr.sv``: the control and status register map.

One source for the map: the RTL, the simulation environment and the card host all use
these offsets. Byte offsets, 32-bit registers, full-word access only.

=========  ======  ===  =============================================================
CTRL       0x000   W    bit 0 START: a write with bit 0 set starts one job (a pulse)
STATUS     0x004   R    bit 0 busy (job or drain in progress), bit 1 unit running,
                        bit 2 drain idle
MAGIC      0x008   R    0x4D505431 ("MPT1"): a wrong bitstream reads something else
GEOMETRY   0x00C   R    [5:0] BEAT_BYTES/4, [7:6] log2 OUT_BEATS, [15:8] MAX_BURST,
                        [19:16] TAG_W, [23:20] units in the kernel, [31:24] N_COUNTERS
MODE       0x010   RW   [1:0] consumer mode (0 sink, 1 drain, 2 throttled)
UNIT_SEL   0x014   RW   which unit of the kernel runs the next job (0 = first)
BASE       0x018   RW   cfg_base, low word (0x01C high word)
OUT_BASE   0x020   RW   drain destination, low word (0x024 high word)
LEN        0x028   RW   cfg_len
USER       0x02C   RW   cfg_user
THROTTLE   0x030   RW   throttled-mode ready pattern (bit k = ready in job cycle k % 32)
TBL_WADDR  0x034   RW   side-table write address
TBL_WDATA  0x038   W    writes one side-table word at TBL_WADDR, then TBL_WADDR += 1
SCRATCH    0x03C   RW   host-path check (the host writes and reads back a value with
                        bit 31 set before every run)
COUNTERS   0x040   R    counter k: low word at 0x040 + 8k, high word at 0x044 + 8k
CHECKSUM   0x0C0   R    output checksum, low word (0x0C4 high word)
=========  ======  ===  =============================================================

Writes to any other offset are dropped; reads of any other offset return 0.
"""

from __future__ import annotations

from typing import Any

from .config import COUNTERS

CTRL, STATUS, MAGIC, GEOMETRY = 0x000, 0x004, 0x008, 0x00C
MODE, UNIT_SEL, BASE, OUT_BASE = 0x010, 0x014, 0x018, 0x020
LEN, USER, THROTTLE, TBL_WADDR = 0x028, 0x02C, 0x030, 0x034
TBL_WDATA, SCRATCH, COUNTERS_BASE, CHECKSUM = 0x038, 0x03C, 0x040, 0x0C0
MAGIC_VALUE = 0x4D505431
ADDR_BITS = 12  # the AXI-Lite window is 4 KiB
RW_REGS = (MODE, UNIT_SEL, BASE, BASE + 4, OUT_BASE, OUT_BASE + 4, LEN, USER, THROTTLE,
           TBL_WADDR, SCRATCH)
RW_MASKS = {MODE: 0x3}


def counter_offset(name: str) -> int:
    return COUNTERS_BASE + 8 * COUNTERS.index(name)


def geometry(p: dict[str, Any], n_units: int) -> int:
    if not 0 <= n_units <= 0xF:
        raise ValueError(f"{n_units} units do not fit GEOMETRY[23:20] (at most 15)")
    log2_out = p.get("OUT_BEATS", 1).bit_length() - 1
    return ((p["BEAT_BYTES"] // 4) | (log2_out << 6) | (p["MAX_BURST"] << 8)
            | (p["TAG_W"] << 16) | (n_units << 20) | (p["N_COUNTERS"] << 24))


class RegisterFile:
    """The register file's behaviour: what each write does and what each read returns.

    ``read`` takes the live inputs (status bits, counters, checksum) as arguments, since
    those come from the rest of the wrapper."""

    def __init__(self, p: dict[str, Any], n_units: int) -> None:
        self.p = p
        self.n_units = n_units
        self.regs = dict.fromkeys(RW_REGS, 0)
        self.table: dict[int, int] = {}
        self.starts = 0

    def write(self, offset: int, value: int) -> None:
        value &= 0xFFFFFFFF
        if offset == CTRL:
            self.starts += value & 1
        elif offset == TBL_WDATA:
            addr = self.regs[TBL_WADDR]
            self.table[addr % (1 << self.p["TBL_AW"])] = value % (1 << self.p["TBL_DW"])
            self.regs[TBL_WADDR] = (addr + 1) & 0xFFFFFFFF
        elif offset in self.regs:
            self.regs[offset] = value & RW_MASKS.get(offset, 0xFFFFFFFF)

    def read(self, offset: int, status: int = 0, counters: dict[str, int] | None = None,
             checksum: int = 0) -> int:
        if offset == STATUS:
            return status & 0x7
        if offset == MAGIC:
            return MAGIC_VALUE
        if offset == GEOMETRY:
            return geometry(self.p, self.n_units)
        if offset in self.regs:
            return self.regs[offset]
        if COUNTERS_BASE <= offset < COUNTERS_BASE + 8 * len(COUNTERS):
            value = (counters or {}).get(COUNTERS[(offset - COUNTERS_BASE) // 8], 0)
            return (value >> 32) & 0xFFFFFFFF if offset & 4 else value & 0xFFFFFFFF
        if offset in (CHECKSUM, CHECKSUM + 4):
            return (checksum >> 32) & 0xFFFFFFFF if offset & 4 else checksum & 0xFFFFFFFF
        return 0
