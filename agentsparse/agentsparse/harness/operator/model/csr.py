"""Golden model of ``rtl/op_csr.sv``: the operator shell's register map.

One source for the map: the RTL, the simulation and the card runtime use these offsets.
Byte offsets, 32-bit registers, full-word access only. The per-call protocol touches as
little as it can: write the configuration words that changed since the last call, write
START, poll STATUS until the call count advances and busy is low, read RESULT.

=============  ======  ===  ==========================================================
CTRL           0x000   W    bit 0 START: a write with bit 0 set starts one call
STATUS         0x004   R    [0] busy (call, drain, checksum or, a kernel with a writing
                            unit, a write burst unacknowledged), [1] unit running,
                            [2] drain idle (and every write acknowledged), [3] feeder
                            idle; [31:16] calls
                            completed since reset (wraps), counted at the unit's done
MAGIC          0x008   R    0x4F505332 ("OPS2"; "OPS1" bitstreams lack ACTIVE)
GEOMETRY       0x00C   R    [5:0] BEAT_BYTES/4, [7:6] log2 N_OPND, [15:8] MAX_BURST,
                            [19:16] TAG_W, [23:20] units in the kernel, [31:24] counters
RESULT         0x010   R    bytes of output the unit produced in the last call
SOFT_RESET     0x018   W    bit 0: abort the call and reset the unit (op_soft_reset, only in
                            a kernel built with soft_reset; op_csr itself drops the write)
UNIT_SEL       0x020   RW   which unit runs the next call
FRAMES         0x024   RW   cfg_frames
FRAME_BYTES    0x028   RW   bytes per input frame (the feeder marks in_last every frame)
USER           0x02C   RW   cfg_user
OUT_BASE       0x030   RW   output region, low word (0x034 high word)
OUT_BYTES      0x038   RW   output region capacity: beats beyond it are dropped
SCRATCH        0x03C   RW   host-path check (a value with bit 31 set)
OPND_BASE[k]   0x040   RW   operand k base, low word at 0x040 + 16k, high at 0x044 + 16k
OPND_BYTES[k]  0x048   RW   operand k bytes at 0x048 + 16k (operand 0: the stream the
                            feeder reads, whole beats)
COUNTERS       0x080   R    counter c: low word at 0x080 + 8c, high word at 0x084 + 8c
                            (two reads, no latch: coherent once STATUS is not busy)
CHECKSUM       0x120   R    output checksum, low word (0x124 high word)
ACTIVE         0x128   R    res_active_cycles, low word (0x12C high word): cycles of the
                            call with the resident port in use
=============  ======  ===  ==========================================================

Writes to any other offset are dropped; reads of any other offset return 0.
"""

from __future__ import annotations

from typing import Any

from .config import COUNTERS, MAX_OPND

CTRL, STATUS, MAGIC, GEOMETRY, RESULT = 0x000, 0x004, 0x008, 0x00C, 0x010
SOFT_RESET = 0x018  # op_soft_reset's word (rtl/op_soft_reset.sv: SOFT_RESET = word 6)
UNIT_SEL, FRAMES, FRAME_BYTES, USER = 0x020, 0x024, 0x028, 0x02C
OUT_BASE, OUT_BYTES, SCRATCH = 0x030, 0x038, 0x03C
OPND0, OPND_STRIDE = 0x040, 0x010
COUNTERS_BASE, CHECKSUM, ACTIVE = 0x080, 0x120, 0x128
MAGIC_VALUE = 0x4F505332  # "OPS2": the map below, ACTIVE included
MAGIC_OPS1 = 0x4F505331  # the first bitstreams: the same map without ACTIVE
MAGIC_VALUES = (MAGIC_VALUE, MAGIC_OPS1)
RW_FIRST, RW_LAST = 0x020, 0x07C  # the read-write window (word indices 8..31)
CALLS_SHIFT = 16
BUSY, RUNNING, DRAIN_IDLE, FEED_IDLE = 1, 2, 4, 8


def opnd_base(k: int) -> int:
    return OPND0 + OPND_STRIDE * k


def opnd_bytes(k: int) -> int:
    return OPND0 + OPND_STRIDE * k + 8


def counter_offset(name: str) -> int:
    return COUNTERS_BASE + 8 * COUNTERS.index(name)


def geometry(p: dict[str, Any], n_units: int) -> int:
    log2_opnd = p["N_OPND"].bit_length() - 1
    return ((p["BEAT_BYTES"] // 4) | (log2_opnd << 6) | (p["MAX_BURST"] << 8)
            | (p["TAG_W"] << 16) | (n_units << 20) | (len(COUNTERS) << 24))


def rw_offsets() -> list[int]:
    """Offsets that hold a value (the read-write window minus its unused words)."""
    used = [UNIT_SEL, FRAMES, FRAME_BYTES, USER, OUT_BASE, OUT_BASE + 4, OUT_BYTES, SCRATCH]
    for k in range(MAX_OPND):
        used += [opnd_base(k), opnd_base(k) + 4, opnd_bytes(k)]
    return used


def call_registers(*, unit_index: int, frames: int, frame_bytes: int, cfg_user: int,
                   out_base: int, out_bytes: int, operands: list[tuple[int, int]]
                   ) -> dict[int, int]:
    """Every configuration word of one call (offset -> value); ``operands`` are
    ``(base, bytes)`` per table entry, entry 0 the stream operand. The runtime writes only
    the ones that differ from the previous call's."""
    regs = {UNIT_SEL: unit_index, FRAMES: frames, FRAME_BYTES: frame_bytes, USER: cfg_user,
            OUT_BASE: out_base & 0xFFFFFFFF, OUT_BASE + 4: out_base >> 32,
            OUT_BYTES: out_bytes}
    for k, (base, nbytes) in enumerate(operands):
        regs[opnd_base(k)] = base & 0xFFFFFFFF
        regs[opnd_base(k) + 4] = base >> 32
        regs[opnd_bytes(k)] = nbytes
    for off, value in regs.items():
        if not 0 <= value <= 0xFFFFFFFF:
            raise ValueError(f"register {off:#x} value {value} does not fit 32 bits")
    return regs


class RegisterFile:
    """What each write does and what each read returns. ``read`` takes the live inputs
    (status bits, calls, result, counters, checksum) as arguments."""

    def __init__(self, p: dict[str, Any], n_units: int) -> None:
        self.p = p
        self.n_units = n_units
        self.regs = dict.fromkeys(range(RW_FIRST, RW_LAST + 4, 4), 0)
        self.starts = 0

    def write(self, offset: int, value: int) -> None:
        value &= 0xFFFFFFFF
        if offset == CTRL:
            self.starts += value & 1
        elif offset in self.regs:
            self.regs[offset] = value

    def read(self, offset: int, status: int = 0, calls: int = 0, result: int = 0,
             counters: dict[str, int] | None = None, checksum: int = 0,
             active: int = 0) -> int:
        if offset == STATUS:
            return (status & 0xF) | ((calls & 0xFFFF) << CALLS_SHIFT)
        if offset == MAGIC:
            return MAGIC_VALUE
        if offset == GEOMETRY:
            return geometry(self.p, self.n_units)
        if offset == RESULT:
            return result & 0xFFFFFFFF
        if offset in self.regs:
            return self.regs[offset]
        if COUNTERS_BASE <= offset < COUNTERS_BASE + 8 * len(COUNTERS):
            value = (counters or {}).get(COUNTERS[(offset - COUNTERS_BASE) // 8], 0)
            return (value >> 32) & 0xFFFFFFFF if offset & 4 else value & 0xFFFFFFFF
        if offset in (CHECKSUM, CHECKSUM + 4):
            return (checksum >> 32) & 0xFFFFFFFF if offset & 4 else checksum & 0xFFFFFFFF
        if offset in (ACTIVE, ACTIVE + 4):
            return (active >> 32) & 0xFFFFFFFF if offset & 4 else active & 0xFFFFFFFF
        return 0
