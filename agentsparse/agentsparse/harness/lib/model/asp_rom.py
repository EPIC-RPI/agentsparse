"""Golden model of ``rtl/asp_rom.sv`` and the writer of its ``INIT`` parameter."""

from __future__ import annotations

from collections.abc import Sequence


def rom_read(values: Sequence[int], addrs: Sequence[int], dw: int) -> list[int | None]:
    """``rd_data`` per cycle for the per-cycle ``addrs`` (None in the first cycle: the
    output register has not loaded yet)."""
    mask = (1 << dw) - 1
    return [None, *(values[a] & mask for a in addrs[:-1])]


def init_literal(values: Sequence[int], aw: int, dw: int) -> str:
    """The SystemVerilog literal for ``INIT``: ``2**aw`` words of ``dw`` bits, word k in
    bits [k*dw +: dw], missing words zero. For a generated header, e.g.
    ``\\`define EXP_TABLE <literal>`` passed as ``.INIT(`EXP_TABLE)``."""
    words = 1 << aw
    if len(values) > words:
        raise ValueError(f"{len(values)} values for {words} words")
    word = 0
    for k, v in enumerate(values):
        if v < 0 or v >> dw:
            raise ValueError(f"value {v} at {k} does not fit {dw} unsigned bits")
        word |= v << (k * dw)
    return f"{words * dw}'h{word:0{-(-words * dw // 4)}x}"
