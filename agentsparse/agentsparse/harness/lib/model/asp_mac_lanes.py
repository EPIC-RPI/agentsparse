"""Golden model of ``rtl/asp_mac_lanes.sv``: per-lane signed multiply-accumulate with
wrap-around at ACC_W bits. The registered stages (``PIPE``) change when a sum appears,
never what it is: :func:`mac_lanes` holds for every ``PIPE``, :func:`latency` gives the
cycles."""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def to_signed(v: int, w: int) -> int:
    v &= (1 << w) - 1
    return v - (1 << w) if v >> (w - 1) else v


def mac_lanes(beats: Iterable[tuple[Sequence[int], Sequence[int], bool, bool]], aw: int,
              bw: int, acc_w: int) -> list[list[int]]:
    """The output words for a sequence of accepted beats ``(a, b, first, last)``: one list
    of per-lane sums (unsigned ``acc_w``-bit values) per beat with ``last``. A beat
    without ``first`` adds to the lanes' running sums; ``first`` starts them. The first
    beat after reset must carry ``first``: the cell's accumulators have no reset (a DSP's P
    register, random in simulation), so a sum begun without it is undefined, and this
    refuses it (``ValueError``) instead of inventing a zero start."""
    mask = (1 << acc_w) - 1
    acc: list[int] | None = None
    out = []
    for k, (a, b, first, last) in enumerate(beats):
        if acc is None and not first:
            raise ValueError(f"beat {k}: the first beat after reset carries no first (the "
                             "accumulators are not reset; their sum would be undefined)")
        prods = [to_signed(x, aw) * to_signed(y, bw) for x, y in zip(a, b, strict=True)]
        acc = prods if first else [s + p for s, p in zip(acc, prods, strict=True)]
        acc = [s & mask for s in acc]
        if last:
            out.append(list(acc))
    return out


def latency(pipe: int = 0) -> int:
    """Cycles from the accepted last beat of a row to its sum on the output (``out_valid``),
    at ``PIPE = pipe``: one for the add, one per registered stage before it."""
    if pipe not in (0, 1, 2):
        raise ValueError(f"PIPE = {pipe}: 0, 1 or 2")
    return 1 + pipe


def pack(values: Sequence[int], w: int) -> int:
    out = 0
    for i, v in enumerate(values):
        out |= (v & ((1 << w) - 1)) << (i * w)
    return out


def unpack(word: int, n: int, w: int) -> list[int]:
    return [(word >> (i * w)) & ((1 << w) - 1) for i in range(n)]
