"""Golden model of ``rtl/asp_adder_tree.sv``: the exact signed sum, its width and the
pipeline latency, and a cycle model of the stalling pipeline."""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def levels(n: int) -> int:
    return (n - 1).bit_length() if n > 1 else 0


def sum_width(n: int, w: int) -> int:
    return w + levels(n)


def stages(n: int, r: int) -> int:
    lv = levels(n)
    return 1 if lv == 0 else -(-lv // r)


def to_signed(v: int, w: int) -> int:
    v &= (1 << w) - 1
    return v - (1 << w) if v >> (w - 1) else v


def adder_tree(values: Sequence[int], w: int) -> int:
    """Exact sum of ``values`` read as ``w``-bit signed numbers (two's complement)."""
    return sum(to_signed(v, w) for v in values)


def pack(values: Sequence[int], w: int) -> int:
    """``values`` into one input word, value i in bits [i*w +: w]."""
    out = 0
    for i, v in enumerate(values):
        out |= (v & ((1 << w) - 1)) << (i * w)
    return out


def pipeline_trace(inputs: Iterable[tuple[bool, int, bool]], n: int, w: int, r: int
                   ) -> list[tuple[bool, bool, int | None]]:
    """Per cycle ``(in_valid, in_data, out_ready)`` -> ``(in_ready, out_valid, out_sum)``
    before the clock edge (``out_sum`` signed, None when not valid). The STAGES-deep
    pipeline advances when its output register is empty or read."""
    s = stages(n, r)
    pipe: list[int | None] = [None] * s
    out = []
    for valid, data, ready in inputs:
        head = pipe[-1]
        adv = head is None or ready
        out.append((adv, head is not None, head))
        if adv:
            vals = [(data >> (i * w)) & ((1 << w) - 1) for i in range(n)]
            pipe = [adder_tree(vals, w) if valid else None, *pipe[:-1]]
    return out
