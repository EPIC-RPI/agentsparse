"""Golden model of ``rtl/mc_timer.sv``: one timing constraint as a down-counter, with the
next-cycle prediction the pipelined scheduler decides on."""

from __future__ import annotations

from collections.abc import Iterable


class Timer:
    """``ok`` is low for ``n - 1`` cycles after a start, so the guarded command may issue
    ``n`` cycles after the starting one (mirrors mc_timer: load ``n - 1``, count down).
    ``ok_next(pend)``: ``ok`` in the next cycle if a start happens now when ``pend``."""

    def __init__(self, n: int) -> None:
        self.load = max(0, n - 1)
        self.left = 0

    @property
    def ok(self) -> bool:
        return self.left == 0

    def ok_next(self, pend: bool) -> bool:
        return self.load == 0 if pend else self.left <= 1

    def step(self, start: bool) -> None:
        self.left = self.load if start else max(0, self.left - 1)


def timer_trace(inputs: Iterable[tuple[bool, bool]], n: int) -> list[tuple[bool, bool]]:
    """``(ok, ok_next)`` in each cycle (before its edge) for per-cycle ``(start, pend)``."""
    t, out = Timer(n), []
    for start, pend in inputs:
        out.append((t.ok, t.ok_next(bool(pend))))
        t.step(bool(start))
    return out
