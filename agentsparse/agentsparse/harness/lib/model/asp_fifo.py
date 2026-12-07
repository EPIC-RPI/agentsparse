"""Golden model of ``rtl/asp_fifo.sv``: a cycle-by-cycle first-word-fall-through FIFO."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable


def fifo_trace(
    inputs: Iterable[tuple[bool, int, bool]], depth: int
) -> list[tuple[bool, bool, int | None, int]]:
    """Outputs of the FIFO for a sequence of per-cycle inputs.

    ``inputs`` holds ``(push_valid, push_data, pop_ready)`` for each cycle. The result holds,
    for the same cycle, ``(push_ready, pop_valid, pop_data, count)`` as the hardware shows
    them before the clock edge; ``pop_data`` is ``None`` when ``pop_valid`` is low (the
    hardware value is then unspecified). A push and a pop in one cycle both take effect.
    """
    if depth < 2 or depth & (depth - 1):
        raise ValueError("depth must be a power of two >= 2")
    store: deque[int] = deque()
    out = []
    for push_valid, push_data, pop_ready in inputs:
        push_ready = len(store) != depth
        pop_valid = bool(store)
        out.append((push_ready, pop_valid, store[0] if pop_valid else None, len(store)))
        if pop_valid and pop_ready:
            store.popleft()
        if push_valid and push_ready:
            store.append(push_data)
    return out
