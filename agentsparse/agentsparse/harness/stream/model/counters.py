"""Golden model of ``rtl/st_counters.sv``: the wrapper's job state and its counters.

A ``start`` pulse clears every counter and begins a job (``run`` is high from the next
cycle). While ``run`` is high each cycle adds one busy cycle and its events: input and
output handshakes, input stalls (``in_valid && !in_ready``), output stalls
(``out_valid && !out_ready``), and one latency cycle while an input word has been taken
and no output word has left yet (so ``latency_cycles`` = cycle of the first output
handshake minus cycle of the first input handshake). The output handshake with
``out_last`` ends the job: ``run`` falls and ``done`` pulses in the next cycle. Events
outside ``run`` are not counted.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .config import COUNTERS

EVENT_KEYS = ("in_fire", "in_stall", "out_fire", "out_stall", "out_last")


def trace(cycles: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per cycle, what the hardware shows before the clock edge: ``run``, ``done`` and the
    counters (a dict). Each input cycle has ``start`` and the :data:`EVENT_KEYS` (missing
    keys are 0)."""
    c = dict.fromkeys(COUNTERS, 0)
    run = done = seen_in = seen_out = False
    out = []
    for ev in cycles:
        out.append({"run": run, "done": done, "counters": dict(c)})
        done = False
        if ev.get("start"):
            c = dict.fromkeys(COUNTERS, 0)
            run, seen_in, seen_out = True, False, False
            continue
        if not run:
            continue
        in_fire, out_fire = bool(ev.get("in_fire")), bool(ev.get("out_fire"))
        c["busy_cycles"] += 1
        c["in_beats"] += in_fire
        c["out_beats"] += out_fire
        c["in_stall_cycles"] += bool(ev.get("in_stall"))
        c["out_stall_cycles"] += bool(ev.get("out_stall"))
        c["latency_cycles"] += seen_in and not seen_out
        seen_in |= in_fire
        seen_out |= out_fire
        if out_fire and ev.get("out_last"):
            run, done = False, True
    return out


def count(cycles: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Counter values after the given cycles."""
    cycles = list(cycles)
    return trace([*cycles, {}])[-1]["counters"]
