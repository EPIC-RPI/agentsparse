"""Golden model of ``rtl/mp_counters.sv``: the wrapper's run-scoped event counters.

Every counter clears on ``start`` and counts only in cycles where ``run`` is high. Event
counters add their event (``beats_requested`` adds the request's beats); ``occ_sum`` adds
the outstanding-request count each cycle and ``occ_max`` keeps its maximum.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from .config import COUNTERS

LATENCY = 2  # cycles from an event to the counters: the inputs are registered, then added

EVENT_KEYS = ("req_fire", "req_beats", "rsp_fire", "req_stall", "rsp_stall", "out_fire",
              "out_stall", "occupancy")


def count(cycles: Iterable[dict[str, Any]]) -> dict[str, int]:
    """Counter values after the given cycles; each cycle is a dict with ``start``, ``run``
    and the :data:`EVENT_KEYS` (missing keys are 0)."""
    c = dict.fromkeys(COUNTERS, 0)
    for ev in cycles:
        if ev.get("start"):
            c = dict.fromkeys(COUNTERS, 0)
            continue
        if not ev.get("run"):
            continue
        occ = int(ev.get("occupancy", 0))
        c["busy_cycles"] += 1
        c["requests"] += int(bool(ev.get("req_fire")))
        c["beats_requested"] += int(ev.get("req_beats", 0)) if ev.get("req_fire") else 0
        c["beats_delivered"] += int(bool(ev.get("rsp_fire")))
        c["req_stall_cycles"] += int(bool(ev.get("req_stall")))
        c["rsp_stall_cycles"] += int(bool(ev.get("rsp_stall")))
        c["out_beats"] += int(bool(ev.get("out_fire")))
        c["out_stall_cycles"] += int(bool(ev.get("out_stall")))
        c["occ_sum"] += occ
        c["occ_max"] = max(c["occ_max"], occ)
    return c


def visible(cycles: list[dict[str, Any]], now: int) -> dict[str, int]:
    """Timing of ``rtl/mp_counters.sv``: the counter values read in cycle ``now``, where
    ``cycles[t]`` holds the inputs of cycle t. An event of cycle t is visible from cycle
    t + :data:`LATENCY`; ``start`` and ``run`` are delayed alike, so once the inputs stay
    idle the values are :func:`count` of all the cycles."""
    return count(cycles[:max(0, now - LATENCY + 1)])
