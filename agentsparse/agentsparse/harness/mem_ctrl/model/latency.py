"""Idle read latency of the model controller, the check against Ramulator's published
behaviour (validation (iii), by reasoning from its source; Ramulator is not run).

Ramulator 2.1's own latency test expects a row-conflict read to take
``(nRP + nRCD + nCL) * tCK`` (``tests/latency_throughput/test_fast.py:93-94``) and returns
data ``nCL + nBL`` after the RD (``read_latency``, ``python/ramulator/dram/spec.py:81``),
with no controller pipeline. This controller adds a fixed pipeline: 3 cycles from the
request handshake to the first command (front end, queue, the scheduler's registered
pick) and 4 cycles from the beat's arrival to the response (done flag, retire from the
queue into the return buffer's count, buffer read, output FIFO), plus the read slot's own
latency (and one cycle more under FCFS). So an idle request's first beat leaves at the
DRAM latency Ramulator's formula gives plus ``FRONT + BACK`` cycles.
"""

from __future__ import annotations

from typing import Any

FRONT = 3  # request handshake -> first command (mc_split, mc_queue, mc_sched's pick)
BACK = 4  # read beat arrives -> response beat (done, retire, mc_return's read and FIFO)
SLOT_LATENCY = {"mc_rd_pass": 0, "mc_rd_mask": 1}


def dram_latency(kind: str, p: dict[str, Any]) -> int:
    """Ramulator's DRAM read latency in clocks for a row ``hit``, a ``closed`` bank or a
    ``conflict`` (another row open, RAS long elapsed)."""
    base = p["T_CL"] + p["T_BL"]
    return {"hit": base, "closed": p["T_RCD"] + base,
            "conflict": p["T_RP"] + p["T_RCD"] + base}[kind]


def idle_latency(kind: str, p: dict[str, Any]) -> int:
    """Cycles from an idle controller's request handshake to its first response beat.
    FCFS decides a cycle later than FR-FCFS: it may only serve the oldest entry, which
    ``mc_policy`` knows a cycle after the entry arrives."""
    fcfs = 0 if p["FRFCFS"] else 1
    return FRONT + fcfs + dram_latency(kind, p) + BACK + SLOT_LATENCY.get(str(p["RD_SLOT"]), 0)
