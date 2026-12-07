"""Golden model of ``rtl/mp_rd_adapter.sv``: the request/response to AXI4 read mapping.

Every request becomes one AXI read burst, in request order: ``ARID = req_tag``,
``ARADDR = req_addr``, ``ARLEN = req_beats - 1``, INCR bursts of full beats. Every AXI read
beat becomes one response beat with ``rsp_tag = RID`` and ``rsp_last = RLAST``, in the
order the memory returns them (AXI keeps one ID's bursts in order; that is the per-tag
order guarantee). At most ``MAX_OUTSTANDING`` bursts are in flight (address accepted,
last beat not yet returned).
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def ar_stream(reqs: Iterable[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """``(tag, addr, beats)`` requests -> ``(arid, araddr, arlen)`` bursts."""
    return [(tag, addr, beats - 1) for tag, addr, beats in reqs]


def rsp_stream(r_beats: Iterable[tuple[int, int, bool]]) -> list[tuple[int, int, bool]]:
    """``(rid, rdata, rlast)`` read beats -> ``(rsp_tag, rsp_data, rsp_last)`` beats."""
    return list(r_beats)


def per_tag_order(reqs: list[tuple[int, int, int]], mem: dict[int, int], p: dict[str, Any]
                  ) -> dict[int, list[int]]:
    """For each tag, the data beats its responses must carry, in order."""
    out: dict[int, list[int]] = {}
    for tag, addr, beats in reqs:
        out.setdefault(tag, []).extend(mem[addr + k * p["BEAT_BYTES"]] for k in range(beats))
    return out
