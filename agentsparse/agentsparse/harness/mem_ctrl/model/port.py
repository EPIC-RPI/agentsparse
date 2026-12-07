"""Golden model of ``rtl/mc_port.sv`` (simulation only): the card's request limit and
platform delay in front of the controller."""

from __future__ import annotations

from collections import deque
from typing import Any


class PortModel:
    def __init__(self, p: dict[str, Any]) -> None:
        self.limit, self.delay, self.depth = p["PORT_LIMIT"], p["PORT_DELAY"], p["PORT_FIFO_DEPTH"]
        self.line: deque[tuple[int, int, int, int]] = deque()  # (arrival, data, tag, last)
        self.outstanding = self.now = 0

    def outputs(self, x: dict[str, int]) -> dict[str, int]:
        open_ = self.limit == 0 or self.outstanding < self.limit
        o = {"up_req_ready": int(bool(x["dn_req_ready"]) and open_),
             "dn_req_valid": int(bool(x["up_req_valid"]) and open_)}
        if self.delay == 0:
            o.update(dn_rsp_ready=x["up_rsp_ready"], up_rsp_valid=x["dn_rsp_valid"])
            head = (self.now, x["dn_rsp_data"], x["dn_rsp_tag"], x["dn_rsp_last"])
        else:
            o["dn_rsp_ready"] = int(len(self.line) != self.depth)
            head = self.line[0] if self.line else None
            o["up_rsp_valid"] = int(head is not None and self.now - head[0] >= self.delay)
        if o["up_rsp_valid"]:
            o.update(up_rsp_data=head[1], up_rsp_tag=head[2], up_rsp_last=head[3])
        return o

    def step(self, x: dict[str, int]) -> None:
        o = self.outputs(x)
        fire = bool(o["up_rsp_valid"]) and bool(x["up_rsp_ready"])
        if self.delay:
            if fire:
                self.line.popleft()
            if x["dn_rsp_valid"] and o["dn_rsp_ready"]:
                self.line.append((self.now, x["dn_rsp_data"], x["dn_rsp_tag"], x["dn_rsp_last"]))
        self.outstanding += int(bool(x["up_req_valid"]) and bool(o["up_req_ready"]))
        self.outstanding -= int(fire and bool(o["up_rsp_last"]))
        self.now += 1


def port_trace(inputs: list[dict[str, int]], p: dict[str, Any]) -> list[dict[str, int]]:
    """Per cycle, before its edge: ``up_req_ready``, ``dn_req_valid``, ``dn_rsp_ready``,
    ``up_rsp_valid`` and, when valid, ``up_rsp_data`` / ``up_rsp_tag`` / ``up_rsp_last``.
    Inputs: ``up_req_valid``, ``dn_req_ready``, ``dn_rsp_valid``, ``dn_rsp_data``,
    ``dn_rsp_tag``, ``dn_rsp_last``, ``up_rsp_ready``. A last beat must belong to a
    request accepted before it (the controller returns nothing it was not asked for)."""
    m, out = PortModel(p), []
    for x in inputs:
        out.append(m.outputs(x))
        m.step(x)
    return out
