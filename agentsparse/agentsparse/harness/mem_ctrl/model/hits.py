"""Golden model of ``rtl/mc_hits.sv``: one bit per queue entry, "its row is the open row
of its bank", kept up to date by the commands to the entry's bank."""

from __future__ import annotations

from typing import Any


def hits_step(hit: list[int], x: dict[str, Any]) -> list[int]:
    """The bits after one cycle. ``x``: ``alloc``, ``alloc_idx``, ``alloc_bank``,
    ``alloc_row``, ``bank_open`` (mask), ``bank_row`` (list), ``act_fire``, ``pre_fire``,
    ``prea_fire``, ``cmd_bank``, ``cmd_row``, ``e_bank``, ``e_row`` (lists)."""

    def after(bank: int, row: int, before: bool) -> int:
        h = before
        if x["act_fire"] and bank == x["cmd_bank"]:
            h = row == x["cmd_row"]
        if x["prea_fire"] or (x["pre_fire"] and bank == x["cmd_bank"]):
            h = False
        return int(h)

    out = [after(b, r, bool(h)) for h, b, r in zip(hit, x["e_bank"], x["e_row"], strict=True)]
    if x["alloc"]:
        b, r = x["alloc_bank"], x["alloc_row"]
        base = bool(x["bank_open"] >> b & 1) and x["bank_row"][b] == r
        out[x["alloc_idx"]] = after(b, r, base)
    return out


def hits_trace(inputs: list[dict[str, Any]], p: dict[str, Any]) -> list[int]:
    """``hit_vec`` (a mask) in each cycle for per-cycle inputs (:func:`hits_step`)."""
    hit, out = [0] * p["QUEUE_DEPTH"], []
    for x in inputs:
        out.append(sum(h << i for i, h in enumerate(hit)))
        hit = hits_step(hit, x)
    return out
