"""Golden model of ``rtl/mc_refresh.sv``: all-bank refresh every REFI cycles."""

from __future__ import annotations

from typing import Any


def refresh_trace(inputs: list[dict[str, int]], p: dict[str, Any]) -> list[dict[str, int]]:
    """Outputs (``busy``, ``cmd_valid``, ``cmd_ref``) in each cycle for per-cycle inputs
    ``bank_open``, ``bank_pre_ok``, ``bank_act_ok`` (bit masks) and ``ref_ok``."""
    full = (1 << p["NB"]) - 1
    state, left, out = "IDLE", p["T_REFI"] - 1, []
    for x in inputs:
        due = bool(p["REFRESH_EN"]) and left == 0
        left = p["T_REFI"] - 1 if left == 0 else left - 1
        any_open = x["bank_open"] != 0
        all_pre_ok = ((~x["bank_open"] | x["bank_pre_ok"]) & full) == full
        all_act_ok = x["bank_act_ok"] == full
        o = {"busy": int(state != "IDLE"), "cmd_valid": 0, "cmd_ref": 0}
        nxt = state
        if state == "IDLE" and due:
            nxt = "CLOSE"
        elif state == "CLOSE":
            if not any_open:
                nxt = "WAIT"
            elif all_pre_ok:
                o["cmd_valid"], nxt = 1, "WAIT"
        elif state == "WAIT" and all_act_ok and x["ref_ok"]:
            o["cmd_valid"], o["cmd_ref"], nxt = 1, 1, "IDLE"
        out.append(o)
        state = nxt
    return out
