"""Golden model of ``rtl/mc_policy.sv``: the starvation guards' facts (registered: the
module shows in cycle t+1 what this function says of cycle t)."""

from __future__ import annotations

from typing import Any

from .sched import pick_oldest


def policy(s: dict[str, Any], p: dict[str, Any]) -> dict[str, int]:
    """From ``wait_vec``, ``hit_vec``, ``bank_open`` (masks), ``e_bank`` (list), ``head``:
    ``hit_waiting`` (per bank, a mask), ``old_valid``, ``old_idx``, ``old_bank``,
    ``old_conflict``."""
    d = p["QUEUE_DEPTH"]
    hw = 0
    for e in range(d):
        if s["wait_vec"] >> e & 1 and s["hit_vec"] >> e & 1:
            hw |= 1 << s["e_bank"][e]
    found, old = pick_oldest(s["wait_vec"], s["head"], d)
    bank = s["e_bank"][old]
    conflict = found and bool(s["bank_open"] >> bank & 1) and not s["hit_vec"] >> old & 1
    return {"hit_waiting": hw, "old_valid": int(found), "old_idx": old, "old_bank": bank,
            "old_conflict": int(conflict)}
