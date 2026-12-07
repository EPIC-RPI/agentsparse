"""Golden models of the scheduler: ``rtl/mc_first_set.sv``, ``rtl/mc_pick_oldest.sv`` and
``rtl/mc_sched.sv`` (stage P of the pipelined scheduler).

FR-FCFS (Rixner et al., ISCA 2000; Ramulator 2.1 ``scheduler/impl/frfcfs.cpp``): among the
waiting entries whose next command will be legal **next cycle** (the timers' predictions,
which assume the commands issuing now do issue), the oldest RD (a row hit) and the oldest
row command (ACT or PRE); FCFS: only the oldest waiting entry may issue. Two guards keep
the oldest from starving: no PRE to a bank some waiting entry hits unless the oldest asks,
and no RD to the bank the oldest entry waits to precharge (both on facts a cycle old,
``model/policy.py``). The entry whose RD issues now is not picked again.

Why no constraint is ever violated: a pick is made on exact next-cycle predictions
(``mc_timer.ok_next``; a prediction can only be pessimistic, when a pending command does
not issue), and stage I (``model/cmd.py``) issues it only if it is legal on the state of
that cycle. Why nothing starves: :func:`oldest_wait_bound`.
"""

from __future__ import annotations

from typing import Any


def first_set(req: int, n: int) -> tuple[bool, int]:
    """``(found, idx)`` of the lowest set bit of the ``n``-bit ``req`` (idx 0 if none)."""
    for i in range(n):
        if req >> i & 1:
            return True, i
    return False, 0


def pick_oldest(req: int, head: int, depth: int) -> tuple[bool, int]:
    """``(found, idx)``: the first set bit of ``req`` at or after ``head``, going round."""
    for k in range(depth):
        i = (head + k) % depth
        if req >> i & 1:
            return True, i
    return False, head  # idx is the head when nothing is found (the RTL's value)


def schedule(s: dict[str, Any], p: dict[str, Any]) -> dict[str, int]:
    """Stage P's registered picks for the next cycle. ``s``: ``wait_vec``, ``hit_vec``
    (masks), ``e_bank``, ``e_row``, ``e_col``, ``e_slot`` (lists), ``head``; next-cycle
    legality ``bank_open_n``, ``bank_act_ok_n``, ``bank_rd_ok_n``, ``bank_pre_ok_n``,
    ``act_ok_bg_n``, ``rd_ok_bg_n`` (masks); guards ``hit_waiting`` (mask), ``old_valid``,
    ``old_idx``, ``old_bank``, ``old_conflict``; ``block``; and the RD pick issuing now,
    ``issuing_v`` / ``issuing_idx``."""
    d = p["QUEUE_DEPTH"]

    def bit(mask: int, i: int) -> bool:
        return bool(mask >> i & 1)

    col_req = row_req = 0
    act = [False] * d
    for e in range(d):
        b = s["e_bank"][e]
        g = b >> p["BA_W"]
        waiting = bit(s["wait_vec"], e) and not (s["issuing_v"] and s["issuing_idx"] == e)
        old = bool(s["old_valid"]) and s["old_idx"] == e
        hit = bit(s["hit_vec"], e)
        col_c = (waiting and hit and bit(s["bank_rd_ok_n"], b) and bit(s["rd_ok_bg_n"], g)
                 and not (s["old_conflict"] and b == s["old_bank"]))
        act[e] = (waiting and not bit(s["bank_open_n"], b) and bit(s["bank_act_ok_n"], b)
                  and bit(s["act_ok_bg_n"], g))
        pre_c = (waiting and bit(s["bank_open_n"], b) and not hit and bit(s["bank_pre_ok_n"], b)
                 and (not bit(s["hit_waiting"], b) or old))
        mine = not s["block"] and (bool(p["FRFCFS"]) or old)
        col_req |= int(mine and col_c) << e
        row_req |= int(mine and (act[e] or pre_c)) << e
    cv, ci = pick_oldest(col_req, s["head"], d)
    rv, ri = pick_oldest(row_req, s["head"], d)
    return {"col_v": int(cv), "col_idx": ci, "col_bank": s["e_bank"][ci],
            "col_col": s["e_col"][ci], "col_slot": s["e_slot"][ci], "row_v": int(rv),
            "row_idx": ri, "row_bank": s["e_bank"][ri],
            "row_row": s["e_row"][ri]}


def oldest_wait_bound(p: dict[str, Any]) -> int:
    """Cycles the oldest waiting request can wait for its RD at most (the starvation
    check in ``sim/test_mc_top.py`` asserts it). Once a request is the oldest waiting one
    it stays so until its RD issues; the guards reach the picks within 2 cycles; then
    its bank closes (RAS, RTP), reopens (RP, RC, RRD, FAW), opens its row (RCD) and its RD
    waits for the bus (CCD), each step won by the oldest entry whenever it is legal and
    lost at most every other cycle on a single command bus; one refresh may come in
    between (RAS + RP + RFC). The bound does not depend on the queue depth."""
    t = p
    steps = (t["T_RAS"] + t["T_RTP"] + t["T_RP"] + t["T_RC"] + t["T_RRD_L"] + t["T_FAW"]
             + t["T_RCD"] + t["T_CCD_L"] + 4 * 2)  # + a pick and an issue cycle per step
    return 2 * steps + t["T_RAS"] + t["T_RP"] + t["T_RFC"] + 2
