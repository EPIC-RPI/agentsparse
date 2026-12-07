"""Golden model of ``rtl/mc_queue.sv``: the scheduler's window, a circular buffer
allocated and retired in arrival order, each entry with its decoded fields and its
return-buffer slot (whose low bits are the entry's index)."""

from __future__ import annotations

from typing import Any


class QueueModel:
    def __init__(self, p: dict[str, Any]) -> None:
        d = self.d = p["QUEUE_DEPTH"]
        self.mask = d - 1
        self.wait, self.done, self.touched = [0] * d, [0] * d, [0] * d
        self.bank, self.row, self.col, self.slot = [0] * d, [0] * d, [0] * d, [0] * d
        self.head = self.tail = self.count = 0

    def outputs(self, x: dict[str, int]) -> dict[str, Any]:
        h = self.head
        ready = self.count != self.d and bool(x["room"])
        return {"in_ready": int(ready), "alloc": int(bool(x["in_valid"]) and ready),
                "wait_vec": sum(w << i for i, w in enumerate(self.wait)),
                "e_bank": list(self.bank), "e_row": list(self.row), "e_col": list(self.col),
                "e_slot": list(self.slot), "head": h, "tail": self.tail,
                "after": sum(1 << e for e in range(self.d) if e >= h),
                "count": self.count, "retire": int(self.count != 0 and bool(self.done[h])),
                "col_first": int(not self.touched[x["col_idx"]]),
                "row_first": int(not self.touched[x["row_idx"]])}

    def step(self, x: dict[str, int]) -> None:
        o = self.outputs(x)
        if x["row_fire"]:
            self.touched[x["row_idx"]] = 1
        if x["col_fire"]:
            self.wait[x["col_idx"]] = 0
            self.touched[x["col_idx"]] = 1
        if x["done_valid"]:
            self.done[x["done_slot"] & self.mask] = 1
        if o["retire"]:
            self.done[self.head] = 0
        if o["alloc"]:
            t, reuse = self.tail, bool(x["in_reuse"])
            self.wait[t], self.done[t], self.touched[t] = int(not reuse), int(reuse), 0
            self.bank[t], self.row[t] = x["in_bank"], x["in_row"]
            self.col[t], self.slot[t] = x["in_col"], x["in_slot"]
        self.head = (self.head + o["retire"]) % self.d
        self.tail = (self.tail + o["alloc"]) % self.d
        self.count += o["alloc"] - o["retire"]


def queue_trace(inputs: list[dict[str, int]], p: dict[str, Any]) -> list[dict[str, Any]]:
    """Outputs in each cycle (before its edge) for per-cycle inputs: ``in_valid``,
    ``in_bank``, ``in_row``, ``in_col``, ``in_reuse``, ``in_slot``, ``room``, ``col_fire``,
    ``col_idx``, ``row_fire``, ``row_idx``, ``done_valid``, ``done_slot``. Entry fields
    are meaningful only for allocated entries."""
    m, out = QueueModel(p), []
    for x in inputs:
        out.append(m.outputs(x))
        m.step(x)
    return out
