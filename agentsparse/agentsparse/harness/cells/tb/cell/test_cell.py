"""cocotb test of one cell against its twin, on every input pair (8x8: 65,536).

The cell comes from ``ASP_CELL`` (path of its sidecar), at the parameter point in
``ASP_CELL_PARAMS`` (JSON, optional; the Makefile sets the same values on the module with
``-G``); every expected value comes from
the twin (``cells.load(...).numerical``), never from this file. Works for both cell forms:
combinational (drive, settle, read) and pipelined (one pair per cycle, results collected
on ``out_valid``, which must follow ``in_valid`` by exactly ``LATENCY`` cycles). The summary
goes to ``ASP_TB_OUT`` as JSON so the caller can record how many pairs were checked.
"""

from __future__ import annotations

import json
import os

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from agentsparse.harness import cells

CELL = cells.load(os.environ["ASP_CELL"],
                  json.loads(os.environ.get("ASP_CELL_PARAMS") or "{}"))
MAX_EXAMPLES = 10


def _signed(raw: int, width: int) -> int:
    return raw - (1 << width) if CELL.signed and raw >= 1 << (width - 1) else raw


def _summary(a: np.ndarray, b: np.ndarray, got: np.ndarray) -> dict:
    want = np.asarray(CELL.numerical(a, b), dtype=np.int64)
    bad = np.flatnonzero(got != want)
    examples = [{"a": int(a[i]), "b": int(b[i]), "rtl": int(got[i]), "twin": int(want[i])}
                for i in bad[:MAX_EXAMPLES]]
    out = {"cell": CELL.name, "params": CELL.point, "vectors": int(a.size),
           "mismatches": int(bad.size),
           "examples": examples}
    path = os.environ.get("ASP_TB_OUT")
    if path:
        with open(path, "w") as fh:
            json.dump(out, fh, indent=1)
    return out


@cocotb.test()
async def twin_matches_rtl_on_every_pair(dut):
    assert len(dut.y) == CELL.w_y, f"y is {len(dut.y)} bits, sidecar says {CELL.w_y}"
    a, b = cells.all_pairs(CELL)
    mask_a, mask_b = (1 << CELL.w_a) - 1, (1 << CELL.w_b) - 1
    got = np.zeros(a.size, dtype=np.int64)
    if CELL.combinational:
        for i in range(a.size):
            dut.a.value = int(a[i]) & mask_a
            dut.b.value = int(b[i]) & mask_b
            await Timer(1, unit="ns")
            got[i] = _signed(int(dut.y.value), CELL.w_y)
    else:
        cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
        dut.rst_n.value = 0
        dut.in_valid.value = 0
        dut.a.value = 0
        dut.b.value = 0
        for _ in range(3):
            await RisingEdge(dut.clk)
        dut.rst_n.value = 1
        issued = received = cycle = 0
        issue_cycle: list[int] = []
        while received < a.size:
            await RisingEdge(dut.clk)
            cycle += 1
            await ReadOnly()
            if int(dut.out_valid.value):
                lat = cycle - issue_cycle[received]
                assert lat == CELL.latency, f"pair {received}: out_valid after {lat} cycles"
                got[received] = _signed(int(dut.y.value), CELL.w_y)
                received += 1
            await Timer(1, unit="ns")  # leave the read-only phase before driving
            if issued < a.size:
                dut.in_valid.value = 1
                dut.a.value = int(a[issued]) & mask_a
                dut.b.value = int(b[issued]) & mask_b
                issue_cycle.append(cycle)
                issued += 1
            else:
                dut.in_valid.value = 0
    summ = _summary(a, b, got)
    assert summ["mismatches"] == 0, f"{summ['mismatches']} mismatches, e.g. {summ['examples']}"
