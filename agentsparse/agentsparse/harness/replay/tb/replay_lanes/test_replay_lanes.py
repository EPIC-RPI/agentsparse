"""cocotb test of rtl/replay_lanes.sv against model/replay.py::lane_products.

Seeded random chunks, tags and gaps in in_valid; every expected product comes from the
golden function with the cell's twin. Checks order, tags and the latency 2 + LATENCY.
Parameters from ``ASP_REPLAY_PARAMS`` (JSON file, cell sidecar in ``CELL``).
"""

from __future__ import annotations

import json
import os
import random

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from agentsparse.harness import cells
from agentsparse.harness.replay.model import replay as golden

with open(os.environ["ASP_REPLAY_PARAMS"]) as _fh:
    P = json.load(_fh)
CELL = cells.load(P["CELL"], P.get("CELL_PARAMS"))  # the cell at the run's point
LANES, W, PW = int(P["LANES"]), int(P["W"]), int(P["PW"])


def _unpack(word: int, n: int, width: int) -> np.ndarray:
    vals = [(word >> (i * width)) & ((1 << width) - 1) for i in range(n)]
    return np.array([v - (1 << width) if v >= 1 << (width - 1) else v for v in vals])


@cocotb.test()
async def lanes_match_golden(dut):
    rng = random.Random(3)
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    lo, hi = CELL.input_range("a")
    sent: list[tuple[int, tuple[int, int, int], np.ndarray]] = []
    checked = 0
    for cycle in range(1, 401):
        await RisingEdge(dut.clk)
        await ReadOnly()
        if int(dut.out_valid.value):
            when, tag, want = sent[checked]
            assert cycle - when == 2 + CELL.latency, f"item {checked}: latency"
            got_tag = (int(dut.out_first.value), int(dut.out_last.value),
                       int(dut.out_row.value))
            assert got_tag == tag, f"item {checked}: tag {got_tag} != {tag}"
            got = _unpack(int(dut.out_prod.value), LANES, PW)
            assert (got == want).all(), f"item {checked}: products {got} != {want}"
            checked += 1
        await Timer(1, unit="ns")
        valid = rng.random() < 0.7
        dut.in_valid.value = int(valid)
        act = np.array([rng.randint(lo, hi) for _ in range(LANES)])
        wt = np.array([rng.randint(lo, hi) for _ in range(LANES)])
        tag = (rng.getrandbits(1), rng.getrandbits(1), rng.getrandbits(int(P["RES_AW"])))
        dut.in_first.value, dut.in_last.value, dut.in_row.value = tag
        dut.in_act.value = golden.pack_words(act[None, :], LANES, W)[0]
        dut.in_wt.value = golden.pack_words(wt[None, :], LANES, W)[0]
        if valid:
            sent.append((cycle, tag, golden.lane_products(CELL.numerical, act, wt)))
    assert checked > 200, f"only {checked} items checked"
