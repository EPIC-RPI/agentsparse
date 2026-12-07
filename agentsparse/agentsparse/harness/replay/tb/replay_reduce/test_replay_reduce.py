"""cocotb test of rtl/replay_reduce.sv against model/replay.py::reduce_chunks.

Seeded random rows of 1..5 chunks of products at the extremes of the product range, with
gaps in in_valid; every expected sum comes from the golden function. Parameters from
``ASP_REPLAY_PARAMS`` (JSON file).
"""

from __future__ import annotations

import json
import os
import random

import cocotb
import numpy as np
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from agentsparse.harness.replay.model import replay as golden

with open(os.environ["ASP_REPLAY_PARAMS"]) as _fh:
    P = json.load(_fh)
LANES, PW, ACC_W = int(P["LANES"]), int(P["PW"]), int(P["ACC_W"])


def _signed(raw: int, width: int) -> int:
    return raw - (1 << width) if raw >= 1 << (width - 1) else raw


@cocotb.test()
async def reduce_matches_golden(dut):
    rng = random.Random(4)
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    lo, hi = -(1 << (PW - 1)), (1 << (PW - 1)) - 1
    beats: list[tuple[bool, bool, int, np.ndarray]] = []  # (first, last, row, products)
    expected: list[tuple[int, int]] = []
    for row in range(60):
        n = rng.randint(1, 5)
        prods = np.array([[rng.choice((lo, hi, rng.randint(lo, hi))) for _ in range(LANES)]
                          for _ in range(n)])
        r = row % (1 << int(P["RES_AW"]))
        beats += [(k == 0, k == n - 1, r, prods[k]) for k in range(n)]
        expected.append((r, golden.reduce_chunks(prods, ACC_W)))
    got: list[tuple[int, int]] = []
    i = 0
    while len(got) < len(expected):
        await RisingEdge(dut.clk)
        await ReadOnly()
        if int(dut.res_valid.value):
            got.append((int(dut.res_row.value), _signed(int(dut.res_data.value), ACC_W)))
        await Timer(1, unit="ns")
        send = i < len(beats) and rng.random() < 0.8
        dut.in_valid.value = int(send)
        if send:
            first, last, r, prods = beats[i]
            dut.in_first.value, dut.in_last.value, dut.in_row.value = int(first), int(last), r
            dut.in_prod.value = golden.pack_words(prods[None, :], LANES, PW)[0]
            i += 1
    assert got == expected
