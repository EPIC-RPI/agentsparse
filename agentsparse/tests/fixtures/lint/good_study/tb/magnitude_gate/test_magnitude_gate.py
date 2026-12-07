"""cocotb testbench for magnitude_gate: every expected value comes from model/sparsify.py."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import Timer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "model"))
from config import PARAMS  # noqa: E402
from sparsify import DATA_MAX, DATA_MIN, THRESH_MAX, gate  # noqa: E402

DATA_W = PARAMS["DATA_W"]
MASK = (1 << DATA_W) - 1


def signed(value: int) -> int:
    return value - (1 << DATA_W) if value >> (DATA_W - 1) else value


async def check(dut, x: int, threshold: int) -> None:
    dut.in_data.value = x & MASK
    dut.threshold.value = threshold
    await Timer(1, unit="ns")
    want_y, want_keep = gate(x, threshold)
    got_y, got_keep = signed(int(dut.out_data.value)), bool(int(dut.keep.value))
    assert (got_y, got_keep) == (want_y, want_keep), f"x={x} thr={threshold}"


@cocotb.test()
async def edge_cases(dut):
    for x in (0, 1, -1, 4, -4, 5, -5, DATA_MAX, DATA_MIN):
        for threshold in (0, 1, 5, THRESH_MAX):
            await check(dut, x, threshold)


@cocotb.test()
async def random_values(dut):
    rng = random.Random(1)
    for _ in range(2000):
        await check(dut, rng.randint(DATA_MIN, DATA_MAX), rng.randint(0, THRESH_MAX))
