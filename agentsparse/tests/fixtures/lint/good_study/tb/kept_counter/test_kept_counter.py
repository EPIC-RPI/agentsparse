"""cocotb testbench for kept_counter: every expected value comes from model/sparsify.py."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import RisingEdge, Timer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "model"))
from sparsify import count_kept  # noqa: E402


async def reset(dut) -> None:
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    dut.clear.value = 0
    dut.in_valid.value = 0
    dut.in_ready.value = 0
    dut.in_keep.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1


@cocotb.test()
async def random_stream_with_clears(dut):
    await reset(dut)
    rng = random.Random(2)
    kept: list[bool] = []  # keep flags of the transfers since the last clear
    for cycle in range(3000):
        valid, ready, keep = (rng.random() < 0.7 for _ in range(3))
        clear = rng.random() < 0.01
        dut.in_valid.value, dut.in_ready.value, dut.in_keep.value = valid, ready, keep
        dut.clear.value = clear
        await RisingEdge(dut.clk)
        if clear:
            kept = []
        elif valid and ready:
            kept.append(keep)
        await Timer(1, unit="ns")  # the registered count settles just after the edge
        assert int(dut.count.value) == count_kept(kept), f"cycle {cycle}"
