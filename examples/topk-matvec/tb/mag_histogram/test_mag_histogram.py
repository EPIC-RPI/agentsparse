"""mag_histogram against model/topk_matvec.py::histogram: seeded streams with gaps."""
from __future__ import annotations

import cocotb
import numpy as np
from agentsparse.flow.tb import Bench
from cocotb.triggers import FallingEdge, Timer
from config import PARAMS
from topk_matvec import MAX_MAG, histogram

N_BINS = PARAMS["N_BINS"]


async def _stream(dut, mags, rng) -> None:
    dut.clear.value = 1
    await FallingEdge(dut.clk)
    dut.clear.value = 0
    for m in mags:
        while rng.random() < 0.2:  # idle cycle: in_mag changes but must not count
            dut.in_valid.value, dut.in_mag.value = 0, int(rng.integers(0, MAX_MAG + 1))
            await FallingEdge(dut.clk)
        dut.in_valid.value, dut.in_mag.value = 1, int(m)
        await FallingEdge(dut.clk)
    dut.in_valid.value = 0
    await FallingEdge(dut.clk)


async def _read_all(dut) -> list[int]:
    got = []
    for b in range(N_BINS):
        dut.rd_bin.value = b
        await Timer(1, unit="ns")
        got.append(int(dut.rd_count.value))
    await FallingEdge(dut.clk)  # back on the drive phase, or the next clear is missed
    return got


@cocotb.test()
async def test_random_streams(dut):
    bench = Bench(dut)
    await bench.start(idle={"clear": 0, "in_valid": 0, "in_mag": 0, "rd_bin": 0})
    rng = np.random.default_rng(3)
    for case in range(4):
        n = int(rng.integers(50, 400))
        if case == 0:
            mags = rng.integers(0, MAX_MAG + 1, n)  # uniform
        elif case == 1:
            mags = np.minimum(np.abs(np.round(rng.standard_t(4, n) * 6)), MAX_MAG).astype(int)
        else:
            mags = rng.choice([0, 1, MAX_MAG - 1, MAX_MAG], n)  # edges, many repeats
        await _stream(dut, mags, rng)
        assert await _read_all(dut) == [int(c) for c in histogram(mags)]
