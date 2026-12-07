"""threshold_scan against model/topk_matvec.py::find_threshold: the testbench plays the
histogram's combinational read port from a golden histogram."""
from __future__ import annotations

import cocotb
import numpy as np
from agentsparse.flow.tb import Bench
from cocotb.triggers import FallingEdge, ReadOnly
from config import PARAMS
from topk_matvec import K, MAX_MAG, N_IN, find_threshold, histogram, magnitude


async def _scan(dut, hist) -> tuple[int, int, int]:
    """Run one scan; returns (thr, take, cycles from start to done)."""
    dut.start.value = 1
    cycles = 0
    while True:
        await ReadOnly()
        if cycles > 0 and int(dut.done.value):
            break
        await FallingEdge(dut.clk)
        dut.start.value = 0
        dut.rd_count.value = int(hist[int(dut.rd_bin.value)]) if int(dut.rd_bin.value) <= MAX_MAG else 0
        cycles += 1
        assert cycles < MAX_MAG + 8, "scan did not finish"
    thr, take = int(dut.thr.value), int(dut.take.value)
    await FallingEdge(dut.clk)
    return thr, take, cycles


@cocotb.test()
async def test_histograms(dut):
    bench = Bench(dut)
    await bench.start(idle={"start": 0, "rd_count": 0})
    rng = np.random.default_rng(7)
    cases = [np.zeros(N_IN, dtype=int), np.full(N_IN, -MAX_MAG), np.full(N_IN, 3)]
    for _ in range(6):
        cases.append(np.round(rng.standard_t(4, N_IN) * rng.uniform(2, 20)).clip(-MAX_MAG, MAX_MAG - 1))
    for x in cases:
        hist = histogram(magnitude(x.astype(int)))
        thr, take, scan = find_threshold(hist, K)
        assert await _scan(dut, hist) == (thr, take, scan + 1)
