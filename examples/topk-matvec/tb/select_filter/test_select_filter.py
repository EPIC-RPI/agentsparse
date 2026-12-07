"""select_filter against model/topk_matvec.py::select_keep: seeded magnitude streams with
idle cycles, thresholds from real-shaped vectors, many ties."""
from __future__ import annotations

import cocotb
import numpy as np
from agentsparse.flow.tb import Bench
from cocotb.triggers import FallingEdge, ReadOnly
from topk_matvec import MAX_MAG, select_keep


@cocotb.test()
async def test_streams(dut):
    bench = Bench(dut)
    await bench.start(idle={"clear": 0, "thr": 0, "take": 0, "in_valid": 0, "in_mag": 0})
    rng = np.random.default_rng(5)
    cases = [(np.array([4, 7, 4, 4, 9, 4]), 4, 2), (np.zeros(40, dtype=int), 0, 13),
             (np.full(30, MAX_MAG), MAX_MAG, 30)]
    for _ in range(8):
        mags = np.minimum(np.abs(np.round(rng.standard_t(4, 300) * 5)), MAX_MAG).astype(int)
        thr = int(rng.choice(mags))
        cases.append((mags, thr, int(rng.integers(0, np.sum(mags == thr) + 1))))
    for mags, thr, take in cases:
        expected = select_keep(mags, thr, take)
        dut.thr.value, dut.take.value, dut.clear.value = thr, take, 1
        await FallingEdge(dut.clk)
        dut.clear.value = 0
        got = []
        for m in mags:
            while rng.random() < 0.25:  # idle: never keep, never count a tie
                dut.in_valid.value, dut.in_mag.value = 0, thr
                await ReadOnly()
                assert int(dut.keep.value) == 0
                await FallingEdge(dut.clk)
            dut.in_valid.value, dut.in_mag.value = 1, int(m)
            await ReadOnly()
            got.append(bool(int(dut.keep.value)))
            await FallingEdge(dut.clk)
        dut.in_valid.value = 0
        assert got == [bool(e) for e in expected]
