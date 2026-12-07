"""mac_lanes against model/topk_matvec.py::mac_columns: seeded columns with idle cycles."""
from __future__ import annotations

import cocotb
import numpy as np
from agentsparse.flow.tb import Bench
from cocotb.triggers import FallingEdge
from config import PARAMS
from topk_matvec import ACT_MAX, ACT_MIN, N_OUT, W_MAX, W_MIN, mac_columns, pack_column

ACT_W, W_W, ACC_W = PARAMS["ACT_W"], PARAMS["W_W"], PARAMS["ACC_W"]


def _lanes(packed: int) -> list[int]:
    out = []
    for i in range(N_OUT):
        v = (packed >> (i * ACC_W)) & ((1 << ACC_W) - 1)
        out.append(v - (1 << ACC_W) if v >> (ACC_W - 1) else v)
    return out


@cocotb.test()
async def test_columns(dut):
    bench = Bench(dut)
    await bench.start(idle={"clear": 0, "in_valid": 0, "in_x": 0, "in_col": 0})
    rng = np.random.default_rng(9)
    for n in (1, 5, 64):
        xs = rng.integers(ACT_MIN, ACT_MAX + 1, n)
        cols = rng.integers(W_MIN, W_MAX + 1, (N_OUT, n))
        if n == 1:
            xs[:], cols[:] = ACT_MIN, W_MIN  # the largest product
        dut.clear.value = 1
        await FallingEdge(dut.clk)
        dut.clear.value = 0
        for j in range(n):
            while rng.random() < 0.2:  # idle: in_x/in_col change but must not count
                dut.in_valid.value, dut.in_x.value = 0, int(rng.integers(0, 1 << ACT_W))
                await FallingEdge(dut.clk)
            dut.in_valid.value = 1
            dut.in_x.value = int(xs[j]) & ((1 << ACT_W) - 1)
            dut.in_col.value = pack_column(cols, j)
            await FallingEdge(dut.clk)
        dut.in_valid.value = 0
        await FallingEdge(dut.clk)  # latency 2: the last column is in acc now
        assert _lanes(int(dut.acc.value)) == [int(v) for v in mac_columns(xs, cols)]
