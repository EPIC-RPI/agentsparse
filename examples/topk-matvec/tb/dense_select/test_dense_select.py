"""dense_select against model/topk_matvec.py::dense_select: every index in order, its
value, and the cycles from start to done."""
from __future__ import annotations

import sys
from pathlib import Path

import cocotb
import numpy as np
from agentsparse.flow.tb import Bench
from cocotb.triggers import FallingEdge, ReadOnly
from config import PARAMS
from topk_matvec import ACT_MAX, ACT_MIN, N_IN, dense_select

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sync_ram import SyncRam  # noqa: E402

ACT_W = PARAMS["ACT_W"]


@cocotb.test()
async def test_vectors(dut):
    bench = Bench(dut)
    await bench.start(idle={"start": 0, "act_rd_data": 0})
    ram = SyncRam(dut, "act_rd_en", "act_rd_addr", "act_rd_data", lambda a: 0, ACT_W)
    cocotb.start_soon(ram.run())
    await FallingEdge(dut.clk)
    rng = np.random.default_rng(4)
    for _ in range(2):
        x = rng.integers(ACT_MIN, ACT_MAX + 1, N_IN)
        sel, cycles = dense_select(x)
        ram.word = lambda a, x=x: int(x[a]) & ((1 << ACT_W) - 1)
        dut.start.value = 1
        got, n = [], 0
        while True:
            await ReadOnly()
            if int(dut.sel_en.value):
                got.append((int(dut.sel_idx.value), dut.sel_x.value.to_signed()))
            if n > 0 and int(dut.done.value):
                break
            await FallingEdge(dut.clk)
            dut.start.value = 0
            n += 1
            assert n <= cycles
        assert n == cycles
        assert got == [(int(s), int(x[s])) for s in sel]
        await FallingEdge(dut.clk)
