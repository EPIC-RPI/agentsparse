"""topk_select against model/topk_matvec.py::topk_select: the selected indices in order,
their values, and the cycles from start to done, on seeded vectors (uniform, tie-heavy,
all-equal, extremes) and, under --replay, on captured vectors."""
from __future__ import annotations

import sys
from pathlib import Path

import cocotb
import numpy as np
from agentsparse.bridge.tb import replay_vectors
from agentsparse.flow.tb import Bench
from cocotb.triggers import FallingEdge, ReadOnly
from config import PARAMS
from topk_matvec import ACT_MAX, ACT_MIN, MAX_MAG, N_IN, topk_select

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sync_ram import SyncRam  # noqa: E402

ACT_W = PARAMS["ACT_W"]
REPLAY = replay_vectors(n_in=N_IN)
REPLAY_SUBSET = 4  # the top-level testbench replays every vector


async def _run(dut, ram: SyncRam, x) -> None:
    sel, cycles = topk_select(x)
    ram.word = lambda a: int(x[a]) & ((1 << ACT_W) - 1)
    dut.start.value = 1
    got_idx, got_x, n = [], [], 0
    while True:
        await ReadOnly()
        if int(dut.sel_en.value):
            got_idx.append(int(dut.sel_idx.value))
            got_x.append(dut.sel_x.value.to_signed())
        if n > 0 and int(dut.done.value):
            break
        await FallingEdge(dut.clk)
        dut.start.value = 0
        n += 1
        assert n <= cycles, "done later than the model's cycle count"
    assert n == cycles, f"start to done {n} cycles, model {cycles}"
    assert got_idx == [int(s) for s in sel], "selection differs from the golden model"
    assert got_x == [int(x[s]) for s in sel]
    await FallingEdge(dut.clk)
    assert int(dut.busy.value) == 0


async def _start(dut) -> SyncRam:
    bench = Bench(dut)
    await bench.start(idle={"start": 0, "act_rd_data": 0})
    ram = SyncRam(dut, "act_rd_en", "act_rd_addr", "act_rd_data", lambda a: 0, ACT_W)
    cocotb.start_soon(ram.run())
    await FallingEdge(dut.clk)
    return ram


@cocotb.test()
async def test_seeded_vectors(dut):
    ram = await _start(dut)
    rng = np.random.default_rng(21)
    cases = [rng.integers(ACT_MIN, ACT_MAX + 1, N_IN),
             np.round(rng.standard_t(4, N_IN) * 6).clip(ACT_MIN, ACT_MAX).astype(int),
             np.full(N_IN, -3), np.zeros(N_IN, dtype=int), np.full(N_IN, ACT_MIN)]
    x = np.zeros(N_IN, dtype=int)
    x[rng.choice(N_IN, 3 * N_IN // 4, replace=False)] = rng.choice([-MAX_MAG, 1, -1, 2], 3 * N_IN // 4)
    cases.append(x)
    for x in cases:
        await _run(dut, ram, x)


@cocotb.test(skip=REPLAY is None)
async def test_replay_capture(dut):
    ram = await _start(dut)
    for i, vec in enumerate(REPLAY):
        if i == REPLAY_SUBSET:
            break
        await _run(dut, ram, vec["input_int"].astype(int))
