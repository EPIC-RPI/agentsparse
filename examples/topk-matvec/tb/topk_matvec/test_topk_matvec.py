"""topk_matvec against model/topk_matvec.py::topk_matvec and ::vector_cycles: the
accumulators, the weight columns read (addresses, order, count) and the cycles from start
to done, back to back, on seeded vectors and, under --replay, on every captured vector.
The back-to-back tests report cycles, columns and weight bytes per vector."""
from __future__ import annotations

import sys
from pathlib import Path

import cocotb
import numpy as np
from agentsparse.bridge.tb import replay_vectors
from agentsparse.flow.tb import Bench, report
from cocotb.triggers import FallingEdge
from config import PARAMS
from topk_matvec import (ACT_MAX, ACT_MIN, N_IN, N_OUT, W_MAX, W_MIN, pack_column,
                         topk_matvec, vector_cycles)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sync_ram import SyncRam  # noqa: E402

ACT_W, W_W, ACC_W = PARAMS["ACT_W"], PARAMS["W_W"], PARAMS["ACC_W"]
REPLAY = replay_vectors(rows=N_OUT, n_in=N_IN)


def _lanes(packed: int) -> list[int]:
    out = []
    for i in range(N_OUT):
        v = (packed >> (i * ACC_W)) & ((1 << ACC_W) - 1)
        out.append(v - (1 << ACC_W) if v >> (ACC_W - 1) else v)
    return out


class Unit:
    def __init__(self, dut) -> None:
        self.dut = dut
        self.act = SyncRam(dut, "act_rd_en", "act_rd_addr", "act_rd_data", lambda a: 0, ACT_W)
        self.col = SyncRam(dut, "col_req", "col_addr", "col_data", lambda a: 0, N_OUT * W_W, 7)
        self.cycles = self.vectors = self.columns = self.preamble = 0
        self.latency = 0

    async def start(self) -> None:
        await Bench(self.dut).start(idle={"start": 0, "act_rd_data": 0, "col_data": 0})
        cocotb.start_soon(self.act.run())
        cocotb.start_soon(self.col.run())
        await FallingEdge(self.dut.clk)

    def weights(self, w) -> None:
        words = [pack_column(w, j) for j in range(N_IN)]
        self.col.word = lambda a: words[a]

    async def run(self, x, w, poke_start: int | None = None) -> None:
        """One job, bit-exact; busy must stay high from start to done. With poke_start,
        start is pulsed again that many cycles in, and must be ignored."""
        dut = self.dut
        y, sel, n_cols = topk_matvec(x, w)
        expected_cycles = vector_cycles(x)
        self.act.word = lambda a: int(x[a]) & ((1 << ACT_W) - 1)
        self.col.reads = []
        count0 = int(dut.cols_read.value)
        dut.start.value = 1
        n, first_col = 0, None
        while n == 0 or not int(dut.done.value):
            await FallingEdge(dut.clk)
            dut.start.value = 1 if poke_start is not None and n + 1 == poke_start else 0
            n += 1
            assert int(dut.busy.value) == 1, f"busy low {n} cycles into the job"
            if first_col is None and int(dut.col_req.value):
                first_col = n
            assert n <= expected_cycles, "done later than the model's cycle count"
        assert n == expected_cycles, f"start to done {n} cycles, model {expected_cycles}"
        assert self.col.reads == [int(s) for s in sel], "columns read differ from the selection"
        assert int(dut.cols_read.value) - count0 == n_cols
        assert _lanes(int(dut.out_acc.value)) == [int(v) for v in y], "y differs from the model"
        await FallingEdge(dut.clk)  # busy drops; the next start is accepted here
        assert int(dut.busy.value) == 0
        self.cycles += n + 1
        self.vectors += 1
        self.columns += n_cols
        self.preamble += first_col if first_col is not None else n
        self.latency = max(self.latency, n)

    async def reset_during_job(self, x, cycles: int) -> None:
        """Start a job, pull rst_n low `cycles` later for two cycles, and require every
        output to be idle after reset (Verilator zero-initialises flip-flops, so a missing
        reset only shows as state left over from the interrupted job)."""
        dut = self.dut
        self.act.word = lambda a: int(x[a]) & ((1 << ACT_W) - 1)
        dut.start.value = 1
        await FallingEdge(dut.clk)
        dut.start.value = 0
        for _ in range(cycles):
            await FallingEdge(dut.clk)
        dut.rst_n.value = 0
        await FallingEdge(dut.clk)
        await FallingEdge(dut.clk)
        dut.rst_n.value = 1
        for _ in range(3):
            assert int(dut.busy.value) == 0 and int(dut.done.value) == 0, "busy/done after reset"
            assert int(dut.act_rd_en.value) == 0 and int(dut.col_req.value) == 0, "reads after reset"
            assert int(dut.cols_read.value) == 0, "cols_read not reset"
            assert int(dut.out_acc.value) == 0, "accumulators not reset"
            await FallingEdge(dut.clk)

    def report(self) -> None:
        cols = self.columns / self.vectors
        report(cycles=self.cycles, elems=self.vectors * N_IN, vectors=self.vectors,
               latency_cycles=self.latency,
               cycles_per_vector=(round(self.cycles / self.vectors, 2), "cycles"),
               columns_read=(round(cols, 2), "count"),
               bytes_read=round(cols * N_OUT * W_W / 8, 2),
               column_fraction=(round(cols / N_IN, 6), "fraction"),
               # cycles from start to the first column request: the part of the selector
               # that cannot overlap with column fetches (pass 1 and the scan)
               preamble_cycles=(round(self.preamble / self.vectors, 2), "cycles"))


def _rand(rng, ties: bool):
    if ties:
        x = np.round(rng.standard_t(4, N_IN) * 6).clip(ACT_MIN, ACT_MAX).astype(int)
        x[rng.integers(0, N_IN, N_IN // 4)] = 0
    else:
        x = rng.integers(ACT_MIN, ACT_MAX + 1, N_IN)
    return x


@cocotb.test()
async def test_seeded_back_to_back(dut):
    unit = Unit(dut)
    await unit.start()
    rng = np.random.default_rng(11)
    w = rng.integers(W_MIN, W_MAX + 1, (N_OUT, N_IN))
    unit.weights(w)
    for i in range(6):
        # a second start inside the job (pass 1, scan, pass 2) must change nothing
        poke = (None, 3, N_IN + 2, N_IN + 140)[i] if i < 4 else None
        await unit.run(_rand(rng, ties=i % 2 == 1), w, poke_start=poke)
    if REPLAY is None:  # the replay test reports instead when real vectors are given
        unit.report()


@cocotb.test()
async def test_extremes(dut):
    unit = Unit(dut)
    await unit.start()
    unit.weights(np.full((N_OUT, N_IN), W_MIN))
    await unit.run(np.full(N_IN, ACT_MIN), np.full((N_OUT, N_IN), W_MIN))
    await unit.run(np.zeros(N_IN, dtype=int), np.full((N_OUT, N_IN), W_MIN))
    w = np.full((N_OUT, N_IN), W_MAX)
    unit.weights(w)
    await unit.run(np.full(N_IN, ACT_MAX), w)


@cocotb.test()
async def test_reset_mid_job(dut):
    """Reset in each phase (pass 1, scan, pass 2, MAC tail); the next job is bit-exact."""
    unit = Unit(dut)
    await unit.start()
    rng = np.random.default_rng(13)
    w = rng.integers(W_MIN, W_MAX + 1, (N_OUT, N_IN))
    unit.weights(w)
    x = _rand(rng, ties=True)
    full = vector_cycles(x)
    for at in (N_IN // 2, N_IN + 3, full - N_IN // 2, full - 2):
        await unit.reset_during_job(_rand(rng, ties=False), max(1, min(at, full - 2)))
        await unit.run(x, w)


@cocotb.test(skip=REPLAY is None)
async def test_replay_capture(dut):
    unit = Unit(dut)
    await unit.start()
    w = REPLAY["weight_int"].astype(int)
    unit.weights(w)
    for vec in REPLAY:
        await unit.run(vec["input_int"].astype(int), w)
    unit.report()
