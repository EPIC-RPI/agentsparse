"""cocotb bench of rtl/asp_kth_scan.sv against model/asp_kth_scan.py: random histograms
(sparse, dense, one bin, empty) answered on the read port by the bench, k from 0 to past
the element count; thr, take and fewer from the golden, and the cycles from start to done
against ``scan_cycles``. Parameters from ASP_TB_PARAMS."""

import json
import os
import random

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly

from agentsparse.flow.tb import Bench, report, value_of
from agentsparse.harness.lib.model.asp_kth_scan import kth_scan, scan_cycles

P = json.loads(os.environ.get("ASP_TB_PARAMS", '{"N_BINS": 16, "CNT_W": 8}'))
N_BINS, CNT_W = int(P["N_BINS"]), int(P["CNT_W"])
CMAX = (1 << CNT_W) - 1


async def _answer(dut, state):
    """The histogram's read port: rd_count = hist[rd_bin], driven after each falling edge
    (rd_bin is a register output, stable there)."""
    while True:
        b = value_of(dut.rd_bin)
        dut.rd_count.value = state["hist"][b] if b < N_BINS else 0
        await FallingEdge(dut.clk)


async def _scan(dut, k):
    dut.start.value = 1
    dut.k.value = k
    await FallingEdge(dut.clk)
    dut.start.value = 0
    cycles = 1
    for _ in range(4 * N_BINS + 8):
        await ReadOnly()
        if value_of(dut.done):
            out = (value_of(dut.thr), value_of(dut.take), value_of(dut.fewer))
            await FallingEdge(dut.clk)
            return out, cycles
        await FallingEdge(dut.clk)
        cycles += 1
    raise AssertionError(f"no done for k={k}")


def _hists(r):
    lim = min(CMAX, 9)
    yield [0] * N_BINS
    yield [lim] + [0] * (N_BINS - 1)
    yield [0] * (N_BINS - 1) + [lim]
    yield [r.randint(0, lim) for _ in range(N_BINS)]
    for _ in range(6):
        h = [0] * N_BINS
        for _ in range(r.randint(1, 3)):
            h[r.randrange(N_BINS)] = r.randint(1, lim)
        yield h


@cocotb.test(timeout_time=5, timeout_unit="ms")  # a stuck handshake fails, not hangs
async def threshold_matches_golden(dut):
    bench = Bench(dut)
    await bench.start(idle={"start": 0, "k": 0, "rd_count": 0})
    assert (value_of(dut.done), value_of(dut.thr), value_of(dut.take)) == (0, 0, 0)
    state = {"hist": [0] * N_BINS}
    cocotb.start_soon(_answer(dut, state))
    r = random.Random(int(os.environ.get("ASP_SEED", "1")) * 13 + N_BINS)
    n = cyc = 0
    for h in _hists(r):
        state["hist"] = h
        total = sum(h)
        ks = sorted({0, 1, total, min(total + 1, CMAX), r.randint(0, max(total, 1))})
        for k in ks:
            if k > CMAX:
                continue
            got, cycles = await _scan(dut, k)
            want = kth_scan(h, k)
            assert got == (want[0], want[1], int(want[2])), f"hist {h} k {k}: {got} != {want}"
            assert cycles == scan_cycles(h, k), f"hist {h} k {k}: {cycles} cycles"
            for _ in range(r.randint(0, 2)):
                await FallingEdge(dut.clk)
            n += 1
            cyc += cycles
    report(cycles=cyc, elems=n, vectors=n, latency_cycles=N_BINS + 2)


@cocotb.test(timeout_time=5, timeout_unit="ms")  # a stuck handshake fails, not hangs
async def reset_mid_scan_ends_it(dut):
    bench = Bench(dut)
    await bench.start(idle={"start": 0, "k": 0, "rd_count": 0})
    state = {"hist": [0] * N_BINS}
    state["hist"][0] = 1  # everything in bin 0: the longest walk
    cocotb.start_soon(_answer(dut, state))
    dut.start.value = 1
    dut.k.value = 1
    await FallingEdge(dut.clk)
    dut.start.value = 0
    for _ in range(N_BINS // 2):
        await FallingEdge(dut.clk)
    dut.rst_n.value = 0
    await FallingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    for _ in range(N_BINS + 4):
        await ReadOnly()
        assert value_of(dut.done) == 0, "done after a reset in the middle of a scan"
        assert (value_of(dut.thr), value_of(dut.take), value_of(dut.fewer)) == (0, 0, 0)
        await FallingEdge(dut.clk)
    got, cycles = await _scan(dut, 1)  # and the next scan is right
    assert got == (0, 1, 0) and cycles == scan_cycles(state["hist"], 1)
