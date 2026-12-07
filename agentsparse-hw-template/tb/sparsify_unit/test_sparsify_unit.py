"""sparsify_unit against model/sparsify.py::sparsify_stream, and its throughput.

Every expected value comes from the golden model (values from sparsify_stream, transfer
cycles from stage_timing, reset values from RESET_OUTPUTS), every size and threshold from
config.PARAMS. The throughput test streams TB_N_MAX elements with no gaps or stalls and
reports cycles per element and latency through agentsparse.flow.tb.report, which
`asp regress` turns into the sim_rtl record."""

from __future__ import annotations

import cocotb
import numpy as np
from agentsparse.flow.tb import Bench, pattern, report
from agentsparse.verify.cases import Cases
from cocotb.triggers import FallingEdge
from config import PARAMS
from sparsify import (
    DATA_MAX,
    DATA_MIN,
    RESET_COUNT,
    RESET_OUTPUTS,
    THRESH_MAX,
    kept_count,
    sparsify_stream,
    stage_timing,
)

IDLE = {"in_valid": 0, "in_data": 0, "out_ready": 0, "threshold": 0}
N = PARAMS["TB_N_MAX"]


async def _stream(dut, bench, values, threshold, *, idle_p=0.0, stall_p=0.0, seed=0,
                  gaps=None, stalls=None):
    dut.threshold.value = threshold
    start_count = dut.kept_count.value.to_unsigned()
    out, keep, _ = sparsify_stream(np.array(values), threshold)
    rng = np.random.default_rng(seed)
    first = bench.cycle()
    sender = cocotb.start_soon(bench.send("in", list(values), idle_p=idle_p, rng=rng,
                                          gaps=gaps))
    got, out_stamps = await bench.receive("out", len(values), fields=("data", "keep"),
                                          signed=("data",), stall_p=stall_p, rng=rng,
                                          stalls=stalls)
    in_stamps = await sender
    if gaps is not None or stalls is not None:
        want = stage_timing(len(values), gaps or [], stalls or [])
        got_t = ([c - first for c in in_stamps], [c - first for c in out_stamps])
        assert got_t == want, "transfer cycles differ from stage_timing"
    for i, item in enumerate(got):
        assert item["data"] == out[i], f"[{i}] x={values[i]}: data {item['data']} != {out[i]}"
        assert item["keep"] == int(keep[i]), f"[{i}] x={values[i]}: keep {item['keep']}"
    await FallingEdge(dut.clk)  # the counter includes the last transfer one cycle later
    want = kept_count(keep, start=start_count)
    assert dut.kept_count.value.to_unsigned() == want, "kept_count differs from the golden"
    return in_stamps, out_stamps


@cocotb.test()
async def test_edge_cases(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    await _stream(dut, bench, [0, 1, -1, 5, -5, 4, -4, DATA_MAX, DATA_MIN], 5)
    await _stream(dut, bench, [0, 7, -7, DATA_MIN], 0)


@cocotb.test()
async def test_random_with_gaps_and_stalls(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    rng = np.random.default_rng(7)
    values = [int(v) for v in rng.integers(DATA_MIN, DATA_MAX + 1, N)]
    await _stream(dut, bench, values, THRESH_MAX // 2, idle_p=0.3, stall_p=0.4, seed=11)


@cocotb.test()
async def test_backpressure_timing(dut):
    """Seeded gaps and stalls: bit-exact values, the count, and every transfer cycle."""
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    cases = Cases()
    for gap_p, stall_p in ((0.0, 0.5), (0.3, 0.4), (0.1, 0.8)):
        values = cases.values(width=PARAMS["DATA_W"], n=N, signed=True)
        await _stream(dut, bench, values, cases.rng.randint(0, THRESH_MAX),
                      gaps=pattern(cases.rng, 4 * N, gap_p),
                      stalls=pattern(cases.rng, 8 * N, stall_p))


@cocotb.test()
async def test_reset_mid_stream(dut):
    """Reset with an element held and kept elements counted: the outputs and the count go
    to their reset values, and the next stream (and its count) is bit-exact."""
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    cases = Cases()
    values = cases.values(width=PARAMS["DATA_W"], n=32, signed=True)
    stalls = [False] * 6 + [True] * 8 + pattern(cases.rng, 64, 0.5)

    async def job():
        return await _stream(dut, bench, values, 0, stalls=stalls)  # threshold 0 keeps all

    await bench.reset_mid_activity(job, after_cycles=10, inputs=IDLE,
                                   idle={**RESET_OUTPUTS, "kept_count": RESET_COUNT})


@cocotb.test()
async def test_throughput(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    rng = np.random.default_rng(9)
    n = N
    values = [int(v) for v in rng.integers(DATA_MIN, DATA_MAX + 1, n)]
    ins, outs = await _stream(dut, bench, values, THRESH_MAX // 2)
    # cycles from the first accepted input to the last output transfer
    report(cycles=outs[-1] - ins[0], elems=n, vectors=n, latency_cycles=outs[0] - ins[0])
