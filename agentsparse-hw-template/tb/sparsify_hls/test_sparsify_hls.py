"""sparsify_hls (the RTL Vitis HLS generated from hw/hls, in its wrapper) against
model/sparsify.py::sparsify_stream, and its throughput.

The same checks as the rtl flavor's sparsify_unit testbench, on the same ports, except
the transfer cycles: the generated pipeline's timing is csynth's, not a golden function's,
so this bench checks values, order, the count and the valid/ready contract (the protocol
monitor, and hw/fv/sparsify_hls_props.sv bound in as live assertions) under gaps and
stalls, and reports the cycles it measured. Every expected value comes from the golden
model, every size and threshold from config.PARAMS."""

from __future__ import annotations

import cocotb
import numpy as np
from agentsparse.flow.tb import Bench, pattern, report
from agentsparse.verify.cases import Cases
from cocotb.triggers import ClockCycles, FallingEdge
from config import PARAMS
from sparsify import (
    DATA_MAX,
    DATA_MIN,
    RESET_COUNT,
    THRESH_MAX,
    kept_count,
    sparsify_stream,
)

IDLE = {"in_valid": 0, "in_data": 0, "out_ready": 0, "threshold": 0}
# Outputs after reset: nothing offered and the count at zero. The data and keep bits of an
# idle AXI-stream register slice are not reset (Vitis resets control state only), so they
# are not part of the reset contract of the generated unit.
RESET_OUTPUTS_HLS = {"out_valid": 0}
N = PARAMS["TB_N_MAX"]
SETTLE = 8  # cycles after the last output for kept_count to show it (pipeline depth bound)


async def _stream(dut, bench, values, threshold, *, idle_p=0.0, stall_p=0.0, seed=0,
                  gaps=None, stalls=None):
    dut.threshold.value = threshold
    start_count = dut.kept_count.value.to_unsigned()
    out, keep, _ = sparsify_stream(np.array(values), threshold)
    rng = np.random.default_rng(seed)
    sender = cocotb.start_soon(bench.send("in", list(values), idle_p=idle_p, rng=rng,
                                          gaps=gaps))
    got, out_stamps = await bench.receive("out", len(values), fields=("data", "keep"),
                                          signed=("data",), stall_p=stall_p, rng=rng,
                                          stalls=stalls)
    in_stamps = await sender
    for i, item in enumerate(got):
        assert item["data"] == out[i], f"[{i}] x={values[i]}: data {item['data']} != {out[i]}"
        assert item["keep"] == int(keep[i]), f"[{i}] x={values[i]}: keep {item['keep']}"
    await ClockCycles(dut.clk, SETTLE)
    await FallingEdge(dut.clk)
    want = kept_count(keep, start=start_count)
    assert dut.kept_count.value.to_unsigned() == want, "kept_count differs from the golden"
    return in_stamps, out_stamps


@cocotb.test()
async def test_edge_cases(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    await _stream(dut, bench, [0, 1, -1, 5, -5, 4, -4, DATA_MAX, DATA_MIN], 5)
    await _stream(dut, bench, [0, 7, -7, DATA_MIN], 0)
    await _stream(dut, bench, [DATA_MAX, -DATA_MAX, DATA_MIN, 0, THRESH_MAX - 1], THRESH_MAX)


@cocotb.test()
async def test_random_with_gaps_and_stalls(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    rng = np.random.default_rng(7)
    values = [int(v) for v in rng.integers(DATA_MIN, DATA_MAX + 1, N)]
    await _stream(dut, bench, values, THRESH_MAX // 2, idle_p=0.3, stall_p=0.4, seed=11)


@cocotb.test()
async def test_seeded_backpressure(dut):
    """Seeded gap and stall patterns: bit-exact values and the count."""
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
    """Reset with elements held in the pipeline and kept elements counted: nothing is
    offered and the count is zero, and the next stream (and its count) is bit-exact."""
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    cases = Cases()
    values = cases.values(width=PARAMS["DATA_W"], n=32, signed=True)
    stalls = [False] * 6 + [True] * 8 + pattern(cases.rng, 64, 0.5)

    async def job():
        return await _stream(dut, bench, values, 0, stalls=stalls)  # threshold 0 keeps all

    await bench.reset_mid_activity(job, after_cycles=10, inputs=IDLE,
                                   idle={**RESET_OUTPUTS_HLS, "kept_count": RESET_COUNT})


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
