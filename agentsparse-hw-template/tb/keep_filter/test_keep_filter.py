"""keep_filter against model/sparsify.py::keep_filter (values) and ::stage_timing (the cycle
of every transfer), with input gaps, output back-pressure and a reset in mid-stream.

Every stream Bench drives is under the protocol monitor (Bench's default): a valid dropped
without a transfer, or out_data/out_keep changing while out_valid is held against a
stalled out_ready, fails the test at that cycle.

Every value comes from config.PARAMS through the golden model: thresholds are derived from
THRESH_MAX, so the testbench runs unchanged at any DATA_W. Random cases come from
agentsparse.verify.cases (seed ASP_SEED, recorded in the sim_rtl record's note)."""

from __future__ import annotations

import cocotb
import numpy as np
from agentsparse.flow.tb import Bench, pattern
from agentsparse.verify.cases import Cases
from config import PARAMS
from sparsify import DATA_MAX, DATA_MIN, RESET_OUTPUTS, THRESH_MAX, keep_filter, stage_timing

IDLE = {"in_valid": 0, "in_data": 0, "out_ready": 0, "threshold": 0}
N = PARAMS["TB_N_MAX"]
DATA_W = PARAMS["DATA_W"]


async def _run(dut, bench, values, threshold, *, idle_p=0.0, stall_p=0.0, seed=0,
               gaps=None, stalls=None):
    """One stream through the stage. With ``gaps`` / ``stalls`` patterns the cycle of every
    input and output transfer must also equal ``stage_timing``."""
    dut.threshold.value = threshold
    rng = np.random.default_rng(seed)
    out, keep = keep_filter(np.array(values), threshold)
    first = bench.cycle()
    sender = cocotb.start_soon(bench.send("in", list(values), idle_p=idle_p, rng=rng,
                                          gaps=gaps))
    got, out_stamps = await bench.receive("out", len(values), fields=("data", "keep"),
                                          signed=("data",), stall_p=stall_p, rng=rng,
                                          stalls=stalls)
    in_stamps = await sender
    for i, item in enumerate(got):
        assert item["data"] == out[i], f"[{i}] x={values[i]}: data {item['data']} != {out[i]}"
        assert item["keep"] == int(keep[i]), f"[{i}] x={values[i]}: keep {item['keep']}"
    if gaps is not None or stalls is not None:
        want_in, want_out = stage_timing(len(values), gaps or [], stalls or [])
        got_in = [c - first for c in in_stamps]
        got_out = [c - first for c in out_stamps]
        for name, g, w in (("input", got_in, want_in), ("output", got_out, want_out)):
            bad = next((j for j, (a, b) in enumerate(zip(g, w, strict=True)) if a != b), None)
            assert bad is None, (f"{name} transfer {bad} in cycle {g[bad]}, "
                                 f"stage_timing says {w[bad]}")
    return in_stamps, out_stamps


@cocotb.test()
async def test_edges_and_latency(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    values = [0, 1, -1, 5, -5, 4, -4, DATA_MAX, DATA_MIN]
    ins, outs = await _run(dut, bench, values, 5)
    # Named cycles in the run's report: a waveform viewer (asp doc --waves) windows on them.
    bench.mark("first transfer", cycle=ins[0])
    bench.mark("first output", cycle=outs[0])
    assert outs[0] - ins[0] == 1, "an accepted element is on the output one cycle later"


@cocotb.test()
async def test_threshold_extremes(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    await _run(dut, bench, [0, 7, -7, DATA_MIN], 0)
    await _run(dut, bench, [DATA_MAX, -DATA_MAX, DATA_MIN, 0, THRESH_MAX - 1], THRESH_MAX)


@cocotb.test()
async def test_random_with_gaps_and_stalls(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    rng = np.random.default_rng(7)
    values = [int(v) for v in rng.integers(DATA_MIN, DATA_MAX + 1, N)]
    await _run(dut, bench, values, THRESH_MAX // 2, idle_p=0.3, stall_p=0.4, seed=3)


@cocotb.test()
async def test_backpressure_timing(dut):
    """Seeded gap and stall patterns, from no back-pressure to a mostly stalled sink: the
    values must be bit-exact and every transfer must happen in the cycle stage_timing
    gives (an empty stage takes an element even while the sink is stalled)."""
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    cases = Cases()
    for gap_p, stall_p in ((0.0, 0.5), (0.3, 0.0), (0.3, 0.4), (0.1, 0.8)):
        values = cases.values(width=DATA_W, n=N, signed=True)
        threshold = cases.rng.randint(0, THRESH_MAX)
        gaps = pattern(cases.rng, 4 * N, gap_p)
        stalls = pattern(cases.rng, 8 * N, stall_p)
        await _run(dut, bench, values, threshold, gaps=gaps, stalls=stalls)


@cocotb.test()
async def test_reset_mid_stream(dut):
    """Reset while the output register holds an element behind a stalled sink: outputs go
    to RESET_OUTPUTS, and the next stream is bit-exact with nothing of the first one."""
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    cases = Cases()
    values = cases.values(width=DATA_W, n=32, signed=True)
    stalls = [True] * 8 + pattern(cases.rng, 64, 0.5)

    async def job():
        return await _run(dut, bench, values, THRESH_MAX // 2, stalls=stalls)

    await bench.reset_mid_activity(job, after_cycles=4, idle=RESET_OUTPUTS, inputs=IDLE)
