"""sat_add against model/sat_add.py::sat_add, with gaps, stalls and a reset mid-stream.

Every expected value comes from the golden function, every size from config.PARAMS. The
throughput test streams TB_N pairs with no gaps or stalls and reports cycles per element
through agentsparse.flow.tb.report (the sim_rtl record)."""

from __future__ import annotations

import cocotb
import numpy as np
from agentsparse.flow.tb import Bench, report
from agentsparse.verify.cases import Cases
from config import PARAMS
from sat_add import DATA_MAX, DATA_MIN, RESET_OUTPUTS, sat_add

IDLE = {"in_valid": 0, "in_a": 0, "in_b": 0, "out_ready": 0}
N = PARAMS["TB_N"]
DATA_W = PARAMS["DATA_W"]


async def _run(bench, a, b, *, idle_p=0.0, stall_p=0.0, seed=0):
    want = sat_add(np.array(a), np.array(b))
    rng = np.random.default_rng(seed)
    items = [{"a": x, "b": y} for x, y in zip(a, b, strict=True)]
    sender = cocotb.start_soon(bench.send("in", items, idle_p=idle_p, rng=rng))
    got, out_stamps = await bench.receive("out", len(a), signed=("data",), stall_p=stall_p,
                                          rng=rng)
    in_stamps = await sender
    for i, item in enumerate(got):
        assert item["data"] == want[i], f"[{i}] {a[i]} + {b[i]}: {item['data']} != {want[i]}"
    return in_stamps, out_stamps


@cocotb.test()
async def test_corners_and_latency(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    a = [DATA_MAX, DATA_MIN, DATA_MAX, DATA_MIN, 0, DATA_MAX, -1]
    b = [DATA_MAX, DATA_MIN, DATA_MIN, DATA_MAX, 0, 1, DATA_MIN]
    ins, outs = await _run(bench, a, b)
    assert outs[0] - ins[0] == 1, "an accepted pair is on the output one cycle later"


@cocotb.test()
async def test_random_with_gaps_and_stalls(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    cases = Cases()
    a = cases.values(width=DATA_W, n=N, signed=True)
    b = cases.values(width=DATA_W, n=N, signed=True)
    await _run(bench, a, b, idle_p=0.3, stall_p=0.4, seed=3)


@cocotb.test()
async def test_reset_mid_stream(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    cases = Cases()
    a = cases.values(width=DATA_W, n=32, signed=True)
    b = cases.values(width=DATA_W, n=32, signed=True)

    async def job():
        return await _run(bench, a, b, stall_p=0.5, seed=5)

    await bench.reset_mid_activity(job, after_cycles=4, idle=RESET_OUTPUTS, inputs=IDLE)


@cocotb.test()
async def test_throughput(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    cases = Cases()
    a = cases.values(width=DATA_W, n=N, signed=True)
    b = cases.values(width=DATA_W, n=N, signed=True)
    ins, outs = await _run(bench, a, b)
    # cycles from the first accepted input to the last output transfer
    report(cycles=outs[-1] - ins[0], elems=N, vectors=N, latency_cycles=outs[0] - ins[0])
