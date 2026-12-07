"""cocotb bench of rtl/asp_fx_stream.sv against model/asp_fx_stream.py: inputs (v, p) of
random bit length with random gaps, results taken with random stalls (both streams under
the protocol monitor); every result in order and bit-exact, none lost or repeated; the
latency and the period with a sink that is always ready; a reset in the middle of a job.
ASP_TB_PARAMS: RSQRT (0 or 1), N (inputs, default 400), IDLE and STALL probabilities."""

import json
import os

import cocotb
from cocotb.triggers import FallingEdge

from agentsparse.flow.tb import Bench, report
from agentsparse.harness.lib.model.asp_fx_stream import fx_stream, latency, period

P = json.loads(os.environ.get("ASP_TB_PARAMS", "{}"))
RSQRT = bool(int(P.get("RSQRT", 0)))
IDLE = {"in_valid": 0, "in_v": 0, "in_p": 0, "out_ready": 0}


def rng(k: int = 0):
    import random

    return random.Random(int(os.environ.get("ASP_SEED", "1")) * 7919 + k)


def items(r, n: int) -> list[tuple[int, int]]:
    out = [(1, 0), ((1 << 48) - 1, 63), (1 << 47, 0), (3, 63)]
    for _ in range(n):
        bits = r.randint(1, 48)
        out.append((r.getrandbits(bits) | 1 << (bits - 1), r.randrange(64)))
    return out


async def stream(dut, bench, xs, r, idle_p, stall_p):
    tx = cocotb.start_soon(bench.send("in", [{"v": v, "p": p} for v, p in xs],
                                      idle_p=idle_p, rng=r))
    got, rx = await bench.receive("out", len(xs), fields=("r", "e"), signed=("e",),
                                  stall_p=stall_p, rng=r, timeout_cycles=40 * len(xs) + 200)
    sent = await tx
    return [(g["r"], g["e"]) for g in got], sent, rx


@cocotb.test()
async def results_in_order_under_gaps_and_stalls(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    r = rng()
    xs = items(r, int(P.get("N", 400)))
    got, sent, rx = await stream(dut, bench, xs, r, float(P.get("IDLE", 0.3)),
                                 float(P.get("STALL", 0.4)))
    assert got == fx_stream(xs, RSQRT)
    early = [b - a for a, b in zip(sent, rx, strict=True) if b - a < latency(RSQRT)]
    assert not early, f"results earlier than the latency: {early}"
    report(cycles=rx[-1] - sent[0] + 1, elems=len(xs), vectors=len(xs),
           latency_cycles=latency(RSQRT))


@cocotb.test()
async def latency_and_period_with_a_ready_sink(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    r = rng(1)
    xs = items(r, 30)
    got, sent, rx = await stream(dut, bench, xs, r, 0.0, 0.0)
    assert got == fx_stream(xs, RSQRT)
    assert [b - a for a, b in zip(sent, rx, strict=True)] == [latency(RSQRT)] * len(xs)
    assert [b - a for a, b in zip(sent, sent[1:], strict=False)] == [period(RSQRT)] * (len(xs) - 1)


@cocotb.test()
async def reset_in_the_middle_of_a_job(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    r = rng(2)
    xs = items(r, 12)

    async def job():
        got, _, _ = await stream(dut, bench, xs, r, 0.2, 0.5)
        assert got == fx_stream(xs, RSQRT)

    await bench.reset_mid_activity(job, after_cycles=5 * latency(RSQRT), idle={
        "out_valid": 0}, inputs=IDLE)
    await FallingEdge(dut.clk)
