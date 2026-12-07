"""cocotb bench of rtl/asp_adder_tree.sv against model/asp_adder_tree.py: random input
gaps and output stalls, values at the signed extremes; every sum checked against the
golden, the latency at full rate against ``stages``. Parameters from ASP_TB_PARAMS."""

import json
import os
import random

import cocotb

from agentsparse.flow.tb import Bench, report
from agentsparse.harness.lib.model.asp_adder_tree import (
    adder_tree,
    pack,
    stages,
    sum_width,
    to_signed,
)

P = json.loads(os.environ.get("ASP_TB_PARAMS", '{"N": 8, "W": 8, "R": 2}'))
N, W, R = int(P["N"]), int(P["W"]), int(P["R"])
SW = sum_width(N, W)


def _vectors(r, n):
    lo, hi = -(1 << (W - 1)), (1 << (W - 1)) - 1
    out = [[hi] * N, [lo] * N, [1] * N, [-1] * N, [0] * N]
    out += [[r.choice((lo, hi, r.randint(lo, hi))) for _ in range(N)] for _ in range(n)]
    return out


async def _run(dut, bench, vecs, idle_p, stall_p, r):
    tx = cocotb.start_soon(bench.send("in", [pack(v, W) for v in vecs], idle_p=idle_p,
                                      rng=r))
    got, rx = await bench.receive("out", len(vecs), fields=("sum",), signed=("sum",),
                                  stall_p=stall_p, rng=r)
    stamps = await tx
    for k, (g, v) in enumerate(zip(got, vecs, strict=True)):
        assert g["sum"] == adder_tree([x & ((1 << W) - 1) for x in v], W), f"vector {k}"
    return stamps, rx


@cocotb.test()
async def sums_match_golden_under_stalls(dut):
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "in_data": 0, "out_ready": 0})
    r = random.Random(int(os.environ.get("ASP_SEED", "1")) * 31 + N)
    for idle_p, stall_p in ((0.3, 0.3), (0.0, 0.6), (0.6, 0.0)):
        await _run(dut, bench, _vectors(r, 150), idle_p, stall_p, r)


@cocotb.test()
async def latency_at_full_rate(dut):
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "in_data": 0, "out_ready": 0})
    r = random.Random(7)
    vecs = _vectors(r, 100)
    tx, rx = await _run(dut, bench, vecs, 0.0, 0.0, r)
    lat = rx[0] - tx[0]
    assert lat == stages(N, R), f"latency {lat}, expected {stages(N, R)}"
    assert rx[-1] - rx[0] == len(vecs) - 1, "not one sum per cycle at full rate"
    report(cycles=rx[-1] - tx[0] + 1, elems=len(vecs), vectors=len(vecs), latency_cycles=lat)
    assert to_signed(1 << (SW - 1), SW) < 0  # the sum is read as signed
