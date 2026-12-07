"""cocotb bench of rtl/asp_tie_select.sv against model/asp_tie_select.py: a frame before any
load (thr and take 0 after reset), then frames of random
(magnitude, payload) elements with random input gaps and output stalls; thr and take
from the k-th scan's golden (so the frame keeps exactly k, ties to the earlier element)
and at random; ties-only and none-kept frames; full rate at one element per cycle.
Parameters from ASP_TB_PARAMS."""

import json
import os
import random

import cocotb
from cocotb.triggers import FallingEdge

from agentsparse.flow.tb import Bench, report
from agentsparse.harness.lib.model.asp_histogram import histogram
from agentsparse.harness.lib.model.asp_kth_scan import kth_scan
from agentsparse.harness.lib.model.asp_tie_select import tie_select, top_k

P = json.loads(os.environ.get("ASP_TB_PARAMS", '{"MAG_W": 4, "CNT_W": 8, "DW": 8}'))
MAG_W, CNT_W, DW = int(P["MAG_W"]), int(P["CNT_W"]), int(P["DW"])
MMAX, CMAX = (1 << MAG_W) - 1, (1 << CNT_W) - 1


async def _load(dut, thr, take):
    dut.load.value = 1
    dut.thr.value = thr
    dut.take.value = take
    await FallingEdge(dut.clk)
    dut.load.value = 0


async def _frame(dut, bench, elems, thr, take, r, idle_p, stall_p):
    await _load(dut, thr, take)
    want = tie_select(elems, thr, take)
    items = [{"mag": m, "data": d} for m, d in elems]
    tx = cocotb.start_soon(bench.send("in", items, idle_p=idle_p, rng=r))
    got, rx = await bench.receive("out", len(want), stall_p=stall_p, rng=r)
    stamps = await tx
    assert [g["data"] for g in got] == want, f"thr {thr} take {take}"
    return stamps, rx


@cocotb.test(timeout_time=5, timeout_unit="ms")  # a stuck handshake fails, not hangs
async def kept_elements_match_golden(dut):
    bench = Bench(dut)
    await bench.start(idle={"load": 0, "thr": 0, "take": 0, "in_valid": 0, "in_mag": 0,
                            "in_data": 0, "out_ready": 0})
    r = random.Random(int(os.environ.get("ASP_SEED", "1")) * 11 + MAG_W)
    # before any load: thr and take are 0 after reset, so every non-zero magnitude is kept
    elems = [(m, r.getrandbits(DW)) for m in [0, MMAX, 0, 1, MMAX, 0]]
    want = tie_select(elems, 0, 0)
    tx = cocotb.start_soon(bench.send("in", [{"mag": m, "data": d} for m, d in elems]))
    got, _ = await bench.receive("out", len(want))
    await tx
    assert [g["data"] for g in got] == want, "thr/take not 0 after reset"
    n = len(elems)
    for f in range(24):
        size = r.randint(1, min(60, CMAX))
        mags = [r.choice((MMAX, 0, r.randint(0, MMAX))) for _ in range(size)]
        elems = [(m, r.getrandbits(DW)) for m in mags]
        if f % 3 == 0:  # thr/take of an exact top k
            k = r.randint(0, size)
            thr, take, _ = kth_scan(histogram(mags, MMAX + 1, CNT_W), k)
            idx = top_k(mags, k, MMAX + 1)
            assert tie_select([(m, i) for i, m in enumerate(mags)], thr, take) == idx
        elif f % 3 == 1:
            thr, take = r.randint(0, MMAX), r.randint(0, min(CMAX, size))
        else:  # ties only, or nothing kept
            thr, take = MMAX, r.choice((0, 2))
            elems = [(MMAX, d) for _, d in elems]
        await _frame(dut, bench, elems, thr, take, r, idle_p=0.3 * (f % 2),
                     stall_p=0.4 * ((f // 2) % 2))
        n += len(elems)
    # one element per cycle when every element is kept and the output never stalls
    elems = [(MMAX, r.getrandbits(DW)) for _ in range(40)]
    tx, rx = await _frame(dut, bench, elems, 0, 0, r, 0.0, 0.0)
    assert rx[0] - tx[0] == 1 and rx[-1] - rx[0] == len(elems) - 1, "not one per cycle"
    report(cycles=rx[-1] - tx[0] + 1, elems=len(elems), vectors=n, latency_cycles=1)
