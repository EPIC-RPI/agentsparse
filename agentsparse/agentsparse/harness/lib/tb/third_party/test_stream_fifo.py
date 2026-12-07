"""cocotb bench of the vendored PULP `stream_fifo` (fixture rtl/tbw_stream_fifo.sv): random
input gaps and output stalls; the output must be the input sequence, in order, with
valid and payload held while stalled; latency and full-rate throughput are measured."""

import cocotb
from tbx import P, rng, stream_through

from agentsparse.flow.tb import Bench, report

W = int(P.get("W", 8))
# cycles from an accepted input to its output, no stalls (data sheet)
LATENCY = 0 if P.get("FALL_THROUGH") else 1


@cocotb.test()
async def order_under_random_stalls(dut):
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "out_ready": 0, "in_data": 0})
    r = rng()
    for idle_p, stall_p in ((0.3, 0.3), (0.0, 0.6), (0.6, 0.0), (0.1, 0.1)):
        items = [r.getrandbits(W) for _ in range(300)]
        got, _, _ = await stream_through(dut, bench, items, W, idle_p=idle_p,
                                         stall_p=stall_p, r=r)
        assert got == items, f"idle {idle_p} stall {stall_p}: output differs from input"


@cocotb.test()
async def latency_and_rate(dut):
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "out_ready": 0, "in_data": 0})
    r = rng(2)
    items = [r.getrandbits(W) for _ in range(200)]
    got, tx, rx = await stream_through(dut, bench, items, W, idle_p=0.0, stall_p=0.0, r=r)
    assert got == items
    lat = rx[0] - tx[0]
    assert lat == LATENCY, f"latency {lat}, data sheet says {LATENCY}"
    span = rx[-1] - tx[0] + 1
    report(cycles=span, elems=len(items), vectors=len(items), latency_cycles=lat)
    assert span <= len(items) + LATENCY + 1, f"{span} cycles for {len(items)} items"
