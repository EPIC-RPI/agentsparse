"""cocotb bench of the vendored PULP `cdc_fifo_gray` (fixture rtl/tbw_cdc_fifo_gray.sv):
source clock `clk` and destination clock `dst_clk` at unrelated periods, random gaps and
stalls; the destination must see the source sequence in order."""

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, FallingEdge, ReadOnly
from tbx import P, rng

from agentsparse.flow.tb import Bench, value_of

W = int(P.get("W", 8))
DST_NS = int(P.get("DST_NS", 17))


async def _sink(dut, n, stall_p, r, limit=20_000):
    """Destination side, on the falling-edge grid of dst_clk."""
    got = []
    for _ in range(limit):
        if len(got) == n:
            break
        await FallingEdge(dut.dst_clk)
        dut.out_ready.value = int(r.random() >= stall_p)
        await ReadOnly()
        if value_of(dut.out_valid) and value_of(dut.out_ready):
            got.append(value_of(dut.out_data))
    else:
        raise AssertionError(f"{len(got)} of {n} items reached the destination in {limit} "
                             "cycles")
    await FallingEdge(dut.dst_clk)
    dut.out_ready.value = 0
    return got


@cocotb.test()
async def order_across_clocks(dut):
    cocotb.start_soon(Clock(dut.dst_clk, DST_NS, unit="ns").start())
    dut.dst_rst_n.value = 0
    dut.out_ready.value = 0
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "in_data": 0}, reset_cycles=4)
    await ClockCycles(dut.dst_clk, 3)
    dut.dst_rst_n.value = 1
    await ClockCycles(dut.clk, 4)
    r = rng()
    for idle_p, stall_p in ((0.3, 0.3), (0.0, 0.7), (0.7, 0.0)):
        items = [r.getrandbits(W) for _ in range(200)]
        # Pitfall: Bench.send must start just after a falling edge of its own clock. Called
        # off that grid (here: where the destination's sink returned), its first sample
        # can count a transfer the next rising edge never makes, and an item is lost.
        await FallingEdge(dut.clk)
        rx = cocotb.start_soon(_sink(dut, len(items), stall_p, r))
        await bench.send("in", items, idle_p=idle_p, rng=r, width=W)
        got = await rx
        assert got == items, f"idle {idle_p} stall {stall_p}: destination order differs"
