"""cocotb bench of the vendored PULP `stream_fork` (fixture rtl/tbw_stream_fork.sv): one
input to N outputs with independent random stalls; every output sees every input item
exactly once, in order, and the input is accepted only when all outputs have taken it."""

import cocotb
from tbx import P, rng, vec_sink

from agentsparse.flow.tb import Bench

N = int(P.get("N", 2))
W = int(P.get("W", 8))


@cocotb.test()
async def every_output_sees_every_item(dut):
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "in_data": 0, "out_ready": 0})
    r = rng()
    for idle_p, stall_p in ((0.3, 0.3), (0.0, 0.6), (0.6, 0.0)):
        items = [r.getrandbits(W) for _ in range(200)]
        rx = cocotb.start_soon(vec_sink(dut, "out", N, [len(items)] * N, stall_p=stall_p,
                                        r=r))
        await bench.send("in", items, idle_p=idle_p, rng=r, width=W)
        got = await rx
        for k in range(N):
            assert got[k] == items, f"output {k}: items differ"
