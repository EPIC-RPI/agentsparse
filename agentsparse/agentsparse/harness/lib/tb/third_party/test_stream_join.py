"""cocotb bench of the vendored PULP `stream_join` (fixture rtl/tbw_stream_join.sv): N
inputs with independent random gaps to one output with random stalls; output item j is
input items j side by side, and no input is consumed before all are valid."""

import cocotb
from tbx import P, bits, rng, vec_sink, vec_source

from agentsparse.flow.tb import Bench

N = int(P.get("N", 2))
W = int(P.get("W", 8))


@cocotb.test()
async def output_joins_items_by_index(dut):
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "in_data": 0, "out_ready": 0})
    r = rng()
    for idle_p, stall_p in ((0.3, 0.3), (0.0, 0.6), (0.6, 0.0)):
        n = 150
        lanes = [[r.getrandbits(W) for _ in range(n)] for _ in range(N)]
        tx = cocotb.start_soon(vec_source(dut, "in", lanes, W, idle_p=idle_p, r=r))
        got = (await vec_sink(dut, "out", 1, [n], stall_p=stall_p, r=r))[0]
        stamps = await tx
        for j, word in enumerate(got):
            assert [bits(word, k * W, W) for k in range(N)] == [lanes[k][j] for k in
                                                                range(N)], f"item {j}"
        for j in range(n):
            assert len({stamps[k][j] for k in range(N)}) == 1, f"item {j}: inputs taken apart"
