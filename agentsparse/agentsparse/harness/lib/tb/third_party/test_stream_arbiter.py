"""cocotb bench of the vendored PULP `stream_arbiter` (fixture rtl/tbw_stream_arbiter.sv):
N tagged input streams with random gaps, random output stalls. Every input's items leave
in that input's order, none lost or repeated; the output holds while stalled; with every
input busy and no stall the grants rotate (round robin)."""

import cocotb
from tbx import P, hold_checker, rng, vec_sink, vec_source

from agentsparse.flow.tb import Bench

N = int(P.get("N", 3))
W = int(P.get("W", 8))
TAG = max(1, (N - 1).bit_length())
HAS_IDX = 0
FAIR = bool(P.get("FAIR", 1))


def _items(r, k, n):
    return [(k << (W - TAG)) | r.getrandbits(W - TAG) for _ in range(n)]


async def _run(dut, r, n, idle_p, stall_p):
    lanes = [_items(r, k, n) for k in range(N)]
    stop = [False]
    fields = ("data", "idx") if HAS_IDX else ("data",)
    mon = cocotb.start_soon(hold_checker(dut, "out", fields, stop))
    tx = cocotb.start_soon(vec_source(dut, "in", lanes, W, idle_p=idle_p, r=r))
    got = (await vec_sink(dut, "out", 1, [n * N], stall_p=stall_p, r=r))[0]
    await tx
    stop[0] = True
    await mon
    for k in range(N):
        mine = [g for g in got if g >> (W - TAG) == k]
        assert mine == lanes[k], f"input {k}: items lost, repeated or reordered"
    return got


@cocotb.test()
async def every_input_in_order(dut):
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "in_data": 0, "out_ready": 0})
    r = rng()
    for idle_p, stall_p in ((0.3, 0.3), (0.7, 0.1), (0.1, 0.7)):
        await _run(dut, r, 120, idle_p, stall_p)


@cocotb.test()
async def round_robin_when_saturated(dut):
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "in_data": 0, "out_ready": 0})
    got = await _run(dut, rng(3), 40, 0.0, 0.0)
    order = [g >> (W - TAG) for g in got]
    if FAIR:
        for i in range(0, len(order) - N, N):
            assert sorted(order[i:i + N]) == list(range(N)), f"grants {order[i:i + N]}"
