"""cocotb bench of the vendored PULP `popcount` (combinational; fixture
rtl/tbw_popcount.sv): exhaustive up to 12 input bits, else 3000 random vectors plus all
zeros, all ones and every one-hot."""

import cocotb
from tbx import P, rng

from agentsparse.flow.tb import Bench

WIDTH = int(P.get("WIDTH", 8))


@cocotb.test()
async def count_matches_golden(dut):
    bench = Bench(dut, rst_n="")
    await bench.start()
    r = rng()
    vecs = (range(1 << WIDTH) if WIDTH <= 12 else
            [0, (1 << WIDTH) - 1, *(1 << k for k in range(WIDTH)),
             *(r.getrandbits(WIDTH) for _ in range(3000))])
    for x in vecs:
        got = await bench.peek({"in_bits": x}, "count")
        assert got == bin(x).count("1"), f"{x:#x}: {got}"
