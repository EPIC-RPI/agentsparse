"""cocotb bench of the vendored PULP `lzc` (combinational; fixture rtl/tbw_lzc.sv):
exhaustive up to 12 input bits, else 3000 random vectors plus every one-hot and zero;
MODE 0 counts trailing zeros, MODE 1 leading zeros; `empty` when no bit is set (count
then 0)."""

import cocotb
from tbx import P, rng

from agentsparse.flow.tb import Bench

WIDTH = int(P.get("WIDTH", 8))
MODE = int(P.get("MODE", 0))


def golden(x: int) -> tuple[int, int]:
    if x == 0:
        return 0, 1  # PULP drives the count to 0 when the input is empty
    if MODE == 0:
        return (x & -x).bit_length() - 1, 0
    return WIDTH - x.bit_length(), 0


@cocotb.test()
async def counts_match_golden(dut):
    bench = Bench(dut, rst_n="")
    await bench.start()
    r = rng()
    vecs = (range(1 << WIDTH) if WIDTH <= 12 else
            [0, (1 << WIDTH) - 1, *(1 << k for k in range(WIDTH)),
             *(r.getrandbits(WIDTH) for _ in range(3000))])
    for x in vecs:
        got = await bench.peek_many({"in_bits": x}, ("cnt", "empty"))
        want = golden(x)
        if want[1]:
            assert got["empty"] == 1, f"{x:#x}: empty"
        else:
            assert (got["cnt"], got["empty"]) == want, f"{x:#x}: {got} want {want}"
