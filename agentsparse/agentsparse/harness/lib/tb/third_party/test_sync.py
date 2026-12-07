"""cocotb bench of the vendored PULP `sync` (fixture rtl/tbw_sync.sv): in one clock the
output is the input delayed by STAGES cycles."""

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly
from tbx import P, rng

from agentsparse.flow.tb import Bench, value_of

STAGES = int(P.get("STAGES", 2))


@cocotb.test()
async def delay_is_stages(dut):
    bench = Bench(dut)
    await bench.start(idle={"in_bit": 0}, reset_cycles=STAGES + 2)
    r = rng()
    hist = [0] * STAGES
    for cyc in range(1000):
        b = r.getrandbits(1)
        dut.in_bit.value = b
        await ReadOnly()
        assert value_of(dut.out_bit) == hist[0], f"cycle {cyc}"
        hist = [*hist[1:], b]
        await FallingEdge(dut.clk)
