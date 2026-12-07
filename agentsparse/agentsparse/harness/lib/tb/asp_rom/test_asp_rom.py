"""cocotb bench of rtl/asp_rom.sv against model/asp_rom.py: random contents (passed as
INIT by the runner), every address read once in order and then at random, each read
checked one cycle later. Parameters (AW, DW, and the contents' seed) from ASP_TB_PARAMS."""

import json
import os
import random

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly

from agentsparse.flow.tb import Bench, value_of
from agentsparse.harness.lib.model.asp_rom import rom_read

P = json.loads(os.environ.get("ASP_TB_PARAMS", '{"AW": 4, "DW": 8, "SEED": 1}'))
AW, DW = int(P["AW"]), int(P["DW"])


def contents():
    r = random.Random(int(P.get("SEED", 1)))
    return [r.getrandbits(DW) for _ in range(1 << AW)]


@cocotb.test()
async def reads_match_golden(dut):
    bench = Bench(dut, rst_n="")
    await bench.start(idle={"rd_addr": 0})
    r = random.Random(3)
    addrs = [*range(1 << AW), *(r.randrange(1 << AW) for _ in range(500))]
    want = rom_read(contents(), addrs, DW)
    for cyc, a in enumerate(addrs):
        dut.rd_addr.value = a
        await ReadOnly()
        if want[cyc] is not None:
            assert value_of(dut.rd_data) == want[cyc], f"cycle {cyc}"
        await FallingEdge(dut.clk)
