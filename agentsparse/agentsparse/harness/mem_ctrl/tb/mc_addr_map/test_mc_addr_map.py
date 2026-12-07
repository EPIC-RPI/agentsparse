"""cocotb test of rtl/mc_addr_map.sv against model/addr_map.py::decode (random
addresses, both address maps through ASP_TB_PARAMS)."""

import random

import cocotb

from agentsparse.harness.mem_ctrl.model.addr_map import decode
from agentsparse.harness.mem_ctrl.tb.common import P, combinational


def golden(x):
    f = decode(x["tx_addr"] << P["BB_BITS"], P)
    return {"row": f.row, "col": f.col, "bank": f.bank(P)}


@cocotb.test()
async def addr_map_matches_golden(dut):
    rng = random.Random(2)
    cases = [{"tx_addr": rng.getrandbits(P["TX_AW"])} for _ in range(300)]
    await combinational(dut, cases, golden)
