"""cocotb test of rtl/op_unit_select.sv (N_UNITS = 1 at the default build): the selected
unit (model/unit_select.py::select, out-of-range -> 0) receives start, input valid,
request ready, response valid and output ready; its outputs pass through."""

import random

import cocotb
from cocotb.triggers import Timer

from agentsparse.harness.operator.model import unit_select


@cocotb.test()
async def select_matches_golden(dut):
    r = random.Random(1)
    n = len(dut.u_start)
    for _ in range(200):
        sel = r.randrange(16)
        k = unit_select.select(sel, n)
        dut.sel.value = sel
        for name in ("start", "in_valid", "req_ready", "rsp_valid", "out_ready"):
            getattr(dut, name).value = 1
        for name in ("u_done", "u_in_ready", "u_req_valid", "u_rsp_ready", "u_out_valid",
                     "u_out_last"):
            getattr(dut, name).value = r.getrandbits(n)
        dut.u_req_addr.value = r.getrandbits(64 * n)
        dut.u_req_beats.value = r.getrandbits(len(dut.u_req_beats))
        dut.u_req_tag.value = r.getrandbits(len(dut.u_req_tag))
        dut.u_out_data.value = r.getrandbits(len(dut.u_out_data))
        await Timer(1, unit="ns")
        assert int(dut.u_start.value) == 1 << k and int(dut.u_out_ready.value) == 1 << k
        assert int(dut.done.value) == (int(dut.u_done.value) >> k) & 1
        assert int(dut.req_addr.value) == (int(dut.u_req_addr.value) >> (64 * k)) % 2**64
        assert int(dut.out_data.value) == (int(dut.u_out_data.value) >> (256 * k)) % 2**256
