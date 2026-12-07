"""cocotb test of rtl/mc_port.sv against model/port.py (the PortModel behind port_trace,
stepped online so a response's last beat is only sent for a request accepted before it):
random requests and responses through the request limit and the delay line
(PORT_LIMIT / PORT_DELAY through ASP_TB_PARAMS; both off by default)."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.mem_ctrl.model.port import PortModel, port_trace
from agentsparse.harness.mem_ctrl.tb.common import P, check, drive, reset


@cocotb.test()
async def port_matches_golden(dut):
    names = ("up_req_valid", "dn_req_ready", "dn_rsp_valid", "dn_rsp_data", "dn_rsp_tag",
             "dn_rsp_last", "up_rsp_ready")
    assert port_trace([], P) == []  # the golden this module mirrors (G1)
    await reset(dut, dict.fromkeys(names, 0) | {"up_req_addr": 0, "up_req_beats": 0,
                                                 "up_req_tag": 0})
    rng = random.Random(19)
    m, asked, answered = PortModel(P), 0, 0  # requests accepted, last beats sent down
    for cyc in range(3000):
        last = asked > answered and rng.random() < 0.4
        x = dict(up_req_valid=int(rng.random() < 0.5), dn_req_ready=int(rng.random() < 0.8),
                 dn_rsp_valid=int(rng.random() < 0.5), dn_rsp_data=rng.getrandbits(P["BEAT_W"]),
                 dn_rsp_tag=rng.getrandbits(P["TAG_W"]), dn_rsp_last=int(last),
                 up_rsp_ready=int(rng.random() < 0.7))
        want = m.outputs(x)
        drive(dut, x)
        await ReadOnly()
        check(dut, want, cyc)
        asked += int(x["up_req_valid"] and want["up_req_ready"])
        answered += int(x["dn_rsp_valid"] and want["dn_rsp_ready"] and last)
        m.step(x)
        await RisingEdge(dut.clk)
