"""cocotb test of rtl/op_eng_sr_gate.sv against model/soft_reset.py::eng_gate, cycle by
cycle: random engine requests (held until taken, as the stream contract asks), random
adapter readies, responses, occupancy and holds of random length."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.operator.model.soft_reset import eng_gate
from agentsparse.harness.operator.tb.common import start_clock_and_reset

IN = ("hold", "u_req_valid", "u_req_addr", "u_req_beats", "u_req_tag", "req_ready",
      "rsp_valid", "u_rsp_ready", "occupancy", "arvalid")
OUT = ("req_valid", "u_req_ready", "rsp_ready", "u_rsp_valid", "quiet")


@cocotb.test()
async def gate_matches_golden(dut):
    await start_clock_and_reset(dut, low=IN)
    rng = random.Random(3)
    cyc, got = [], []
    req = {"u_req_valid": 0, "u_req_addr": 0, "u_req_beats": 1, "u_req_tag": 0}
    hold = 0
    for _ in range(4000):
        if rng.random() < 0.02:
            hold = 1 - hold
        if not req["u_req_valid"] or (cyc and cyc[-1]["req_ready"] and not cyc[-1]["hold"]):
            req = {"u_req_valid": int(rng.random() < 0.6), "u_req_addr": rng.getrandbits(40) * 32,
                   "u_req_beats": rng.randint(1, 16), "u_req_tag": rng.randint(0, 3)}
        if hold:  # an engine held in reset shows nothing new
            req = {**req, "u_req_valid": 0}
        c = {"hold": hold, **req, "req_ready": int(rng.random() < 0.5),
             "rsp_valid": int(rng.random() < 0.4), "u_rsp_ready": int(rng.random() < 0.7),
             "occupancy": rng.randint(0, 3) if rng.random() < 0.5 else 0,
             "arvalid": int(rng.random() < 0.2)}
        for k in IN:
            getattr(dut, k).value = c[k]
        await ReadOnly()
        o = {k: int(getattr(dut, k).value) for k in OUT}
        o["req_addr"] = int(dut.req_addr.value)
        got.append(o)
        cyc.append(c)
        await RisingEdge(dut.clk)
    want = eng_gate(cyc)
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        for k in OUT:
            assert g[k] == w[k], f"cycle {i}: {k} {g[k]} (golden {w[k]}), inputs {cyc[i]}"
        if w["req_valid"]:
            assert g["req_addr"] == w["req_addr"], f"cycle {i}: req_addr"
