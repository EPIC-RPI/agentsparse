"""cocotb replay of rtl/op_soft_reset.sv: drives the per-cycle inputs of a JSON trace
(``ASP_SR_TRACE``: a list of ``{input: value}``, missing inputs 0 except the readies and
idles named in DEFAULTS) and writes every output of every cycle to ``ASP_SR_OUT``.
Nothing here judges: the caller (tests/test_operator_soft_reset.py) derives what the
outputs must be from the call the trace describes."""

import json
import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly

INPUTS = ("rst_n", "s_awvalid", "s_awready", "s_awaddr", "s_wvalid", "s_wready", "s_wdata",
          "s_bvalid", "s_bready", "start", "frames", "u_done", "drain_idle", "feed_idle",
          "res_occ", "res_arvalid", "in_valid", "u_in_ready", "req_ready", "u_req_valid",
          "u_req_addr", "u_req_beats", "u_req_tag", "rsp_valid", "u_rsp_ready", "out_ready",
          "u_out_valid", "u_out_data", "u_out_last")
OUTPUTS = ("unit_rst_n", "u_start", "done", "drain_idle_sr", "in_ready", "u_in_valid",
           "rsp_ready", "u_rsp_valid", "req_valid", "req_addr", "req_beats", "req_tag",
           "u_req_ready", "out_valid", "out_data", "out_last", "u_out_ready")
DEFAULTS = {"rst_n": 1, "s_awready": 1, "s_wready": 1, "drain_idle": 1, "feed_idle": 1}


@cocotb.test()
async def replay(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    with open(os.environ["ASP_SR_TRACE"]) as fh:
        trace = json.load(fh)
    names = [n for n in INPUTS if hasattr(dut, n)]
    outs = [n for n in OUTPUTS if hasattr(dut, n)]
    got = []
    for ev in trace:
        await FallingEdge(dut.clk)
        for n in names:
            getattr(dut, n).value = int(ev.get(n, DEFAULTS.get(n, 0)))
        await ReadOnly()
        got.append({n: int(getattr(dut, n).value) for n in outs})
    with open(os.environ["ASP_SR_OUT"], "w") as fh:
        json.dump(got, fh)
