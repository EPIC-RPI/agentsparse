"""cocotb test of rtl/op_soft_reset.sv: every output, every cycle, against
model/soft_reset.py::soft_reset under seeded random inputs (AXI-Lite handshakes that
sometimes write SOFT_RESET, calls starting and ending, the unit's and the shell's
handshakes, a resident port that drains), with resets in the middle."""

import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly

from agentsparse.harness.operator.model.soft_reset import soft_reset

INPUTS = ("rst_n", "s_awvalid", "s_awready", "s_awaddr", "s_wvalid", "s_wready", "s_wdata",
          "s_bvalid", "s_bready", "start", "frames", "u_done", "drain_idle", "feed_idle",
          "res_occ", "res_arvalid", "in_valid", "u_in_ready", "req_ready", "u_req_valid",
          "u_req_addr", "u_req_beats", "u_req_tag", "rsp_valid", "u_rsp_ready", "out_ready",
          "u_out_valid", "u_out_data", "u_out_last")
REQ = ("req_addr", "req_beats", "req_tag")  # compared while req_valid
OUTPUTS = ("unit_rst_n", "u_start", "done", "drain_idle_sr", "in_ready", "u_in_valid",
           "rsp_ready", "u_rsp_valid", "req_valid", "u_req_ready", "out_valid", "out_last",
           "u_out_ready")


def _inputs(rng: random.Random, k: int) -> dict:
    b = lambda p: int(rng.random() < p)  # noqa: E731
    return {"rst_n": int(k >= 3 and k % 997 not in (0, 1)),
            "s_awvalid": b(0.3), "s_awready": b(0.5), "s_awaddr": rng.choice((0x18, 0x2C, 0x0)),
            "s_wvalid": b(0.3), "s_wready": b(0.5), "s_wdata": rng.getrandbits(32),
            "s_bvalid": b(0.3), "s_bready": b(0.7), "start": b(0.02),
            "frames": rng.randint(0, 5), "u_done": b(0.02), "drain_idle": b(0.8),
            "feed_idle": b(0.7), "res_occ": rng.choice((0, 0, 0, 1, 3)), "res_arvalid": b(0.2),
            "in_valid": b(0.5), "u_in_ready": b(0.5), "req_ready": b(0.5),
            "u_req_valid": b(0.4), "u_req_addr": rng.getrandbits(64),
            "u_req_beats": rng.randint(1, 16), "u_req_tag": rng.randint(0, 3),
            "rsp_valid": b(0.3), "u_rsp_ready": b(0.5),
            "out_ready": b(0.6), "u_out_valid": b(0.4), "u_out_data": rng.choice((0, 7)),
            "u_out_last": b(0.5)}


@cocotb.test()
async def outputs_match_golden(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    rng = random.Random(11)
    seen_in, seen_out = [], []
    for k in range(6000):
        await FallingEdge(dut.clk)
        ev = _inputs(rng, k)
        for name in INPUTS:
            getattr(dut, name).value = ev[name]
        await ReadOnly()
        seen_in.append(ev)
        o = {n: int(getattr(dut, n).value) for n in OUTPUTS}
        o["out_zero"] = int(int(dut.out_data.value) == 0)
        o.update({n: int(getattr(dut, n).value) for n in REQ})
        seen_out.append(o)
    want = soft_reset(seen_in)
    states = set()
    for k, (got, exp) in enumerate(zip(seen_out, want, strict=True)):
        states.add(exp["state"])
        if not seen_in[k]["rst_n"] or k < 4:
            continue
        for name in (*OUTPUTS, "out_zero", *(REQ if exp["req_valid"] else ())):
            assert got[name] == exp[name], (k, name, got[name], exp[name], exp["state"])
    assert states == {0, 1, 2, 3, 4}, states  # every state reached
