"""cocotb test of rtl/mp_passthrough.sv: requests and output from
model/passthrough.py::run, under random request, response and output
backpressure; back-to-back jobs including a zero-length one."""

import cocotb
from cocotb.triggers import RisingEdge

from agentsparse.harness.memory_path.model import passthrough
from agentsparse.harness.memory_path.model.job import pad_out
from agentsparse.harness.memory_path.tb.common import P, UnitEnv, start_clock_and_reset

BASE = 0x2_0000_0000


@cocotb.test()
async def passthrough_matches_golden(dut):
    await start_clock_and_reset(dut)
    for k, n in enumerate([1, 37, 0, 300]):
        image = passthrough.image_for(n, P, k)
        mem = {BASE + i: image[i:i + P["BEAT_BYTES"]] for i in range(0, len(image),
                                                                      P["BEAT_BYTES"])}
        env = UnitEnv(dut, mem, [], seed=k)
        runner = cocotb.start_soon(env.run(40 * n + 100))
        await env.start_job(BASE, n, 0)
        await runner
        want_reqs, want_out = passthrough.run(image, n, P, BASE)
        assert env.reqs == want_reqs, f"job {k}: requests"
        want_out = pad_out(want_out, P)  # OUT_BEATS beats to an output beat
        assert b"".join(env.out) == want_out, f"job {k}: output"
        n_out = len(want_out) // P["OUT_BYTES"]
        assert env.lasts == ([n_out - 1] if n else []), f"job {k}: out_last"
        assert env.dones == 1, f"job {k}: done pulses {env.dones}"
        await RisingEdge(dut.clk)
