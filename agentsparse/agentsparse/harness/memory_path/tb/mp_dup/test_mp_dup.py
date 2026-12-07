"""cocotb test of rtl/mp_dup.sv against model/dup.py::run: requests and the doubled output
stream (OUT_BEATS lanes to an output beat), under random request, response and output
back-pressure; an odd length (a zero-filled last output beat at OUT_BEATS = 4) and an
empty job."""

import cocotb
from cocotb.triggers import RisingEdge

from agentsparse.harness.memory_path.model import dup
from agentsparse.harness.memory_path.model.passthrough import image_for
from agentsparse.harness.memory_path.tb.common import P, UnitEnv, start_clock_and_reset

BASE = 0x6_0000_0000


@cocotb.test()
async def dup_matches_golden(dut):
    await start_clock_and_reset(dut)
    bb = P["BEAT_BYTES"]
    for k, n in enumerate([1, 37, 0, 300]):
        image = image_for(n, P, k)
        env = UnitEnv(dut, {BASE + i: image[i:i + bb] for i in range(0, len(image), bb)}, [],
                      seed=k)
        runner = cocotb.start_soon(env.run(40 * n + 100))
        await env.start_job(BASE, n, 0)
        await runner
        want_reqs, want_out = dup.run(image, n, P, BASE)
        assert env.reqs == want_reqs, f"job {k}: requests"
        assert b"".join(env.out) == want_out, f"job {k}: output"
        total = len(want_out) // P["OUT_BYTES"]
        assert env.lasts == ([total - 1] if total else []), f"job {k}: out_last"
        assert env.dones == 1, f"job {k}: done pulses {env.dones}"
        await RisingEdge(dut.clk)
