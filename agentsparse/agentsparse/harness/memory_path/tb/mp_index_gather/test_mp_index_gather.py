"""cocotb test of rtl/mp_index_gather.sv (with mp_index_prefetch): requests and output
from model/index_gather.py::run, for contiguous, strided, scattered and run
lists, coalescing on and off, several block sizes, a page-crossing run, an empty list."""

import cocotb
from cocotb.triggers import RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.memory_path.model import index_gather as ig
from agentsparse.harness.memory_path.model.job import pad_out
from agentsparse.harness.memory_path.model.passthrough import image_for
from agentsparse.harness.memory_path.tb.common import P, UnitEnv, start_clock_and_reset

BASE = 0x3_0000_0000
CASES = [
    ("contiguous", 40, 4, True, {}),
    ("contiguous", 40, 1, True, {"start": 120}),  # crosses a page start
    ("strided", 30, 2, True, {"stride": 3}),
    ("scattered", 60, 4, True, {"seed": 11}),
    ("runs", 80, 2, True, {"seed": 12}),
    ("runs", 80, 2, False, {"seed": 12}),
    ("scattered", 20, P["MAX_BURST"], True, {"seed": 13}),
    ("contiguous", 0, 4, True, {}),
]


@cocotb.test()
async def index_gather_matches_golden(dut):
    await start_clock_and_reset(dut)
    mon = attach(dut, streams=["out"], reqrsp={
        "max_burst": P["MAX_BURST"], "page_bytes": P["PAGE_BYTES"],
        "beat_bytes": P["BEAT_BYTES"]}, fifos=[(dut.u_prefetch.u_fifo, 8)])
    for k, (pattern, n, block, coalesce, kw) in enumerate(CASES):
        idx = ig.make_indices(pattern, n, kw.get("seed", 0), kw.get("stride", 2),
                              kw.get("start", 0))
        blocks = max(idx, default=-1) + 1
        image = image_for(blocks * block, P, k)
        bb = P["BEAT_BYTES"]
        mem = {BASE + i: image[i:i + bb] for i in range(0, len(image), bb)}
        env = UnitEnv(dut, mem, idx, seed=k)
        runner = cocotb.start_soon(env.run(30 * n * block + 200))
        await env.start_job(BASE, len(idx), ig.cfg_user(block, coalesce))
        await runner
        want_reqs, want_out = ig.run(image, idx, block, coalesce, P, BASE)
        assert env.reqs == want_reqs, f"case {k}: requests"
        want_out = pad_out(want_out, P)  # OUT_BEATS beats to an output beat
        assert b"".join(env.out) == want_out, f"case {k}: output"
        total = len(want_out) // P["OUT_BYTES"]
        assert env.lasts == ([total - 1] if total else []), f"case {k}: out_last"
        assert env.dones == 1, f"case {k}: done pulses {env.dones}"
        await RisingEdge(dut.clk)
    mon.check()
