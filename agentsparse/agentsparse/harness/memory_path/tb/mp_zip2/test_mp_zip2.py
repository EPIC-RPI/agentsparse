"""cocotb test of rtl/mp_zip2.sv (with mp_zip_issue and the library FIFOs) against
model/zip2.py::run inside the tag-aware unit environment: per-tag requests, the output
stream, out_last and done, for 1, 2 and 4 streams, small and default credits, regions
adjacent and spaced, under every response policy (random and round-robin interleaving at
beat granularity, whole bursts, one stream starved for hundreds of cycles) and random
request and output back-pressure."""

import cocotb
from cocotb.triggers import RisingEdge

from agentsparse.harness.memory_path.model import zip2
from agentsparse.harness.memory_path.tb.common import P, UnitEnv, start_clock_and_reset

BASE = 0x5_0000_0000
CASES = [  # streams, beats per stream, credit, stride pages (None: adjacent), policy
    (2, 300, 0, None, "random"),
    (2, 257, 16, 3, "round_robin"),
    (2, 200, 0, None, "starve:1:400"),
    (2, 150, 0, 2, {"kind": "random", "switch": "burst"}),
    (4, 120, 32, None, "random"),
    (4, 100, 0, 1, "starve:0:300:500"),
    (1, 90, 0, None, "random"),
    (2, 0, 0, None, "random"),
]


@cocotb.test()
async def zip2_matches_golden(dut):
    await start_clock_and_reset(dut)
    bb = P["BEAT_BYTES"]
    for k, (streams, n, credit, stride, policy) in enumerate(CASES):
        if streams > zip2.max_streams(P) or P["OUT_BEATS"] > streams:
            continue
        point = {"streams": streams, "beats": n, "credit": credit, "seed": k}
        if stride is not None:
            point["stride_pages"] = stride
        job = zip2.job(point, P)
        mem = {BASE + i: job.image[i:i + bb] for i in range(0, len(job.image), bb)}
        env = UnitEnv(dut, mem, [], seed=k, policy=policy, max_lat=40)
        runner = cocotb.start_soon(env.run(12 * n * streams + 1500))
        await env.start_job(BASE, job.cfg_len, job.cfg_user)
        await runner
        want_reqs, want_out = zip2.run(job.image, n, streams, job.point["stride_pages"], P,
                                       BASE)
        assert env.by_tag() == {t: r for t, r in want_reqs.items() if r}, f"case {k}: requests"
        assert b"".join(env.out) == want_out, f"case {k}: output"
        total = len(want_out) // P["OUT_BYTES"]
        assert env.lasts == ([total - 1] if total else []), f"case {k}: out_last"
        assert env.dones == 1, f"case {k}: done pulses {env.dones}"
        if streams > 1 and n:
            assert env.interleaved(), f"case {k}: the policy never interleaved the tags"
        await RisingEdge(dut.clk)
