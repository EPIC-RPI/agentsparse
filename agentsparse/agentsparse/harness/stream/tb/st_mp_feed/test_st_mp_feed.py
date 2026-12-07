"""cocotb test of rtl/st_mp_feed.sv against model/feed.py::run: the memory side is the
memory-path unit environment (random request, response and output back-pressure, the
side table holding the frame length and the source pattern), the unit side a stand-in
unit in the testbench that answers each input frame with a seeded output frame (so the
feed's gate, frames, re-cuts and done are judged, not a unit). The protocol monitor
watches the request/response streams and both unit-side streams."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.memory_path.model.passthrough import image_for
from agentsparse.harness.memory_path.tb.common import P as MP
from agentsparse.harness.memory_path.tb.common import UnitEnv, start_clock_and_reset
from agentsparse.harness.stream.model.feed import frame_sizes, run
from agentsparse.harness.stream.tb.common import P

BASE = 0x2_0000_0000


async def stand_in_unit(dut, outs, rng, log):
    """Takes input words with random ready; offers word k of output frame f once that
    frame's input has ended, or (all but its last word) once more than k of its words are
    in; holds each offer until taken; takes input until the job's last input frame ends."""
    n_frames = len(outs)
    fin = got = 0  # input frames ended, words of the current input frame
    fo = k = 0
    offered = False
    while fo < n_frames or fin < n_frames:
        dut.u_in_ready.value = int(fin < n_frames and rng.random() < 0.7)
        if not offered and fo < n_frames:
            can = fo < fin or (fo == fin and got > k and k < len(outs[fo]) - 1)
            offered = can and rng.random() < 0.8
        dut.u_out_valid.value = int(offered)
        if offered:
            dut.u_out_data.value = outs[fo][k]
            dut.u_out_last.value = int(k == len(outs[fo]) - 1)
        await ReadOnly()
        if int(dut.u_in_valid.value) and int(dut.u_in_ready.value):
            log["in"][-1].append(int(dut.u_in_data.value))
            got += 1
            if int(dut.u_in_last.value):
                fin, got = fin + 1, 0
                log["in"].append([])
        if offered and int(dut.u_out_ready.value):
            log["job_last"].append(int(dut.u_job_last.value))
            offered = False
            k += 1
            if k == len(outs[fo]):
                fo, k = fo + 1, 0
        await RisingEdge(dut.clk)
    dut.u_out_valid.value = 0
    dut.u_in_ready.value = 0
    log["in"] = log["in"][:-1]


@cocotb.test()
async def feed_matches_golden(dut):
    dut.u_out_valid.value = 0
    dut.u_in_ready.value = 0
    await start_clock_and_reset(dut)
    mon = attach(dut, streams=["u_in", "u_out", "out"], reqrsp={
        "max_burst": MP["MAX_BURST"], "page_bytes": MP["PAGE_BYTES"],
        "beat_bytes": MP["BEAT_BYTES"]})
    rng = random.Random(5)
    jobs = [(1, 0, 0), (5, 0, 0xAAAAAAAA), (40, 0, 0), (130, 0, 0x0F0F0F0F), (24, 8, 0),
            (25, 8, 0x80000001), (12, 1, 0)]
    for k, (beats, frame_beats, pattern) in enumerate(jobs):
        image = image_for(beats, MP, k)
        bb = MP["BEAT_BYTES"]
        mem = {BASE + i: image[i:i + bb] for i in range(0, len(image), bb)}
        env = UnitEnv(dut, mem, [frame_beats, pattern], seed=k)
        outs = [[rng.getrandbits(P["OUT_W"]) for _ in range(rng.randint(1, 9))]
                for _ in frame_sizes(beats, frame_beats)]
        log = {"in": [[]], "job_last": []}
        unit = cocotb.start_soon(stand_in_unit(dut, outs, rng, log))
        runner = cocotb.start_soon(env.run(80 * (beats + 10 * len(outs)) + 300))
        await env.start_job(BASE, beats, 0)
        await runner
        await unit
        want_reqs, want_in, want_out = run(image, beats, outs, MP, P, BASE, frame_beats)
        frames_in = want_in if frame_beats else [want_in]
        assert env.reqs == want_reqs, f"job {k}: requests"
        assert log["in"] == frames_in, f"job {k}: the unit's input frames"
        assert b"".join(env.out) == want_out, f"job {k}: output beats"
        assert env.lasts == [len(want_out) // MP["OUT_BYTES"] - 1], f"job {k}: out_last"
        assert log["job_last"] == [0] * (len(log["job_last"]) - 1) + [1], f"job {k}: job_last"
        assert env.dones == 1, f"job {k}: done pulses {env.dones}"
        await RisingEdge(dut.clk)
    mon.check()
