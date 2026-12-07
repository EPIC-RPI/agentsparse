"""cocotb test of rtl/st_frames.sv against model/feed.py::frame_sizes and kernel_output:
input frame ends every frame_beats beats (and on the job's last), the unit's output frames
re-cut into read beats with out_last only on the final one, job_last on the job's last unit
word, one done pulse; random beat arrival, unit offers and kernel ready."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.memory_path.tb.common import P as MP
from agentsparse.harness.memory_path.tb.common import start_clock_and_reset
from agentsparse.harness.stream.model.feed import frame_sizes, kernel_output
from agentsparse.harness.stream.tb.common import P


async def one_job(dut, rng, n_beats, frame_beats):
    sizes = frame_sizes(n_beats, frame_beats)
    outs = [[rng.getrandbits(P["OUT_W"]) for _ in range(rng.randint(1, 5))] for _ in sizes]
    ends = []  # beat indices the hardware marked as frame ends
    k_beats, k_lasts, job_lasts, dones = [], [], [], 0
    sent = fin = fo = wo = 0
    offered = False
    dut.frame_beats.value = frame_beats
    dut.start.value = 1
    await RisingEdge(dut.clk)
    dut.start.value = 0
    for _ in range(40 * (n_beats + 20)):
        b_fire = sent < n_beats and rng.random() < 0.6
        dut.b_valid.value = int(b_fire)
        dut.b_ready.value = int(b_fire)
        dut.b_last.value = int(sent == n_beats - 1)
        if not offered and fo < len(outs) and (fo < fin or wo < len(outs[fo]) - 1) \
                and rng.random() < 0.7:
            offered = True
        dut.u_out_valid.value = int(offered)
        if offered:
            dut.u_out_data.value = outs[fo][wo]
            dut.u_out_last.value = int(wo == len(outs[fo]) - 1)
        dut.k_ready.value = int(rng.random() < 0.6)
        await ReadOnly()
        if b_fire:
            if int(dut.b_frame_last.value):
                ends.append(sent)
                fin += 1
            sent += 1
        if offered and int(dut.u_out_ready.value):
            job_lasts.append(int(dut.job_last.value))
            offered = False
            wo += 1
            if wo == len(outs[fo]):
                fo, wo = fo + 1, 0
        if int(dut.k_valid.value) and int(dut.k_ready.value):
            k_beats.append(int(dut.k_data.value).to_bytes(MP["BEAT_BYTES"], "little"))
            k_lasts.append(int(dut.k_last.value))
        dones += int(dut.done.value)
        await RisingEdge(dut.clk)
        if dones:
            break
    want_ends = [sum(sizes[:i + 1]) - 1 for i in range(len(sizes))]
    assert ends == want_ends, f"frame ends {ends} != {want_ends}"
    assert b"".join(k_beats) == kernel_output(outs, MP, P), "kernel output"
    assert k_lasts == [0] * (len(k_beats) - 1) + [1], "k_last only on the final beat"
    assert job_lasts == [0] * (len(job_lasts) - 1) + [1], "job_last on the last unit word"
    assert dones == 1


@cocotb.test()
async def frames_match_golden(dut):
    dut.b_valid.value = dut.b_ready.value = dut.u_out_valid.value = dut.start.value = 0
    await start_clock_and_reset(dut)
    rng = random.Random(8)
    for n, fb in ((1, 0), (5, 0), (12, 4), (13, 4), (9, 1), (30, 7), (6, 6), (6, 9)):
        await one_job(dut, rng, n, fb)
        await RisingEdge(dut.clk)
