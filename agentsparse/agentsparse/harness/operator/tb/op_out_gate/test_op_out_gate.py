"""cocotb test of rtl/op_out_gate.sv: the beats passed to the drain and the drain's last
beat equal model/feed.py::gate (capacity above, at and below the output; beats beyond it
accepted and dropped), with random valid and drain ready."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.operator.model import feed
from agentsparse.harness.operator.tb.common import P, start_clock_and_reset


@cocotb.test()
async def gate_matches_golden(dut):
    await start_clock_and_reset(dut, low=("start", "u_valid", "d_ready"))
    bb = P["BEAT_BYTES"]
    for k, (frames, per, cap) in enumerate([(3, 4, 4096), (3, 4, 12 * bb), (3, 4, 5 * bb),
                                            (2, 2, 0)]):
        r = random.Random(k)
        beats = [(bytes([k, i]) * (bb // 2), i % per == per - 1) for i in range(frames * per)]
        dut.frames.value, dut.out_bytes.value = frames, cap
        dut.start.value = 1
        await RisingEdge(dut.clk)
        dut.start.value = 0
        sent, written, last_at = 0, [], None
        while sent < len(beats):
            dut.u_valid.value = int(r.random() < 0.7)
            dut.u_data.value = int.from_bytes(beats[sent][0], "little")
            dut.u_last.value = int(beats[sent][1])
            dut.d_ready.value = int(r.random() < 0.7)
            await ReadOnly()
            if int(dut.d_valid.value) and int(dut.d_ready.value):
                written.append(int(dut.d_data.value).to_bytes(bb, "little"))
                if int(dut.d_last.value) and last_at is None:
                    last_at = len(written) - 1
            if int(dut.u_valid.value) and int(dut.u_ready.value):
                sent += 1
            await RisingEdge(dut.clk)
        dut.u_valid.value = 0
        want = feed.gate(beats, frames, cap, bb)
        assert b"".join(written) == want["written"] and last_at == want["last_at"], k
        await RisingEdge(dut.clk)
