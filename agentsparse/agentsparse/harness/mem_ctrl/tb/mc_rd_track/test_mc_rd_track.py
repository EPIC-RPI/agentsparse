"""cocotb test of rtl/mc_rd_track.sv: read beats returned in RD order are labelled with
the RD's entry, as model/rdpath.py::track pairs them."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.mem_ctrl.model.rdpath import track
from agentsparse.harness.mem_ctrl.tb.common import P, reset


@cocotb.test()
async def track_matches_golden(dut):
    await reset(dut, {"rd_fire": 0, "rd_slot": 0, "dram_valid": 0, "dram_data": 0})
    rng = random.Random(13)
    slots, beats, got, out = [], [], [], 0
    for _ in range(2000):
        await RisingEdge(dut.clk)
        fire = len(slots) - len(beats) < P["QUEUE_DEPTH"] and rng.random() < 0.4
        dut.rd_fire.value = int(fire)
        dut.rd_slot.value = s = rng.randrange(P["QUEUE_DEPTH"])
        back = len(beats) < len(slots) and rng.random() < 0.4  # only data for an RD out
        b = rng.randbytes(P["BEAT_BYTES"])
        dut.dram_valid.value = int(back)
        dut.dram_data.value = int.from_bytes(b, "little")
        await ReadOnly()
        assert not int(dut.lost.value)
        if back:
            beats.append(b)
            got.append((int(dut.beat_slot.value),
                        int(dut.beat_data.value).to_bytes(P["BEAT_BYTES"], "little")))
            out += int(dut.beat_valid.value)
        if fire:
            slots.append(s)
    assert out == len(got) and got == track(slots, beats)
