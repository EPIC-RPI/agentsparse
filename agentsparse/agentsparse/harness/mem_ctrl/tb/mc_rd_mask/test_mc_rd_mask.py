"""cocotb test of rtl/mc_rd_mask.sv: every read beat leaves with the same entry, transformed as
the golden function says, after the module's stated latency, one beat per cycle."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.mem_ctrl.model import rd_mask
from agentsparse.harness.mem_ctrl.tb.common import P, reset

LATENCY = {"mc_rd_pass": 0, "mc_rd_mask": 1}["mc_rd_mask"]


def golden(beat, cfg):
    return rd_mask.mask_beat(beat, cfg, P)


@cocotb.test()
async def slot_matches_golden(dut):
    await reset(dut, {"in_valid": 0, "in_data": 0, "in_slot": 0, "cfg": 0})
    rng = random.Random(14)
    for cfg in (0, 1, 4, 9, 15, 16, 31):
        await RisingEdge(dut.clk)
        dut.cfg.value = cfg
        sent, got = [], []
        for cyc in range(300):
            await RisingEdge(dut.clk)
            v = int(rng.random() < 0.8 and cyc < 290)
            b, s = rng.randbytes(P["BEAT_BYTES"]), rng.randrange(P["QUEUE_DEPTH"])
            dut.in_valid.value, dut.in_slot.value = v, s
            dut.in_data.value = int.from_bytes(b, "little")
            await ReadOnly()
            if v:
                sent.append((cyc, s, golden(b, cfg)))
            if int(dut.out_valid.value):
                got.append((cyc - LATENCY, int(dut.out_slot.value),
                            int(dut.out_data.value).to_bytes(P["BEAT_BYTES"], "little")))
        assert got == sent, f"cfg {cfg}"
