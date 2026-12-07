"""cocotb test of rtl/mc_req_dedup.sv: the transactions it passes to the queue under random
gaps and back-pressure equal model/slots.py::req_dedup of those it accepted."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.mem_ctrl.model.slots import req_dedup
from agentsparse.harness.mem_ctrl.tb.common import P, reset


@cocotb.test()
async def slot_matches_golden(dut):
    await reset(dut, {"in_valid": 0, "in_addr": 0, "in_tag": 0, "in_last": 0, "out_ready": 0,
                      "cfg": 0, "q_count": 0})
    for cfg in (1, 0):
        rng = random.Random(11 + cfg)
        await RisingEdge(dut.clk)
        dut.cfg.value = cfg
        fired, out = [], []
        for _ in range(1500):
            await RisingEdge(dut.clk)
            a = rng.choice([5, 6, 7, rng.getrandbits(P["TX_AW"])])
            dut.in_valid.value = int(rng.random() < 0.7)
            dut.in_addr.value, dut.in_tag.value = a, rng.getrandbits(P["TAG_W"])
            dut.in_last.value = rng.getrandbits(1)
            dut.out_ready.value = int(rng.random() < 0.7)
            dut.q_count.value = rng.randrange(P["QUEUE_DEPTH"] + 1)
            await ReadOnly()
            if int(dut.in_valid.value) and int(dut.in_ready.value):
                fired.append((int(dut.in_addr.value), int(dut.in_tag.value),
                              bool(int(dut.in_last.value))))
            if int(dut.out_valid.value) and int(dut.out_ready.value):
                out.append((int(dut.out_addr.value), int(dut.out_tag.value),
                            bool(int(dut.out_last.value)), bool(int(dut.out_reuse.value))))
        assert out == req_dedup(fired, cfg)
