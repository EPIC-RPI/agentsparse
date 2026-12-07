"""cocotb test of rtl/mc_split.sv: the transactions it emits under random request gaps
and back-pressure equal model/split.py::split of the requests it accepted, in order."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.mem_ctrl.model.split import split
from agentsparse.harness.mem_ctrl.tb.common import P, reset


@cocotb.test()
async def split_matches_golden(dut):
    await reset(dut, {"req_valid": 0, "req_addr": 0, "req_beats": 0, "req_tag": 0,
                      "tx_ready": 0})
    rng = random.Random(10)
    accepted, txs = [], []
    req = None
    for _ in range(3000):
        await RisingEdge(dut.clk)
        if req is None and rng.random() < 0.7:
            n = rng.randint(1, P["MAX_BURST"])
            a = rng.getrandbits(P["ADDR_W"]) & ~(P["BEAT_BYTES"] - 1)
            a -= max(0, a % P["PAGE_BYTES"] + n * P["BEAT_BYTES"] - P["PAGE_BYTES"])
            req = (a, n, rng.getrandbits(P["TAG_W"]))  # never across a page (the rule)
        dut.req_valid.value = int(req is not None)
        if req is not None:
            dut.req_addr.value, dut.req_beats.value, dut.req_tag.value = req
        dut.tx_ready.value = int(rng.random() < 0.7)
        await ReadOnly()
        if int(dut.tx_valid.value) and int(dut.tx_ready.value):
            txs.append((int(dut.tx_addr.value), int(dut.tx_tag.value),
                        bool(int(dut.tx_last.value))))
        if req is not None and int(dut.req_ready.value):
            accepted.append(req)
            req = None
    want = [t for a, n, tag in accepted for t in split(a, n, tag, P)]
    assert len(accepted) > 100
    assert txs == want[:len(txs)] and len(want) - len(txs) <= P["MAX_BURST"]
