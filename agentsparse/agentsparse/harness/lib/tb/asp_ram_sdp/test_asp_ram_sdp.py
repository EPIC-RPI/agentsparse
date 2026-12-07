"""cocotb test of rtl/asp_ram_sdp.sv against model/asp_ram_sdp.py::ram_trace (every word
written, every word read back once, then seeded random writes and reads, including
same-address read-during-write). Parameters from ASP_TB_PARAMS."""

import json
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.lib.model.asp_ram_sdp import ram_trace

P = json.loads(os.environ.get("ASP_TB_PARAMS", '{"AW": 4, "DW": 32}'))


@cocotb.test()
async def ram_matches_golden(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    rng = random.Random(2)
    words = 1 << P["AW"]
    # Fill every word first so every later read has a defined golden value, then read
    # every word back once (the top word and the bottom one included, at any depth)
    # while writing at random, then mixed traffic.
    inputs = [(True, a, rng.getrandbits(P["DW"]), 0) for a in range(words)]
    inputs += [(rng.random() < 0.5, rng.randrange(words), rng.getrandbits(P["DW"]), a)
               for a in range(words)]
    for _ in range(600):
        wa = rng.randrange(words)
        ra = wa if rng.random() < 0.2 else rng.randrange(words)
        inputs.append((rng.random() < 0.5, wa, rng.getrandbits(P["DW"]), ra))
    expected = ram_trace(inputs, P["AW"])
    checked = 0
    for cyc, ((we, wa, wd, ra), exp) in enumerate(zip(inputs, expected, strict=True)):
        await RisingEdge(dut.clk)
        dut.wr_en.value = int(we)
        dut.wr_addr.value = wa
        dut.wr_data.value = wd
        dut.rd_addr.value = ra
        await ReadOnly()
        if exp is not None and cyc > words:
            assert int(dut.rd_data.value) == exp, f"cycle {cyc}: rd_data"
            checked += 1
    assert checked > 500 + words - 2
