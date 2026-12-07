"""Random inputs, any sequence (protocol-keeping or not, resets in between), into the new
and the reference asp_width; every output must agree in every cycle. ``ASP_CYCLES`` and
``ASP_SEED`` set the length and the seed."""

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly

OUTS = ("in_ready", "out_valid", "out_data", "out_last")


@cocotb.test()
async def outputs_agree_every_cycle(dut):
    rng = random.Random(int(os.environ.get("ASP_SEED", "1")))
    cycles = int(os.environ.get("ASP_CYCLES", "20000"))
    in_w = len(dut.in_data)
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    checked = 0
    for cycle in range(cycles):
        await FallingEdge(dut.clk)
        if cycle > 2:
            dut.rst_n.value = int(rng.random() > 0.005)
        dut.in_valid.value = int(rng.random() < 0.7)
        dut.in_last.value = int(rng.random() < 0.15)
        dut.out_ready.value = int(rng.random() < 0.6)
        dut.in_data.value = rng.getrandbits(in_w)
        await ReadOnly()
        if cycle < 3:  # registers start at (different) random values until the first reset
            checked += 1
            continue
        for name in OUTS:
            new = getattr(dut, f"new_{name}").value
            ref = getattr(dut, f"ref_{name}").value
            assert str(new) == str(ref), f"cycle {cycle}: {name} new {new} ref {ref}"
        checked += 1
    assert checked == cycles
