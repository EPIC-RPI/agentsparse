"""cocotb test of hw/rtl/l4_mpick.sv (combinational, no clock) against
model/l4.py::mpick: every slice index of random mantissa words, block and head rows."""

import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import Timer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4_tb import P, l4  # noqa: E402

from agentsparse.flow.tb import report  # noqa: E402


@cocotb.test()
async def mpick_matches_golden(dut):
    rng = random.Random(2)
    n = 0
    for k in range(300):
        word = rng.getrandbits(P["BEAT_W"]) if k % 5 else l4.mask(P["BEAT_W"])
        head, mrow = int(rng.random() < 0.3), rng.getrandbits(P["M_W"])
        dut.mword.value, dut.msel.value, dut.head.value, dut.mrow.value = word, k % 8, head, mrow
        await Timer(1, unit="ns")                     # no clock: let the logic settle
        got = (int(dut.m0.value), int(dut.m1.value))
        assert got == l4.mpick(word, k % 8, bool(head), mrow), k
        n += 1
    report(vectors=n)
