"""abs_mag against model/topk_matvec.py::magnitude: every ACT_W-bit value."""
from __future__ import annotations

import cocotb
import numpy as np
from cocotb.triggers import Timer
from config import PARAMS
from topk_matvec import ACT_MAX, ACT_MIN, magnitude


@cocotb.test()
async def test_every_value(dut):
    values = np.arange(ACT_MIN, ACT_MAX + 1)
    expected = magnitude(values)
    for v, e in zip(values, expected):
        dut.value.value = int(v) & ((1 << PARAMS["ACT_W"]) - 1)
        await Timer(1, unit="ns")
        assert int(dut.mag.value) == int(e), f"|{v}|: {int(dut.mag.value)} != {e}"
