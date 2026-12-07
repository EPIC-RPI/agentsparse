"""abs_mag against model/sparsify.py::magnitude: every DATA_W-bit value when that is at
most 2**16 values, otherwise the edges plus 4096 random values."""

from __future__ import annotations

import cocotb
import numpy as np
from cocotb.triggers import Timer
from config import PARAMS
from sparsify import DATA_MAX, DATA_MIN, magnitude

DATA_W = PARAMS["DATA_W"]


def _values() -> np.ndarray:
    if DATA_W <= 16:
        return np.arange(DATA_MIN, DATA_MAX + 1)
    rng = np.random.default_rng(1)
    edges = [DATA_MIN, DATA_MIN + 1, -1, 0, 1, DATA_MAX - 1, DATA_MAX]
    return np.concatenate([edges, rng.integers(DATA_MIN, DATA_MAX + 1, 4096)])


@cocotb.test()
async def test_magnitude(dut):
    values = _values()
    golden = magnitude(values)
    for v, want in zip(values, golden, strict=True):
        dut.value.value = int(v) & ((1 << DATA_W) - 1)
        await Timer(1, unit="ns")
        got = dut.mag.value.to_unsigned()
        assert got == want, f"|{v}|: got {got}, golden {want}"
