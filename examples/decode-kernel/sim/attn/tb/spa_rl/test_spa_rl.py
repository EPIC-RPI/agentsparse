"""cocotb test of hw/rtl/spa_rl.sv: model/op_spa.py::level_product for every code at every
read width over the extreme and seeded page ranges."""

import cocotb
import numpy as np
from cocotb.triggers import Timer

from op_spa import level_product


@cocotb.test()
async def every_code_every_width(dut):
    rng = np.random.default_rng(21)
    ranges = [(-127, 127), (0, 0), (-127, -127), (5, 6)]
    ranges += [tuple(sorted(int(v) for v in rng.integers(-127, 128, 2))) for _ in range(6)]
    for lo, hi in ranges:
        dut.lo.value, dut.hi.value = lo & 0xFF, hi & 0xFF
        for np_ in (1, 2, 3, 4):
            dut.np.value = np_
            want = level_product(np.arange(256), 2 * np_, lo, hi)
            for c in range(256):
                dut.code.value = c
                await Timer(1, "ns")
                assert int(dut.rl.value) == int(want[c]), (lo, hi, np_, c)
