"""cocotb test of hw/rtl/spa_deq.sv against model/op_spa.py::deq_lane (its rl input from
level_product, spa_rl's golden): every stored byte at
every read width in every mode over seeded page ranges and the extremes, and the levels
divide over every (r, L) pair (r = hi - lo from 0 to 254, every code at 8 bits)."""

import cocotb
import numpy as np
from cocotb.triggers import Timer

from op_spa import MODE_LEVELS, deq_lane, level_product


async def _check(dut, codes, np_, mode, lo, hi):
    want = deq_lane(np.asarray(codes), 2 * np_, mode, lo, hi)
    dut.np.value, dut.mode.value = np_, mode
    dut.lo.value = lo & 0xFF
    rls = level_product(np.asarray(codes), 2 * np_, lo, hi)  # spa_rl's output, an input here
    for c, w, rl in zip(codes, want, rls, strict=True):
        dut.code.value, dut.rl.value = int(c), int(rl) if mode == MODE_LEVELS else 0
        await Timer(1, "ns")
        got = dut.val.value.to_signed()
        assert got == int(w), f"code {c} np {np_} mode {mode} lo {lo} hi {hi}: {got} != {w}"


@cocotb.test()
async def every_byte_every_width_every_mode(dut):
    rng = np.random.default_rng(11)
    ranges = [(-127, 127), (0, 0), (-127, -127), (127, 127), (-1, 0)]
    ranges += [tuple(sorted(int(v) for v in rng.integers(-127, 128, 2))) for _ in range(6)]
    codes = list(range(256))
    for mode in range(4):
        for np_ in (1, 2, 3, 4):
            for lo, hi in (ranges if mode == MODE_LEVELS else ranges[:1]):
                await _check(dut, codes, np_, mode, lo, hi)


@cocotb.test()
async def levels_divide_every_r_and_code(dut):
    for r in range(255):
        await _check(dut, list(range(256)), 4, MODE_LEVELS, -127, -127 + r)
