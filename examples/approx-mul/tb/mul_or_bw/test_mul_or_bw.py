"""mul_or_bw against model/approx_mul.py::mul_or_bw on every operand pair (65,536 at W = 8),
at the point's K and C_BW (config.PARAMS, after overrides)."""

from __future__ import annotations

import cocotb
from approx_mul import all_pairs, mul_or_bw
from cocotb.triggers import Timer
from config import PARAMS

W, K, C = PARAMS["W"], PARAMS["K"], PARAMS["C_BW"]


@cocotb.test()
async def test_every_pair(dut):
    a, b = all_pairs(W)
    want = mul_or_bw(a, b, K, C, W) & ((1 << (2 * W)) - 1)  # expected y bits, from the golden
    mask = (1 << W) - 1
    bad = []
    for i in range(a.size):
        dut.a.value = int(a[i]) & mask
        dut.b.value = int(b[i]) & mask
        await Timer(1, unit="ns")
        got = dut.y.value.to_unsigned()
        if got != int(want[i]):
            bad.append((int(a[i]), int(b[i]), got, int(want[i])))
    assert not bad, f"{len(bad)} of {a.size} pairs differ (K={K}, C={C}); first {bad[:5]}"
    dut._log.info(f"{a.size} pairs bit-exact at K={K}, C={C}")
