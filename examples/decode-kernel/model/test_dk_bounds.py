"""Accumulator widths (contract 3.3, C3; a review): at the extreme row (every
weight code -8, every mantissa 65,535, every operand 255) the exact sum needs the bits
the contract derives, the emulator and the stand-in compute it exactly, and a stand-in
accumulator one bit narrower is wrong. The run-level check is in test_dk_toyd.py."""

from __future__ import annotations

import numpy as np
import pytest

import dk_emu as E
import dk_standin as S


def _signed_bits(v: int) -> int:
    return (abs(v) - (1 if v < 0 else 0)).bit_length() + 1


def _standin(acc_bits, rows):
    k = object.__new__(S.StandIn)
    k.cfg = type("C", (), {"GROUP": 32})
    k.d = S.Defects(acc_bits=acc_bits)
    k.mat = {("x", 0): rows}
    k.step = 0
    return k


@pytest.mark.parametrize("d_in, need", [(2048, 39), (8192, 41)])
def test_extreme_block_row(d_in, need):
    g = d_in // 32
    w = np.full((1, d_in), -8, dtype=np.int8)
    m = np.full((1, g), 65535, dtype=np.uint16)
    xd = np.full(d_in, 255)
    acc = int(E.lin_acc(w, m, xd, 32)[0])
    assert acc == -8 * 255 * 32 * 65535 * g and _signed_bits(acc) == need <= 48
    rows = [(0, [65535] * g, [-8] * d_in)]
    exact = _standin(None, rows).linear("x", 0, [255] * d_in, 0, np.float32(1.0))
    assert exact == [S.i2f(acc)]
    assert _standin(need, rows).linear("x", 0, [255] * d_in, 0, np.float32(1.0)) == exact
    assert _standin(need - 1, rows).linear("x", 0, [255] * d_in, 0, np.float32(1.0)) != exact


def test_extreme_head_row_l1b():
    """The head (8-bit weights, w = 16 hi + lo = -128): 2,048 x 128 x 255 x 65,535,
    43 bits signed, as contract 3.3 derives."""
    acc = -128 * 255 * 2048 * 65535
    assert _signed_bits(acc) == 43
