"""Tests of the golden model (model/approx_mul.py) and the generated cells (or_cells.py).

The error of a lower-OR product is tied to an independent closed form: for every column
c < K with n_c set partial-product bits, the OR keeps 1 where the sum keeps n_c, so the
product loses sum_c 2**c * (n_c - min(n_c, 1)); nothing else changes.
"""

from __future__ import annotations

import numpy as np
import or_cells
import pytest
from approx_mul import (
    all_pairs,
    bit,
    correction,
    magnitude,
    mul_or_bw,
    mul_or_sm,
)
from config import PARAMS

W = PARAMS["W"]
A, B = all_pairs(W)
EXACT = A * B
KS = (0, 1, 2, 3, 4, 5, 6, 7)


def column_loss(xa: np.ndarray, xb: np.ndarray, k: int) -> np.ndarray:
    """sum over columns c < k of 2**c * (n_c - [n_c > 0]), n_c = set bits xa[i] & xb[j],
    i + j = c, of two unsigned operands (the positive-bit part of either array)."""
    loss = np.zeros_like(xa)
    for c in range(k):
        n = sum(bit(xa, i) & bit(xb, c - i) for i in range(c + 1) if i < W and c - i < W)
        loss += (n - np.minimum(n, 1)) << c
    return loss


@pytest.mark.parametrize("k", KS)
def test_bw_loses_exactly_the_or_columns(k):
    # For k <= W-1 the low columns of the Baugh-Wooley array hold only a[i] & b[j] with
    # i, j < W-1, i.e. the bits of the operands' low W-1 bits.
    low = (1 << (W - 1)) - 1
    want = EXACT - column_loss(A & low, B & low, k)
    np.testing.assert_array_equal(mul_or_bw(A, B, k), want)


@pytest.mark.parametrize("k", (*KS, 8))
def test_sm_loses_exactly_the_or_columns_of_the_magnitudes(k):
    ma, mb = magnitude(A, W), magnitude(B, W)
    mag = ma * mb - column_loss(ma, mb, k)
    want = np.where((A < 0) ^ (B < 0), -mag, mag)
    np.testing.assert_array_equal(mul_or_sm(A, B, k), want)


@pytest.mark.parametrize("form", (mul_or_bw, mul_or_sm))
def test_k0_is_exact_and_correction_needs_both_operands(form):
    np.testing.assert_array_equal(form(A, B, 0), EXACT)
    y = form(A, B, 0, 5)
    np.testing.assert_array_equal(y[(A == 0) | (B == 0)], 0)


def test_bw_at_k_w_loses_the_sign_column_even_on_zero():
    # At K = W column W-1 holds ~(a[W-1] & b[0]) and ~(a[0] & b[W-1]); for a = 0 both are 1
    # and the exact sum carries them away, the OR keeps one: the product is -2**(W-1).
    y = mul_or_bw(np.zeros(4, dtype=np.int64), np.array([1, 2, 3, 4]), W)
    np.testing.assert_array_equal(y, -(1 << (W - 1)))


def test_small_negative_operands():
    # -1 * -1: Baugh-Wooley low columns are full of ones; sign-magnitude has one bit.
    assert int(mul_or_sm(-1, -1, 6)) == 1
    assert int(mul_or_bw(-1, -1, 6)) == 1 - int(column_loss(np.array(127), np.array(127), 6))
    assert int(mul_or_bw(-1, -1, 6)) < -200


def test_sm_is_sign_symmetric():
    keep = (A != -(1 << (W - 1))) & (B != -(1 << (W - 1)))
    a, b = A[keep], B[keep]
    for k in (4, 6):
        np.testing.assert_array_equal(mul_or_sm(-a, b, k, 3), -mul_or_sm(a, b, k, 3))


def test_k2_hand_count():
    # Only column 1 can hold two bits (a0 b1 and a1 b0); the OR then loses 2.
    e = mul_or_sm(A, B, 2) - EXACT
    assert set(np.unique(e)) <= {-2, 0, 2}
    assert np.mean(np.abs(e)) == pytest.approx(0.125)


@pytest.mark.parametrize("form", ("bw", "sm"))
def test_correction_is_the_rounded_mean_shortfall(form):
    f = {"bw": mul_or_bw, "sm": mul_or_sm}[form]
    nz = (A != 0) & (B != 0)
    for k in (2, 4, 6, 8):
        c = correction(form, k)
        y0, y1 = f(A, B, k), f(A, B, k, c)
        short0 = (EXACT - y0) if form == "bw" else (np.abs(EXACT) - np.abs(y0))
        short1 = (EXACT - y1) if form == "bw" else (np.abs(EXACT) - np.abs(y1))
        assert c == int(np.rint(short0[nz].mean()))
        assert abs(short1[nz].mean()) <= 0.5 + 1e-9


def test_config_derives_the_constants():
    on = bool(PARAMS["CORR"])
    assert PARAMS["C_BW"] == (correction("bw", PARAMS["K"], W) if on else 0)
    assert PARAMS["C_SM"] == (correction("sm", PARAMS["K"], W) if on else 0)


def test_twins_are_the_golden_functions_and_files_are_current():
    for v in or_cells.VARIANTS:
        f = {"bw": mul_or_bw, "sm": mul_or_sm}[v["form"]]
        twin = getattr(or_cells, v["name"])
        np.testing.assert_array_equal(twin(A, B), f(A, B, v["k"], v["c"]))
    assert or_cells.check_generated() == []
