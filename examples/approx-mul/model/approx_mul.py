"""Golden model of the lower-OR approximate multiplier (contract.md, sections 1 and 6).

An 8x8 signed product is a sum of partial-product bits arranged in columns (column c is
worth 2**c). The approximation keeps every partial-product bit exactly as an exact
multiplier generates it, but treats the K least significant columns differently:

- columns c >= K are summed exactly (with carries), as in an exact multiplier;
- each column c < K is replaced by the OR of its bits: one output bit, no carry out;
- optionally a constant C is added to the result when both operands are non-zero.

K = 0 is the exact multiplier. Two ways of producing the partial products are modelled,
because the choice decides what the low columns hold for small negative operands:

- ``mul_or_bw``: two's complement Baugh-Wooley array (as the library's ``mul_trunc6``).
  A small negative operand such as -1 has all of its low bits set, so its low columns are
  full of ones and the OR loses most of them; every product is biased the same way.
- ``mul_or_sm``: sign-magnitude. Multiply |a| by |b| with an unsigned array, reduce, then
  negate when the signs differ. Small magnitudes have few bits, and the error always
  shrinks the magnitude, so it changes sign with the product.

One function per hardware module: ``mul_or_bw`` is ``hw/rtl/mul_or_bw.sv`` and
``mul_or_sm`` is ``hw/rtl/mul_or_sm.sv``. Everything works on signed int64 NumPy arrays.
"""

from __future__ import annotations

import numpy as np

W_DEFAULT = 8  # operand bits of the cells built here (config.PARAMS["W"])


def bit(x: np.ndarray, i: int) -> np.ndarray:
    """Bit ``i`` of the two's complement encoding of ``x`` (0 or 1)."""
    return (x >> i) & 1


def to_signed(x: np.ndarray, width: int) -> np.ndarray:
    """The low ``width`` bits of ``x`` read as a two's complement number."""
    x = x & ((1 << width) - 1)
    return np.where(x >= 1 << (width - 1), x - (1 << width), x)


def _operands(a: np.typing.ArrayLike, b: np.typing.ArrayLike, w: int
              ) -> tuple[np.ndarray, np.ndarray]:
    a64, b64 = np.broadcast_arrays(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    for x, name in ((a64, "a"), (b64, "b")):
        if x.size and (x.min() < lo or x.max() > hi):
            raise ValueError(f"{name} outside the signed {w}-bit range [{lo}, {hi}]")
    return a64, b64


def bw_rows(a: np.ndarray, b: np.ndarray, w: int = W_DEFAULT) -> list[np.ndarray]:
    """Baugh-Wooley rows, already shifted to their columns (the constant is separate).

    Row j < w-1 holds a[w-2:0] & b[j] at columns j..j+w-2 and ~(a[w-1] & b[j]) at column
    j+w-1. Row w-1 holds ~(a[w-2:0] & b[w-1]) at columns w-1..2w-3 and a[w-1] & b[w-1] at
    column 2w-2. Their sum plus ``bw_const(w)`` is a * b modulo 2**(2w).
    """
    low = (1 << (w - 1)) - 1  # operand bits below the sign bit
    out = []
    for j in range(w - 1):
        pp = (a & low) * bit(b, j)
        neg = 1 - (bit(a, w - 1) & bit(b, j))
        out.append(((neg << (w - 1)) | pp) << j)
    last = ((bit(a, w - 1) & bit(b, w - 1)) << (w - 1)) | (~((a & low) * bit(b, w - 1)) & low)
    out.append(last << (w - 1))
    return out


def bw_const(w: int = W_DEFAULT) -> int:
    """The Baugh-Wooley constant 2**w + 2**(2w-1): columns w and 2w-1, never below K <= w."""
    return (1 << w) | (1 << (2 * w - 1))


def magnitude(x: np.ndarray, w: int = W_DEFAULT) -> np.ndarray:
    """|x| as a w-bit unsigned number (the magnitude of -2**(w-1) is 2**(w-1), which fits)."""
    return np.abs(x) & ((1 << w) - 1)


def sm_rows(ma: np.ndarray, mb: np.ndarray, w: int = W_DEFAULT) -> list[np.ndarray]:
    """Unsigned array rows of |a| * |b|: row j is ma & b[j], shifted to column j."""
    return [(ma * bit(mb, j)) << j for j in range(w)]


def column_split(rows: list[np.ndarray], k: int) -> tuple[np.ndarray, np.ndarray]:
    """``(high_sum, low_or)``: the exact sum of every row bit in columns >= k, and the
    bitwise OR of every row bit in columns < k (one bit per column, no carries)."""
    low_mask = (1 << k) - 1
    high = np.zeros_like(rows[0])
    low = np.zeros_like(rows[0])
    for r in rows:
        high = high + (r & ~low_mask)
        low = low | (r & low_mask)
    return high, low


def nonzero(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """1 where both operands are non-zero: the correction is added only there, so a zero
    operand still gives a zero product (provisional assumption A3 in contract.md)."""
    return ((a != 0) & (b != 0)).astype(np.int64)


def mul_or_bw(a: np.typing.ArrayLike, b: np.typing.ArrayLike, k: int, c: int = 0,
              w: int = W_DEFAULT) -> np.ndarray:
    """Lower-OR product over the Baugh-Wooley array, as int64 (2w-bit two's complement)."""
    a64, b64 = _operands(a, b, w)
    high, low = column_split(bw_rows(a64, b64, w), k)
    total = high + bw_const(w) + low + c * nonzero(a64, b64)
    return to_signed(total, 2 * w)


def mul_or_sm(a: np.typing.ArrayLike, b: np.typing.ArrayLike, k: int, c: int = 0,
              w: int = W_DEFAULT) -> np.ndarray:
    """Lower-OR product over the sign-magnitude array, as int64 (2w-bit two's complement)."""
    a64, b64 = _operands(a, b, w)
    high, low = column_split(sm_rows(magnitude(a64, w), magnitude(b64, w), w), k)
    mag = high + low + c * nonzero(a64, b64)
    negative = bit(a64, w - 1) ^ bit(b64, w - 1)
    return to_signed(np.where(negative == 1, -mag, mag), 2 * w)


FORMS = {"bw": mul_or_bw, "sm": mul_or_sm}


def all_pairs(w: int = W_DEFAULT) -> tuple[np.ndarray, np.ndarray]:
    """Every operand pair, ``a`` major (65,536 at w = 8)."""
    v = np.arange(-(1 << (w - 1)), 1 << (w - 1), dtype=np.int64)
    return np.repeat(v, v.size), np.tile(v, v.size)


def correction(form: str, k: int, w: int = W_DEFAULT) -> int:
    """The correction constant C of the corrected cell (contract.md, assumption A2).

    Over every pair with both operands non-zero, the uncorrected cell's shortfall is
    averaged and rounded to the nearest integer: the shortfall of the value for ``bw``
    (its error has one sign), of the magnitude for ``sm`` (its signed error averages to
    zero by symmetry, the magnitude error does not). Calibrated on uniform operands.
    """
    a, b = all_pairs(w)
    nz = nonzero(a, b) == 1
    exact = a * b
    y = FORMS[form](a, b, k, 0, w)
    short = (exact - y) if form == "bw" else (np.abs(exact) - np.abs(y))
    return int(np.rint(short[nz].mean()))
