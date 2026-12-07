"""Twin of ``rtl/mul_mitchell.sv``: Mitchell's logarithmic product of the magnitudes.

``numerical`` follows the RTL's steps (leading one, logarithm ``{k, x}``, log sum, antilog
shift); ``closed_form`` is Mitchell's two-case formula, used by the tests to tie the two.
"""

from __future__ import annotations

import numpy as np

from ._bits import check_range, operands

NAME = "mul_mitchell"
W_A, W_B, W_Y = 8, 8, 16
F = W_A - 1  # fraction bits of a logarithm


def leading_one(m: np.ndarray) -> np.ndarray:
    """Position of the highest set bit of ``m`` (0 for 0 and 1)."""
    k = np.zeros(m.shape, dtype=np.int64)
    for i in range(W_A):
        k = np.where((m >> i) & 1 == 1, i, k)
    return k


def logarithm(m: np.ndarray) -> np.ndarray:
    """``k * 2^F + x``: the characteristic and the F-bit fraction of the bits below it."""
    k = leading_one(m)
    x = (m << (F - k)) & ((1 << F) - 1)
    return k * (1 << F) + x


def magnitude_product(ma: np.ndarray, mb: np.ndarray) -> np.ndarray:
    """Antilog of the summed logarithms of unsigned 8-bit magnitudes (0 if either is 0)."""
    s = logarithm(ma) + logarithm(mb)
    chr_, frac = s >> F, s & ((1 << F) - 1)
    ant = (((1 << F) + frac) << chr_) >> F  # the right shift drops only zeros
    return np.where((ma == 0) | (mb == 0), 0, ant)


def closed_form(a: np.typing.ArrayLike, b: np.typing.ArrayLike) -> np.ndarray:
    """Mitchell's formula with integer fractions: with ``f = m - 2^k`` per operand and
    ``t = fa * 2^kb + fb * 2^ka``, the product is ``2^(ka+kb) + t`` when ``t < 2^(ka+kb)``
    (x1 + x2 < 1), else ``2 * t``."""
    a64, b64 = operands(a, b)
    ma, mb = np.abs(a64), np.abs(b64)
    ka, kb = leading_one(ma), leading_one(mb)
    t = (ma - (1 << ka)) * (1 << kb) + (mb - (1 << kb)) * (1 << ka)
    base = 1 << (ka + kb)
    mag = np.where(t < base, base + t, 2 * t)
    mag = np.where((ma == 0) | (mb == 0), 0, mag)
    return np.where((a64 < 0) ^ (b64 < 0), -mag, mag)


def numerical(a: np.typing.ArrayLike, b: np.typing.ArrayLike) -> np.ndarray:
    """Approximate product for signed 8-bit operands, as int64."""
    a64, b64 = operands(a, b)
    check_range(a64, W_A, "a")
    check_range(b64, W_B, "b")
    mag = magnitude_product(np.abs(a64), np.abs(b64))
    return np.where((a64 < 0) ^ (b64 < 0), -mag, mag)
