"""Twin of ``rtl/mul_udm.sv``: sign-magnitude product over under-designed 2x2 blocks."""

from __future__ import annotations

import numpy as np

from ._bits import check_range, operands

NAME = "mul_udm"
W_A, W_B, W_Y = 8, 8, 16
DIGITS = W_A // 2  # 2-bit digits per operand magnitude


def udm2(x: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The 2x2 block: exact product of 2-bit digits except 3 * 3 -> 7."""
    return np.where((x == 3) & (z == 3), 7, x * z)


def magnitude_product(ma: np.ndarray, mb: np.ndarray) -> np.ndarray:
    """Approximate product of unsigned 8-bit magnitudes: every block at its weight."""
    total = np.zeros(np.broadcast(ma, mb).shape, dtype=np.int64)
    for i in range(DIGITS):
        for j in range(DIGITS):
            total += udm2((ma >> (2 * i)) & 3, (mb >> (2 * j)) & 3) << (2 * (i + j))
    return total


def numerical(a: np.typing.ArrayLike, b: np.typing.ArrayLike) -> np.ndarray:
    """Approximate product for signed 8-bit operands, as int64."""
    a64, b64 = operands(a, b)
    check_range(a64, W_A, "a")
    check_range(b64, W_B, "b")
    mag = magnitude_product(np.abs(a64), np.abs(b64))
    return np.where((a64 < 0) ^ (b64 < 0), -mag, mag)
