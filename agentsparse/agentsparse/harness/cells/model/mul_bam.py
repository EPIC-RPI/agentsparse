"""Twin of ``rtl/mul_bam.sv``: sign-magnitude broken-array multiplier."""

from __future__ import annotations

import numpy as np

from ._bits import bit, check_range, operands

NAME = "mul_bam"
W_A, W_B, W_Y = 8, 8, 16
V, H = 6, 2  # default vertical and horizontal break levels


def kept(i: int, j: int, V: int = V, H: int = H) -> bool:  # noqa: N803 (module parameter names)
    """Whether partial-product bit ``|a|[i] & |b|[j]`` is in the broken array."""
    return j >= H and i + j >= V


def magnitude_product(ma: np.ndarray, mb: np.ndarray, V: int = V, H: int = H) -> np.ndarray:  # noqa: N803
    """Sum of the kept partial-product bits of unsigned 8-bit magnitudes."""
    total = np.zeros(np.broadcast(ma, mb).shape, dtype=np.int64)
    for j in range(W_B):
        for i in range(W_A):
            if kept(i, j, V, H):
                total += (bit(ma, i) & bit(mb, j)) << (i + j)
    return total


def numerical(a: np.typing.ArrayLike, b: np.typing.ArrayLike, V: int = V, H: int = H  # noqa: N803
              ) -> np.ndarray:
    """Approximate product for signed 8-bit operands, as int64."""
    if not (0 <= V <= W_Y - 1 and 0 <= H <= W_A):
        raise ValueError(f"mul_bam: V = {V}, H = {H} outside 0 <= V <= {W_Y - 1}, "
                         f"0 <= H <= {W_A}")
    a64, b64 = operands(a, b)
    check_range(a64, W_A, "a")
    check_range(b64, W_B, "b")
    mag = magnitude_product(np.abs(a64), np.abs(b64), V, H)
    return np.where((a64 < 0) ^ (b64 < 0), -mag, mag)
