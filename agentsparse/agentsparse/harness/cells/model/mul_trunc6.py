"""Twin of ``rtl/mul_trunc6.sv``: Baugh-Wooley array with the 6 low columns left out.

``numerical`` sums the same rows as the RTL; ``dropped`` is the closed form of what the
truncation removes (exact product minus ``numerical``), used by the tests to tie the two.
"""

from __future__ import annotations

import numpy as np

from ._bits import bit, check_range, operands, to_signed

NAME = "mul_trunc6"
W_A, W_B, W_Y = 8, 8, 16
T = 6  # dropped least significant columns


def rows(a: np.ndarray, b: np.ndarray, t: int = T, w: int = W_A) -> list[np.ndarray]:
    """The Baugh-Wooley rows of the RTL, shifted to their columns, without the constant."""
    low = (1 << (w - 1)) - 1  # mask of the operand bits below the sign bit
    out = []
    for j in range(w - 1):
        keep = ~((1 << max(0, t - j)) - 1) & low
        pp = (a & low) * bit(b, j) & keep
        neg = 1 - (bit(a, w - 1) & bit(b, j))
        out.append(((neg << (w - 1)) | pp) << j)
    last = ((bit(a, w - 1) & bit(b, w - 1)) << (w - 1)) | (~((a & low) * bit(b, w - 1)) & low)
    out.append(last << (w - 1))
    return out


def numerical(a: np.typing.ArrayLike, b: np.typing.ArrayLike, t: int = T) -> np.ndarray:
    """Truncated product for signed 8-bit operands, as int64."""
    a64, b64 = operands(a, b)
    check_range(a64, W_A, "a")
    check_range(b64, W_B, "b")
    total = np.full(a64.shape, (1 << W_A) | (1 << (W_Y - 1)), dtype=np.int64)
    for r in rows(a64, b64, t):
        total = total + r
    return to_signed(total, W_Y)


def dropped(a: np.typing.ArrayLike, b: np.typing.ArrayLike, t: int = T) -> np.ndarray:
    """Sum of the partial-product bits a[i] & b[j] (i, j < 7) in columns i + j < t."""
    a64, b64 = operands(a, b)
    out = np.zeros(a64.shape, dtype=np.int64)
    for i in range(W_A - 1):
        for j in range(W_B - 1):
            if i + j < t:
                out += (bit(a64, i) & bit(b64, j)) << (i + j)
    return out
