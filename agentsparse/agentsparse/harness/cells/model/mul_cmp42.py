"""Twin of ``rtl/mul_cmp42.sv``: approximate 4:2 compressors in the K low columns.

The unsigned array of the operand magnitudes has bit ``|a|[i] & |b|[j]`` in column
``i + j``. In every column ``c < K`` the bits are taken in row order and each full group
of four goes through one approximate compressor (``cmp42``: ``sum'`` at weight ``2^c``,
``carry'`` at ``2^(c+1)``); the leftover bits of the column and every other column are
added exactly. The sign is applied last.
"""

from __future__ import annotations

import numpy as np

from ._bits import bit, check_range, operands

NAME = "mul_cmp42"
W_A, W_B, W_Y = 8, 8, 16
COLS = W_A + W_B - 1  # columns of the magnitude array
K = 6  # default compressed low columns


def cmp42(x1: np.ndarray, x2: np.ndarray, x3: np.ndarray, x4: np.ndarray
          ) -> tuple[np.ndarray, np.ndarray]:
    """``(carry', sum')`` of Momeni et al.'s Design 2 (their Table III): no carry-in or
    carry-out; ``carry' = (x1|x2) & (x3|x4)``, ``sum' = ~((x1^x2) & (x3^x4))``."""
    carry = (x1 | x2) & (x3 | x4)
    s = 1 - ((x1 ^ x2) & (x3 ^ x4))
    return carry, s


def first_row(c: int) -> int:
    """Lowest row ``j`` with a bit in column ``c``."""
    return c - W_A + 1 if c >= W_A else 0


def col_bits(c: int) -> int:
    """Bits in column ``c`` of the magnitude array."""
    return c + 1 if c < W_A else COLS - c


def groups(c: int, K: int = K) -> int:  # noqa: N803 (module parameter name)
    """Compressors in column ``c``: its full groups of four, in the K low columns only."""
    return col_bits(c) // 4 if c < K else 0


def compressed(i: int, j: int, K: int = K) -> bool:  # noqa: N803
    """Whether bit ``(i, j)`` feeds a compressor (else it is added exactly)."""
    c = i + j
    return j - first_row(c) < 4 * groups(c, K)


def magnitude_product(ma: np.ndarray, mb: np.ndarray, K: int = K) -> np.ndarray:  # noqa: N803
    """Approximate product of unsigned 8-bit magnitudes."""
    total = np.zeros(np.broadcast(ma, mb).shape, dtype=np.int64)
    for j in range(W_B):
        for i in range(W_A):
            if not compressed(i, j, K):
                total += (bit(ma, i) & bit(mb, j)) << (i + j)
    for c in range(COLS):
        for g in range(groups(c, K)):
            rows = [first_row(c) + 4 * g + k for k in range(4)]
            x = [bit(ma, c - r) & bit(mb, r) for r in rows]
            carry, s = cmp42(*x)
            total += (s << c) + (carry << (c + 1))
    return total


def numerical(a: np.typing.ArrayLike, b: np.typing.ArrayLike, K: int = K) -> np.ndarray:  # noqa: N803
    """Approximate product for signed 8-bit operands, as int64."""
    if not 0 <= K <= COLS:
        raise ValueError(f"mul_cmp42: K = {K} outside 0 <= K <= {COLS}")
    a64, b64 = operands(a, b)
    check_range(a64, W_A, "a")
    check_range(b64, W_B, "b")
    mag = magnitude_product(np.abs(a64), np.abs(b64), K)
    return np.where((a64 < 0) ^ (b64 < 0), -mag, mag)
