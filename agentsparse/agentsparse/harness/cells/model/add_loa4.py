"""Twin of ``rtl/add_loa4.sv``: lower-part-OR adder with L = 4."""

from __future__ import annotations

import numpy as np

from ._bits import check_range, operands

NAME = "add_loa4"
W_A, W_B, W_Y = 8, 8, 9
L = 4  # low bits replaced by OR


def numerical(a: np.typing.ArrayLike, b: np.typing.ArrayLike) -> np.ndarray:
    """Approximate ``a + b`` for signed 8-bit operands, as int64."""
    a64, b64 = operands(a, b)
    check_range(a64, W_A, "a")
    check_range(b64, W_B, "b")
    low_mask = (1 << L) - 1
    lo = (a64 | b64) & low_mask
    cin = (a64 >> (L - 1)) & (b64 >> (L - 1)) & 1
    hi = (a64 >> L) + (b64 >> L) + cin  # arithmetic shifts keep the sign of the high part
    return hi * (1 << L) + lo
