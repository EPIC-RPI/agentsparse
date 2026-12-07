"""Twin of ``rtl/add_exact.sv``: exact signed sum with one growth bit."""

from __future__ import annotations

import numpy as np

from ._bits import check_range, operands

NAME = "add_exact"
W_A, W_B, W_Y = 8, 8, 9


def numerical(a: np.typing.ArrayLike, b: np.typing.ArrayLike) -> np.ndarray:
    """``a + b`` for signed 8-bit operands, as int64."""
    a64, b64 = operands(a, b)
    check_range(a64, W_A, "a")
    check_range(b64, W_B, "b")
    return a64 + b64
