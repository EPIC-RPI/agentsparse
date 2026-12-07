"""Twin of ``rtl/mul_exact_p2.sv``: exact signed product (the pipeline does not change it)."""

from __future__ import annotations

import numpy as np

from . import mul_exact

NAME = "mul_exact_p2"
W_A, W_B, W_Y = 8, 8, 16
LATENCY = 2


def numerical(a: np.typing.ArrayLike, b: np.typing.ArrayLike) -> np.ndarray:
    """``a * b`` for signed 8-bit operands, as int64."""
    return mul_exact.numerical(a, b)
