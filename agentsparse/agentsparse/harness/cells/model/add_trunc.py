"""Twin of ``rtl/add_trunc.sv``: exact sum of the operands with their K low bits cleared."""

from __future__ import annotations

import numpy as np

from ._bits import check_range, operands

NAME = "add_trunc"
W_A, W_B, W_Y = 8, 8, 9
K = 4  # default low operand bits cleared


def numerical(a: np.typing.ArrayLike, b: np.typing.ArrayLike, K: int = K) -> np.ndarray:  # noqa: N803 (module parameter name)
    """Approximate ``a + b`` for signed 8-bit operands, as int64."""
    if not 0 <= K < W_A:
        raise ValueError(f"add_trunc: K = {K} outside 0 <= K < {W_A}")
    a64, b64 = operands(a, b)
    check_range(a64, W_A, "a")
    check_range(b64, W_B, "b")
    keep = ~((1 << K) - 1)  # clearing low bits of a two's complement value: a & keep
    return (a64 & keep) + (b64 & keep)
