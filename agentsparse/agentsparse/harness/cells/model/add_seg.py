"""Twin of ``rtl/add_seg.sv``: carry chain cut every S bits, exact top segment."""

from __future__ import annotations

import numpy as np

from ._bits import check_range, operands

NAME = "add_seg"
W_A, W_B, W_Y = 8, 8, 9
S = 4  # default segment bits


def top_lsb(s: int, w: int = W_A) -> int:
    """First bit of the exact top segment: the last cut below ``w``."""
    return ((w - 1) // s) * s


def numerical(a: np.typing.ArrayLike, b: np.typing.ArrayLike, S: int = S) -> np.ndarray:  # noqa: N803 (module parameter name)
    """Approximate ``a + b`` for signed 8-bit operands, as int64."""
    if not 1 <= S <= W_A:
        raise ValueError(f"add_seg: S = {S} outside 1 <= S <= {W_A}")
    a64, b64 = operands(a, b)
    check_range(a64, W_A, "a")
    check_range(b64, W_B, "b")
    seg_mask = (1 << S) - 1
    t = top_lsb(S)
    low = np.zeros(a64.shape, dtype=np.int64)
    for k in range(t // S):  # every low segment: sum modulo 2^S, carry dropped
        low |= ((((a64 >> (k * S)) & seg_mask) + ((b64 >> (k * S)) & seg_mask)) & seg_mask) \
            << (k * S)
    # arithmetic shifts keep the sign of the top segment; its sum is exact
    return ((a64 >> t) + (b64 >> t)) * (1 << t) + low
