"""Golden model of sat-add: the definition of correct (contract section 6).

    sat_add        hw/rtl/sat_add.sv
    RESET_OUTPUTS  what sat_add shows after reset
"""

from __future__ import annotations

import numpy as np
from config import PARAMS

DATA_W = PARAMS["DATA_W"]
DATA_MIN = -(1 << (DATA_W - 1))
DATA_MAX = (1 << (DATA_W - 1)) - 1
RESET_OUTPUTS = {"out_valid": 0, "out_data": 0}


def sat_add(a: np.ndarray, b: np.ndarray, saturate: int = PARAMS["SATURATE"]) -> np.ndarray:
    """a + b for signed DATA_W-bit elements: clamped to [DATA_MIN, DATA_MAX] when
    ``saturate`` is 1, wrapped to DATA_W bits (two's complement) when it is 0."""
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    for x in (a, b):
        if x.size and (x.min() < DATA_MIN or x.max() > DATA_MAX):
            raise ValueError(f"operands must fit the signed {DATA_W}-bit range")
    total = a + b  # exact: needs SUM_W = DATA_W + 1 bits
    if saturate:
        return np.clip(total, DATA_MIN, DATA_MAX)
    wrapped = total & ((1 << DATA_W) - 1)
    return np.where(wrapped > DATA_MAX, wrapped - (1 << DATA_W), wrapped)
