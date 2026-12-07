"""Golden model of ``rtl/op_passthrough.sv``: frames out = frames in."""

from __future__ import annotations

import numpy as np


def passthrough(x: np.ndarray, **params: object) -> np.ndarray:
    """``y = x``: each input frame leaves unchanged (same values, same dtype)."""
    return np.array(x, copy=True)
