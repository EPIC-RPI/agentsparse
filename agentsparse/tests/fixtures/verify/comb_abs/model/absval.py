"""Golden models for the equiv fixture: one right, one wrong on a single input."""

from __future__ import annotations

import numpy as np
from config import PARAMS

DATA_W = PARAMS["DATA_W"]


def magnitude(value: np.ndarray) -> np.ndarray:
    """|value|, one bit wider than the element so the most negative value fits."""
    return np.abs(np.asarray(value, dtype=np.int64))


def magnitude_wrapped(value: np.ndarray) -> np.ndarray:
    """The plausible mistake: |value| computed at the element's own width, so the most
    negative value wraps to itself. Its own tests can pass; one input of 2**DATA_W differs."""
    v = np.asarray(value, dtype=np.int64)
    m = np.abs(v) & ((1 << DATA_W) - 1)
    return np.where(m >= 1 << (DATA_W - 1), m - (1 << DATA_W), m)
