"""Small integer helpers shared by the twins."""

from __future__ import annotations

import numpy as np


def operands(a: np.typing.ArrayLike, b: np.typing.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """``a`` and ``b`` as broadcast int64 arrays (signed values in the cell's input range)."""
    a64 = np.asarray(a, dtype=np.int64)
    b64 = np.asarray(b, dtype=np.int64)
    return np.broadcast_arrays(a64, b64)


def check_range(x: np.ndarray, width: int, name: str) -> None:
    """Refuse values that a ``width``-bit two's complement port cannot carry."""
    lo, hi = -(1 << (width - 1)), (1 << (width - 1)) - 1
    if x.size and (x.min() < lo or x.max() > hi):
        raise ValueError(f"{name} outside the signed {width}-bit range [{lo}, {hi}]")


def bit(x: np.ndarray, i: int) -> np.ndarray:
    """Bit ``i`` of the two's complement encoding of ``x`` (0 or 1)."""
    return (x >> i) & 1


def to_signed(x: np.ndarray, width: int) -> np.ndarray:
    """Read the low ``width`` bits of ``x`` as a two's complement number."""
    x = x & ((1 << width) - 1)
    return np.where(x >= 1 << (width - 1), x - (1 << width), x)
