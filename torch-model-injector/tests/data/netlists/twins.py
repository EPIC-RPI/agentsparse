"""Twins of the netlist fixtures (written for the tests, independent of the netlists)."""

from __future__ import annotations

import numpy as np


def _bit(v: np.ndarray, i: int) -> np.ndarray:
    return (v >> i) & 1


def mul_exact(a, b):
    """The pipelined exact multiplier's function (its latency is not part of the twin)."""
    return np.asarray(a, np.int64) * np.asarray(b, np.int64)


def mul_trunc6(a, b):
    """Baugh-Wooley 8x8 with the 6 low columns left out (the library cell's definition)."""
    a, b = np.broadcast_arrays(np.asarray(a, np.int64), np.asarray(b, np.int64))
    w, t, low = 8, 6, (1 << 7) - 1
    total = np.full(a.shape, (1 << 8) | (1 << 15), dtype=np.int64)
    for j in range(w - 1):
        keep = ~((1 << max(0, t - j)) - 1) & low
        pp = (a & low) * _bit(b, j) & keep
        neg = 1 - (_bit(a, 7) & _bit(b, j))
        total += ((neg << 7) | pp) << j
    last = ((_bit(a, 7) & _bit(b, 7)) << 7) | (~((a & low) * _bit(b, 7)) & low)
    total += last << 7
    total &= 0xFFFF
    return total - ((total >> 15) << 16)


def mul_trunc6_wrong(a, b):
    """mul_trunc6 off by one on a single pair: a twin the netlist must disagree with."""
    y = mul_trunc6(a, b)
    return y + ((np.asarray(a) == 77) & (np.asarray(b) == -3))
