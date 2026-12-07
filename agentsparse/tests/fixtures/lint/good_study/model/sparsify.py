"""Golden model: one function per hardware module (see walkthrough.md).

The hardware is correct exactly when its testbenches agree with these functions bit for
bit. Every width comes from config.PARAMS.
"""

from __future__ import annotations

from collections.abc import Iterable

from config import PARAMS

DATA_W = PARAMS["DATA_W"]
COUNT_W = PARAMS["COUNT_W"]
DATA_MIN = -(1 << (DATA_W - 1))
DATA_MAX = (1 << (DATA_W - 1)) - 1
THRESH_MAX = (1 << (DATA_W - 1)) - 1  # the threshold port is DATA_W-1 bits, unsigned


def gate(x: int, threshold: int) -> tuple[int, bool]:
    """magnitude_gate: ``(x, True)`` when ``|x| >= threshold``, else ``(0, False)``.

    DATA_MIN survives every representable threshold: its magnitude exceeds THRESH_MAX.
    """
    if not DATA_MIN <= x <= DATA_MAX:
        raise ValueError(f"x={x} outside the signed {DATA_W}-bit range")
    if not 0 <= threshold <= THRESH_MAX:
        raise ValueError(f"threshold={threshold} outside 0..{THRESH_MAX}")
    keep = abs(x) >= threshold
    return (x if keep else 0), keep


def count_kept(keeps: Iterable[bool]) -> int:
    """kept_counter: the number of transfers with keep set, modulo 2**COUNT_W."""
    return sum(1 for keep in keeps if keep) % (1 << COUNT_W)
