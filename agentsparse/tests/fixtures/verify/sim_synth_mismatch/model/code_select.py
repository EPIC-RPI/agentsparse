"""Golden model: a registered three-way select; the unused code 3 gives 0."""

from __future__ import annotations

from config import PARAMS

DATA_W = PARAMS["DATA_W"]


def code_select(sel: int, a: int, b: int, c: int) -> int:
    """``a``, ``b`` or ``c`` for ``sel`` 0, 1, 2; 0 for the unused code 3."""
    return {0: a, 1: b, 2: c}.get(sel, 0)
