"""Golden model of ``rtl/op_unit_select.sv``."""

from __future__ import annotations


def select(sel: int, n_units: int) -> int:
    """The unit that runs: ``sel``, or unit 0 when ``sel`` is out of range."""
    return sel if 0 <= sel < n_units else 0
