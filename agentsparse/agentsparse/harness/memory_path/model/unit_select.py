"""Golden model of ``rtl/mp_unit_select.sv``: which unit a select value connects."""

from __future__ import annotations


def select(sel: int, n_units: int) -> int:
    """The unit index connected for ``sel``: ``sel`` itself when in range, else unit 0."""
    return sel if 0 <= sel < n_units else 0
