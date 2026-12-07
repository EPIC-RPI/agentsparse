"""Golden model of ``rtl/asp_fp_reg_stage.sv``."""

from __future__ import annotations

from collections.abc import Sequence


def reg_stage(d: Sequence[int]) -> list[int | None]:
    """``q`` per cycle for the per-cycle ``d`` (None in the first cycle: the register has
    not loaded yet and is not reset)."""
    return [None, *d[:-1]]
