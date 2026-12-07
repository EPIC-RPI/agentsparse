"""Golden model of ``rtl/asp_fp_rst_stage.sv``."""

from __future__ import annotations

from collections.abc import Sequence


def rst_stage(rst_n: Sequence[int]) -> list[int | None]:
    """``stage_rst_n`` per cycle for the per-cycle ``rst_n`` (None in the first cycle:
    the register has not loaded yet)."""
    return [None, *(1 if r else 0 for r in rst_n[:-1])]
