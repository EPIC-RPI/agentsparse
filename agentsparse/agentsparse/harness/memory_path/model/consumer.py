"""Golden model of ``rtl/mp_consumer.sv``: how the harness's consumer accepts the unit's
output stream in each mode.

- ``sink``: always ready.
- ``drain``: ready while the drain buffer has room (a function of the drain writer, not of
  this module: :func:`ready_pattern` returns ``None`` for it).
- ``throttled``: ready follows a 32-bit pattern loaded at job start, bit ``k % 32`` in the
  k-th cycle of the job (the register rotates right once per cycle; bit 0 is ``ready``).
"""

from __future__ import annotations

from .config import CONSUMER_MODES


def ready_pattern(mode: str, pattern: int, n_cycles: int) -> list[bool] | None:
    """``out_ready`` for the first ``n_cycles`` cycles after start (cycle 0 = the first
    cycle the unit can present output)."""
    if mode not in CONSUMER_MODES:
        raise ValueError(f"unknown consumer mode {mode!r}")
    if mode == "sink":
        return [True] * n_cycles
    if mode == "drain":
        return None
    return [bool((pattern >> (k % 32)) & 1) for k in range(n_cycles)]


def accepted(valid: list[bool], ready: list[bool]) -> list[int]:
    """Cycles in which a beat is transferred."""
    return [k for k, (v, r) in enumerate(zip(valid, ready, strict=False)) if v and r]
