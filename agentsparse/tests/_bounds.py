"""Per-test bounds shared by tests/conftest.py and its tests (no test here)."""

from __future__ import annotations


def load_scaled_extra(bound: float, elapsed: float, cap: float, load: float,
                      ncpu: int) -> float:
    """Seconds more a ``load_scaled`` test may run when its tier bound expires: a CPU-bound
    tool gets about ``ncpu / load`` of a core on a host whose load is above its CPUs, so
    its wall time grows by ``load / ncpu``; the bound grows by the same factor, never past
    ``cap`` (the tool's own bound, past which it stops itself). 0: the bound stands.
    2026-11-27: a formal proof of about 160 s on an idle host ran past the merge tier's
    300 s under the load of several agents' gates and passed alone; a larger number picked
    by hand would hide a real slowdown on an idle host, this one does not."""
    factor = max(1.0, load / max(1, ncpu))
    allowed = min(cap, bound * factor)
    return max(0.0, allowed - elapsed)
