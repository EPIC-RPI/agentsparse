"""Golden model of ``rtl/asp_fx_stream.sv``: the results of the wrapped fable5_llm unit
(:mod:`.fable5_fx`) in input order, and the wrapper's cycle counts."""

from __future__ import annotations

from collections.abc import Iterable

from agentsparse.harness.lib.model.fable5_fx import recip_q, rsqrt_q

UNIT_LATENCY = {False: 22, True: 31}  # fx_recip, fx_rsqrt: start in cycle t, done in t + LAT


def fx_stream(items: Iterable[tuple[int, int]], rsqrt: bool) -> list[tuple[int, int]]:
    """(out_r, out_e) per input (v, p), in order (one result per input, none lost)."""
    fn = rsqrt_q if rsqrt else recip_q
    return [fn(v, p) for v, p in items]


def latency(rsqrt: bool) -> int:
    """Cycles from an input transfer to out_valid (the unit's LAT plus the held flag)."""
    return UNIT_LATENCY[bool(rsqrt)] + 1


def period(rsqrt: bool) -> int:
    """Cycles between input transfers with a sink that is always ready."""
    return latency(rsqrt)
