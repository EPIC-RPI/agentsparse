"""T0 tool: analytical cost models, queryable before touching any hardware.

A registry of named, pure-Python estimators (a pattern carried over from an earlier
estimator by the same authors). Estimates are the cheapest tier of feedback an agent has — use them
to triage proposals before spending T1/T2 tool time. Per AGENTS.md rule 5,
anything derived here must be reported as *estimated*, never as measured.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {}


def cost_model(name: str) -> Callable:
    """Register a cost model under ``name``."""

    def wrap(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        _REGISTRY[name] = fn
        return fn

    return wrap


def list_models() -> list[str]:
    return sorted(_REGISTRY)


def estimate(name: str, **params: Any) -> dict[str, Any]:
    """Run a registered model; the result is tagged as an estimate."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown cost model {name!r}; registered: {list_models()}")
    result = _REGISTRY[name](**params)
    return {"model": name, "params": params, "estimated": True, **result}


@cost_model("memory_bound_linear")
def memory_bound_linear(
    out_features: int,
    in_features: int,
    bytes_per_weight: float,
    density: float = 1.0,
    bandwidth_gbps: float = 10.0,
    floor_us: float = 0.0,
) -> dict[str, Any]:
    """Roofline-style latency of a memory-bound linear layer.

    ``density`` is the fraction of weight bytes actually fetched (1.0 = dense).
    ``floor_us`` models a bandwidth-independent lower bound (e.g. a compute
    array's issue rate) that caps the achievable speedup.
    """
    if not 0.0 < density <= 1.0:
        raise ValueError(f"density must be in (0, 1], got {density}")
    dense_bytes = out_features * in_features * bytes_per_weight
    fetched = dense_bytes * density
    seconds_per_byte = 1.0 / (bandwidth_gbps * 1e9)
    dense_latency = max(dense_bytes * seconds_per_byte, floor_us * 1e-6)
    sparse_latency = max(fetched * seconds_per_byte, floor_us * 1e-6)
    return {
        "bytes_fetched": fetched,
        "latency_us": sparse_latency * 1e6,
        "speedup_vs_dense": dense_latency / sparse_latency,
    }
