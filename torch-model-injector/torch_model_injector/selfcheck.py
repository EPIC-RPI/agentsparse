"""Traffic self-check: what a policy's own byte accounting must satisfy.

A policy that reports traffic states its invariants (``Policy.traffic_invariants``) and
its dense setting (``Policy.dense_config``). ``check_traffic`` runs an attention policy on
seeded synthetic attention operands (no model, no download, CPU) at the given
configuration and at its dense setting, and collects every broken invariant: the
per-operand bytes must sum to the total, and at the dense setting the ratio against the
dense reference must be exactly its dense value (1.0 against a reference read the same
way). ``tmi validate SPEC --run`` calls it per clause; each policy's tests call it too.

Operands are random: the check is about bookkeeping, which does not depend on the model,
not about accuracy. Two shapes are used, a 64-wide head with 4 query heads per KV head and
a 128-wide head with 3 (Llama-3.2-3B scaled down), both 200 positions long (several
pages, an open segment, causal rows of every length).
"""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import torch

#: (query heads, KV heads, head dim): G = 4 at D = 64 and G = 3 at D = 128
SHAPES = ((8, 2, 64), (6, 2, 128))
LENGTH = 200
#: backends that need a runtime session; the check runs their in-process golden twin
SESSION_BACKENDS = ("fake", "sim", "fastsim", "card")


def close(a: Any, b: Any, rel: float = 1e-9) -> bool:
    """``a == b`` up to float rounding (both numbers)."""
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return False
    return math.isclose(float(a), float(b), rel_tol=rel, abs_tol=rel)


def mismatch(name: str, got: Any, want: Any) -> str:
    return f"{name} is {got!r}, expected {want!r}"


def _operands(shape: tuple[int, int, int], seed: int):
    h, kvh, d = shape
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(1, h, LENGTH, d, generator=g)
    k = torch.randn(1, kvh, LENGTH, d, generator=g)
    v = torch.randn(1, kvh, LENGTH, d, generator=g)
    mask = torch.full((LENGTH, LENGTH), torch.finfo(torch.float32).min).triu(1)[None, None]
    module = SimpleNamespace(num_key_value_groups=h // kvh, training=False, layer_idx=1)
    return q, k, v, mask, module, d ** -0.5


def _run(cls: type, config: dict[str, Any], shape, seed: int):
    """``(policy, stats)`` after one prefill call on the synthetic operands."""
    q, k, v, mask, module, scaling = _operands(shape, seed)
    policy = cls(**config)
    policy.prepare(module)
    try:
        policy.attention(module, q, k, v, mask, scaling=scaling)
        return policy, policy.stats()
    finally:
        policy.restore(module)


def runnable(config: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """The configuration the check runs, and a note when it differs from ``config``: a
    runtime backend runs as its in-process golden model (the same integers, the same
    accounting), a capture is not written and a frame engine is left out (the policy's
    integers are what it must return)."""
    cfg = dict(config)
    note = []
    if cfg.get("backend") in SESSION_BACKENDS:
        note.append(f"backend {cfg['backend']} checked as golden")
        cfg["backend"] = "golden"
        cfg.pop("backend_options", None)
    if cfg.pop("capture", None):
        note.append("no capture")
    if cfg.pop("engine", None):
        note.append("engine checked as the policy's own integers")
    return cfg, "; ".join(note) or None


def check_traffic(name: str, config: dict[str, Any] | None = None, *,
                  seed: int = 0) -> dict[str, Any]:
    """Run policy ``name`` at ``config`` and at its dense setting on the synthetic shapes;
    return ``{"policy", "checked", "problems", "points", "note"}``. ``checked`` is False
    for a policy that states no invariants (not an attention policy, or
    ``traffic_invariants`` not overridden): nothing was run."""
    from .attention import AttentionPolicy
    from .policies import get_policy
    from .policy import Policy

    cls = get_policy(name)
    config = dict(config or {})
    out: dict[str, Any] = {"policy": name, "checked": False, "problems": [], "points": [],
                           "note": None}
    states = cls.traffic_invariants is not Policy.traffic_invariants
    if not (issubclass(cls, AttentionPolicy) and states):
        out["note"] = "the policy states no traffic invariants"
        return out
    cfg, out["note"] = runnable(config)
    points = [("given", cfg)]
    dense = cls.dense_config(cfg, LENGTH)
    if dense is not None:
        points.append(("dense", dense))
    for shape in SHAPES:
        for tag, c in points:
            where = f"{tag} config, heads {shape[0]}/{shape[1]}, head dim {shape[2]}"
            try:
                policy, st = _run(cls, c, shape, seed)
                problems = policy.traffic_invariants(st, dense=tag == "dense")
            except (ValueError, RuntimeError) as e:  # a shape the policy refuses
                out["points"].append({"point": where, "skipped": str(e)})
                continue
            out["points"].append({"point": where, "problems": problems})
            out["problems"].extend(f"{where}: {p}" for p in problems)
    out["checked"] = any("problems" in p for p in out["points"])
    return out


__all__ = ["SHAPES", "check_traffic", "close", "mismatch", "runnable"]
