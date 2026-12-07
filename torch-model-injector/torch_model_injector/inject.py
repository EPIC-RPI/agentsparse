"""Wrapper-based injection: composition, not method patching.

Each target module is replaced in its parent by an ``InjectedModule`` that
holds the original module and its ``Policy``. All state is explicit and local
to the wrapper; the original model is fully restorable via ``uninject()``.

``inject`` is the single entry point for both policy kinds: an
``AttentionPolicy`` subclass is routed to ``attention.inject_attention`` (per-layer
state on the attention module plus a registered attention interface) instead
of wrapping; ``uninject`` and ``collect_stats`` cover both kinds.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import nn

from .attention import AttentionPolicy, attention_policies, inject_attention, uninject_attention
from .policy import Policy
from .target import select_modules

PolicyFactory = Callable[[str, nn.Module], Policy]


class InjectedModule(nn.Module):
    """Holds one wrapped module and the policy governing its forward."""

    _agentsparse_injected = True  # marker checked by the target walker

    def __init__(self, target_name: str, wrapped: nn.Module, policy: Policy) -> None:
        super().__init__()
        self.target_name = target_name
        self.wrapped = wrapped
        self.policy = policy  # plain attribute: policies are not nn.Modules
        #: fixed-point twin of ``wrapped`` (``fixed_point.FixedPointLinear``) or None
        self.numerics: Any = None
        #: ``observer(wrapper, x, x_entry, out)`` after each call (``tmi capture``) or None
        self.observer: Callable[..., None] | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        numerics = self.numerics
        if numerics is None:
            entry = x
            out = self.policy.forward(self.wrapped, x)
        else:
            entry = numerics.entry(x)
            calls = numerics.calls
            out = self.policy.forward(numerics, entry)
            if numerics.calls == calls:
                raise RuntimeError(
                    f"policy {self.policy.name!r} on {self.target_name} never called module(x); "
                    "the fixed-point path only sees computation routed through module(x)"
                )
        if self.observer is not None:
            self.observer(self, x, entry, out)
        return out

    def extra_repr(self) -> str:  # pragma: no cover
        return f"target={self.target_name!r}, policy={self.policy!r}"


@dataclass
class InjectionReport:
    """What was injected; JSON-serializable via ``to_json()``."""

    targets: list[str] = field(default_factory=list)
    policies: dict[str, Policy] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        return {name: self.policies[name].to_json() for name in self.targets}


def inject(
    model: nn.Module,
    policy: type[Policy] | PolicyFactory,
    config: dict[str, Any] | None = None,
    *,
    types: tuple[type[nn.Module], ...] | None = None,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    predicate: Callable[[str, nn.Module], bool] | None = None,
) -> InjectionReport:
    """Apply ``policy`` to every matching module in ``model``.

    ``policy`` is either a Policy subclass (instantiated per target with
    ``config``) or a factory ``(qualified_name, module) -> Policy`` for
    heterogeneous per-target policies. Returns a report listing what was
    injected. Safe to call repeatedly: existing wrappers are opaque to
    selection.

    ``types`` defaults to ``(nn.Linear,)`` for module policies. Attention
    policies (``AttentionPolicy`` subclasses) instead target the model's
    attention modules, selected by ``include``/``exclude``/``predicate`` over
    their qualified names (e.g. ``["model.layers.[0-7].self_attn"]``).
    """
    if isinstance(policy, type) and issubclass(policy, Policy):
        cfg = config or {}
        factory: PolicyFactory = lambda name, module: policy(**cfg)  # noqa: E731
    elif callable(policy):
        if config is not None:
            raise ValueError("config= is only valid when passing a Policy class")
        factory = policy
    else:
        raise TypeError(f"policy must be a Policy subclass or factory, got {policy!r}")

    report = InjectionReport()
    if isinstance(policy, type) and issubclass(policy, AttentionPolicy):
        for qual, instance in inject_attention(
            model,
            factory,
            types=types or (nn.Module,),
            include=include,
            exclude=exclude,
            predicate=predicate,
        ):
            report.targets.append(qual)
            report.policies[qual] = instance
        return report

    for qual, module in select_modules(
        model, types=types or (nn.Linear,), include=include, exclude=exclude, predicate=predicate
    ):
        parent = model.get_submodule(qual.rsplit(".", 1)[0]) if "." in qual else model
        instance = factory(qual, module)
        instance.attach(qual, module)
        setattr(parent, qual.rsplit(".", 1)[-1], InjectedModule(qual, module, instance))
        report.targets.append(qual)
        report.policies[qual] = instance
    return report


def uninject(model: nn.Module) -> list[str]:
    """Restore every injected wrapper and attention policy in ``model``.

    Returns the restored target names.
    """
    restored = []
    wrappers = [
        (name, mod) for name, mod in model.named_modules() if isinstance(mod, InjectedModule)
    ]
    for qual, wrapper in wrappers:
        wrapper.policy.restore(wrapper.wrapped)
        parent = model.get_submodule(qual.rsplit(".", 1)[0]) if "." in qual else model
        setattr(parent, qual.rsplit(".", 1)[-1], wrapper.wrapped)
        restored.append(wrapper.target_name)
    restored.extend(uninject_attention(model))
    return restored


def _declared(policy: Policy) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if policy.summable_stats:
        out["summable"] = list(policy.summable_stats)
    if policy.max_stats:
        out["maxima"] = list(policy.max_stats)
    if policy.rate_stats:
        out["rates"] = list(policy.rate_stats)
    if policy.weight_stat:
        out["weight_stat"] = policy.weight_stat
    if policy.headline_stats:
        out["headline"] = list(policy.headline_stats)
    return out


def collect_stats(model: nn.Module) -> dict[str, dict[str, Any]]:
    """Gather per-target policy statistics from an injected model (both kinds).

    Each entry carries the policy's declared ``summable``, ``maxima``, ``rates`` and
    ``headline`` stat names and its ``weight_stat`` (when it declares any) so a result
    document can be summarized and compared without importing the policy class.
    """
    out = {
        mod.target_name: {
            **mod.policy.to_json(),
            "parameters": sum(p.numel() for p in mod.wrapped.parameters()),
            "stats": mod.policy.stats(),
            **_declared(mod.policy),
        }
        for _, mod in model.named_modules()
        if isinstance(mod, InjectedModule)
    }
    for qual, policy in attention_policies(model):
        out[qual] = {**policy.to_json(), "stats": policy.stats(), **_declared(policy)}
    return out
