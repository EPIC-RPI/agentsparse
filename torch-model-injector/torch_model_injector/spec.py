"""Policy specs: the JSON document an agent or user proposes.

Single-clause form (unchanged)::

    {"policy": "sparq", "config": {"r": 32, "k": 128},
     "include": ["model.layers.[0-7].self_attn"], "exclude": [...]}

Composite form — an ordered clause list; each module goes to the first
clause that matches it (later clauses never see modules an earlier clause
injected, because injected targets are opaque to selection)::

    [{"policy": "sparq", "config": {"r": 16, "k": 64}, "include": ["*.layers.[0-3].*"]},
     {"policy": "sparq", "config": {"r": 32, "k": 128}}]

``{"clauses": [...]}`` is accepted as an equivalent spelling. ``validate_spec``
resolves policies and instantiates their configs *without a model*, so a bad
spec fails before anything expensive happens; ``inject_spec`` applies it.
"""

from __future__ import annotations

import fnmatch
from dataclasses import dataclass, field
from typing import Any

from torch import nn

from .inject import InjectionReport, inject
from .policies import get_policy
from .policy import Policy
from .sharedspec import SpecError  # one error type for both kinds of spec

_CLAUSE_KEYS = {"policy", "config", "include", "exclude"}


@dataclass
class Clause:
    policy: type[Policy]
    config: dict[str, Any]
    include: list[str] | None = None
    exclude: list[str] | None = None

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"policy": self.policy.name, "config": self.config}
        if self.include is not None:
            out["include"] = self.include
        if self.exclude is not None:
            out["exclude"] = self.exclude
        return out


@dataclass
class Spec:
    clauses: list[Clause] = field(default_factory=list)

    @property
    def composite(self) -> bool:
        return len(self.clauses) > 1

    def to_json(self) -> Any:
        if len(self.clauses) == 1:
            return self.clauses[0].to_json()
        return [c.to_json() for c in self.clauses]

    @property
    def kinds(self) -> set[str]:
        return {c.policy.kind for c in self.clauses}



def _patterns(value: Any, key: str, where: str) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(p, str) for p in value):
        raise SpecError(f"{where}: {key!r} must be a glob string or list of glob strings")
    for p in value:
        try:
            fnmatch.translate(p)
        except Exception as e:  # pragma: no cover - fnmatch is very permissive
            raise SpecError(f"{where}: bad glob {p!r}: {e}") from None
    return list(value)


def _parse_clause(raw: Any, where: str) -> Clause:
    if not isinstance(raw, dict):
        raise SpecError(f"{where}: a clause must be an object, got {type(raw).__name__}")
    unknown = set(raw) - _CLAUSE_KEYS
    if unknown:
        raise SpecError(f"{where}: unknown keys {sorted(unknown)}; allowed {sorted(_CLAUSE_KEYS)}")
    if "policy" not in raw:
        raise SpecError(f"{where}: missing 'policy'")
    try:
        policy = get_policy(raw["policy"])
    except KeyError as e:
        raise SpecError(f"{where}: {e.args[0]}") from None
    config = raw.get("config") or {}
    if not isinstance(config, dict):
        raise SpecError(f"{where}: 'config' must be an object")
    try:
        policy(**config)  # constructor validation without a model
    except TypeError as e:
        raise SpecError(
            f"{where}: {policy.name} does not accept config {config!r}: {e}; "
            f"fields: {[p['name'] for p in describe_policy(policy)['params']]}"
        ) from None
    except ValueError as e:
        raise SpecError(f"{where}: invalid config for {policy.name}: {e}") from None
    return Clause(
        policy=policy,
        config=dict(config),
        include=_patterns(raw.get("include"), "include", where),
        exclude=_patterns(raw.get("exclude"), "exclude", where),
    )


def parse_spec(raw: Any) -> Spec:
    """Parse and validate a spec document (dict, list of dicts, or ``{"clauses": [...]}``)."""
    if isinstance(raw, dict) and "clauses" in raw:
        extra = set(raw) - {"clauses"}
        if extra:
            raise SpecError(f"spec: 'clauses' cannot be combined with {sorted(extra)}")
        raw = raw["clauses"]
    if isinstance(raw, dict):
        return Spec([_parse_clause(raw, "spec")])
    if isinstance(raw, list):
        if not raw:
            raise SpecError("spec: clause list is empty")
        return Spec([_parse_clause(c, f"spec[{i}]") for i, c in enumerate(raw)])
    raise SpecError(f"spec must be an object or a list of clause objects, got {type(raw).__name__}")


def validate_spec(raw: Any) -> Spec:
    """Alias of ``parse_spec`` with the intent spelled out."""
    return parse_spec(raw)


def inject_spec(
    model: nn.Module, spec: Spec | Any, *, require_match: bool = True
) -> InjectionReport:
    """Apply a spec clause by clause (first match wins). Returns one combined report.

    With ``require_match`` (default) a clause that matches nothing raises
    ``SpecError`` — the usual sign of an include pattern written for another
    architecture. Use ``describe_targets`` (``tmi targets``) to see candidates.
    """
    if not isinstance(spec, Spec):
        spec = parse_spec(spec)
    combined = InjectionReport()
    for i, clause in enumerate(spec.clauses):
        report = inject(
            model, clause.policy, clause.config, include=clause.include, exclude=clause.exclude
        )
        if not report.targets and require_match:
            raise SpecError(
                f"spec clause {i} ({clause.policy.name}, include={clause.include}, "
                f"exclude={clause.exclude}) matched no modules; run `tmi targets` on the model "
                "to see candidate names"
            )
        combined.targets.extend(report.targets)
        combined.policies.update(report.policies)
    return combined


# --------------------------------------------------------------------------- description
def describe_policy(policy: type[Policy]) -> dict[str, Any]:
    """Name, kind, docstring and constructor fields of a policy, from its signature."""
    import inspect
    import sys

    sig = inspect.signature(policy.__init__)
    params = []
    for name, p in sig.parameters.items():
        if name == "self" or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        ann = p.annotation
        params.append(
            {
                "name": name,
                "type": ann
                if isinstance(ann, str)
                else getattr(ann, "__name__", str(ann))
                if ann is not inspect.Parameter.empty
                else None,
                "default": None if p.default is inspect.Parameter.empty else p.default,
                "required": p.default is inspect.Parameter.empty,
            }
        )
    # The class's own docstring (not an inherited one); else the module docstring.
    doc = policy.__dict__.get("__doc__")
    if not doc:
        doc = getattr(sys.modules.get(policy.__module__), "__doc__", "")
    doc = inspect.cleandoc(doc or "")
    return {
        "name": policy.name,
        "kind": policy.kind,
        "class": f"{policy.__module__}.{policy.__qualname__}",
        "summary": doc.split("\n\n")[0].strip() if doc else "",
        "doc": doc,
        "params": params,
    }
