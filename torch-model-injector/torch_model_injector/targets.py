"""Discover what a spec could target in a model — without loading weights.

``describe_targets(model)`` lists candidate modules: every ``nn.Linear``
(module policies) and every attention module the attention path recognises,
with shapes. ``load_skeleton(model_id)`` builds a HuggingFace model on the
meta device (structure only, no weights, no GPU) so this works for a 70B
checkpoint in a second. ``match_spec`` reports which candidates each clause
of a spec would inject — the offline check behind ``tmi targets --spec``.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .attention import is_attention_module
from .spec import Spec, parse_spec
from .target import select_modules


def load_skeleton(model_id: str, **config_kwargs: Any) -> nn.Module:
    """Instantiate ``model_id`` on the meta device: module tree with no weights."""
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained(model_id, **config_kwargs)
    with torch.device("meta"):
        return AutoModelForCausalLM.from_config(config)


def describe_targets(model: nn.Module) -> dict[str, Any]:
    """Candidate targets by kind, with shapes; JSON-serializable."""
    linears = [
        {
            "name": name,
            "in_features": m.in_features,
            "out_features": m.out_features,
            "parameters": sum(p.numel() for p in m.parameters()),
        }
        for name, m in select_modules(model, types=(nn.Linear,))
    ]
    attention = []
    for name, m in select_modules(model, types=(nn.Module,), predicate=is_attention_module):
        cfg = getattr(m, "config", None)
        attention.append(
            {
                "name": name,
                "class": type(m).__name__,
                "layer_idx": getattr(m, "layer_idx", None),
                "heads": getattr(cfg, "num_attention_heads", None),
                "kv_heads": getattr(cfg, "num_key_value_heads", None),
                "head_dim": getattr(m, "head_dim", None),
            }
        )
    return {
        "model_class": type(model).__name__,
        "parameters": sum(p.numel() for p in model.parameters()),
        "linear": linears,
        "attention": attention,
    }


def match_spec(model: nn.Module, spec: Spec | Any) -> list[dict[str, Any]]:
    """Per clause: the candidate names it would inject (first match wins across clauses)."""
    if not isinstance(spec, Spec):
        spec = parse_spec(spec)
    taken: set[str] = set()
    out = []
    for clause in spec.clauses:
        if clause.policy.kind == "attention":
            cands = select_modules(
                model,
                types=(nn.Module,),
                include=clause.include,
                exclude=clause.exclude,
                predicate=is_attention_module,
            )
        else:
            cands = select_modules(
                model, types=(nn.Linear,), include=clause.include, exclude=clause.exclude
            )
        names = [n for n, _ in cands if n not in taken]
        taken.update(names)
        out.append({"clause": clause.to_json(), "matches": names})
    return out


def compact(names: list[str]) -> str:
    """Human-friendly rendering of a long name list: 'a, b, c … (+N more)'."""
    if len(names) <= 6:
        return ", ".join(names)
    return ", ".join(names[:5]) + f" … (+{len(names) - 5} more)"
