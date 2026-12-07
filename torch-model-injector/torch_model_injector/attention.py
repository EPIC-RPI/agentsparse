"""Attention policies: replace the attention *math* of a HuggingFace model.

Module-wrapping policies (``Policy``) replace a submodule's forward. Attention
policies instead replace the function a transformers attention module
dispatches to for its ``softmax(QK^T)V`` core — the part that governs which
positions and channels of the KV cache are read. Integration goes through
transformers' registerable ``AttentionInterface`` (and its mask counterpart)
rather than method patching:

1. one attention function is registered under the key ``ATTN_IMPL_KEY`` and
   the eager mask builder is registered under the same key, so the model
   receives exactly the additive float mask eager attention gets;
2. each selected attention module gets its own policy instance, stored on the
   module as an explicit per-layer attribute;
3. the model's ``attn_implementation`` is switched to the key and restored on
   ``uninject``. Attention modules without a policy (excluded by the target
   filters) fall back to the eager reference, so the only difference between a
   baseline and an injected run is the injected policy.

Every attention policy must implement **eager-equivalent** math: the eval
runner keeps baselines on ``attn_implementation="eager"``, and A/B comparisons
are only fair if the policy's exact path reproduces eager rather than sdpa or
flash numerics. ``eager_attention`` below is that reference (a verbatim
restatement of transformers' Llama eager kernel) and the default behaviour of
``AttentionPolicy``.

Core code here depends only on torch; transformers is imported lazily inside
``inject_attention`` so the package's base dependencies stay unchanged.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Sequence
from typing import Any, ClassVar

import torch
from torch import nn

from .metrics import RunningMean
from .policy import Policy
from .target import select_modules

#: Key registered with transformers' AttentionInterface / AttentionMaskInterface.
#: Must not contain "sdpa", "flash_attention" or "flex_attention": transformers
#: substring-matches those to run backend-specific dispatch checks.
ATTN_IMPL_KEY = "tmi_attention"
#: Per-layer attribute holding the attention module's policy instance.
POLICY_ATTR = "_tmi_attention_policy"
#: Root-model attribute remembering the attn_implementation to restore.
PREV_IMPL_ATTR = "_tmi_prev_attn_implementation"

# Models currently injected with an attention policy; the interface key is
# unregistered once the last one is restored.
_ACTIVE_MODELS: weakref.WeakSet[nn.Module] = weakref.WeakSet()


# --------------------------------------------------------------------------- reference math
# ``repeat_kv`` and ``eager_attention`` restate ``repeat_kv`` and ``eager_attention_forward``
# of Hugging Face transformers' Llama model (models/llama/modeling_llama.py, Copyright The
# HuggingFace Inc. team, Apache-2.0), so that a policy's reference path is the model's own
# eager math; see NOTICE.
def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand ``(batch, kv_heads, seq, dim)`` to ``(batch, kv_heads * n_rep, seq, dim)`` (GQA)."""
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_key_value_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    *,
    scaling: float,
    dropout: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """transformers' eager attention, op for op (Llama ``eager_attention_forward``).

    Shapes: ``query`` is ``(batch, heads, q_len, dim)``, ``key``/``value`` are
    ``(batch, kv_heads, kv_len, dim)``, ``attention_mask`` is an additive float
    mask ``(batch, 1, q_len, kv_len)`` or ``None``. Returns the attention output
    as ``(batch, q_len, heads, dim)`` (transposed back, as transformers expects)
    and the post-softmax weights.
    """
    n_rep = getattr(module, "num_key_value_groups", 1)
    key_states = repeat_kv(key, n_rep)
    value_states = repeat_kv(value, n_rep)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attn_weights = attn_weights + attention_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()
    return attn_output, attn_weights


# --------------------------------------------------------------------------- policy kind
class AttentionPolicy(Policy):
    """Base class for attention policies: one instance per attention module.

    Subclasses override ``attention()``; ``prepare``/``restore``/``stats`` keep
    their ``Policy`` meaning. ``forward`` is not used for this kind.
    """

    kind: ClassVar[str] = "attention"
    name: ClassVar[str] = "identity_attention"

    def attention(
        self,
        module: nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        *,
        scaling: float,
        dropout: float = 0.0,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute attention. Default: the eager reference, unchanged.

        ``kwargs`` carries whatever the model forwards to its attention interface
        (e.g. ``position_ids``, ``cache_position``); policies may read but need
        not consume them.
        """
        return eager_attention(
            module, query, key, value, attention_mask, scaling=scaling, dropout=dropout
        )

    def forward(self, module: nn.Module, x: torch.Tensor) -> torch.Tensor:
        raise TypeError(
            f"{type(self).__name__} is an attention policy; it is dispatched through "
            "attention(), not forward()"
        )


class IdentityAttention(AttentionPolicy):
    """Eager attention through the policy path: the check that a policy run with no change
    reproduces the eager baseline.

    Records call count and the mean KV length seen, so result documents state
    the sequence-length regime even for the identity case.
    """

    name = "identity_attention"

    def __init__(self) -> None:
        super().__init__()
        self._kv_len = RunningMean()

    def attention(self, module, query, key, value, attention_mask, *, scaling, dropout=0.0, **kw):
        self._kv_len.update(float(key.shape[-2]))
        return eager_attention(
            module, query, key, value, attention_mask, scaling=scaling, dropout=dropout
        )

    def stats(self) -> dict[str, Any]:
        return {"calls": self._kv_len.count, "mean_kv_length": self._kv_len.mean}


# --------------------------------------------------------------------------- integration
def is_attention_module(name: str, module: nn.Module) -> bool:  # noqa: ARG001
    """Heuristic for transformers attention modules that dispatch via AttentionInterface."""
    return hasattr(module, "num_key_value_groups") and hasattr(module, "layer_idx")


def _dispatch(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The single function registered with transformers; routes to the layer's policy."""
    policy: AttentionPolicy | None = getattr(module, POLICY_ATTR, None)
    if policy is None:  # not a target: eager reference keeps the run comparable
        return eager_attention(
            module, query, key, value, attention_mask, scaling=scaling, dropout=dropout
        )
    return policy.attention(
        module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kwargs
    )


def _register_interface() -> None:
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, eager_mask

    if ATTN_IMPL_KEY not in AttentionInterface._global_mapping:
        AttentionInterface.register(ATTN_IMPL_KEY, _dispatch)
    if ATTN_IMPL_KEY not in AttentionMaskInterface._global_mapping:
        AttentionMaskInterface.register(ATTN_IMPL_KEY, eager_mask)


def _unregister_interface() -> None:
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface

    AttentionInterface._global_mapping.pop(ATTN_IMPL_KEY, None)
    AttentionMaskInterface._global_mapping.pop(ATTN_IMPL_KEY, None)


def is_interface_registered() -> bool:
    from transformers import AttentionInterface

    return ATTN_IMPL_KEY in AttentionInterface._global_mapping


def _set_attn_implementation(model: nn.Module, value: str) -> None:
    model.set_attn_implementation(value)
    actual = model.config._attn_implementation
    if actual != value:
        raise RuntimeError(
            f"could not set attn_implementation={value!r} on {type(model).__name__} "
            f"(it reports {actual!r}); the model does not dispatch through AttentionInterface"
        )


def inject_attention(
    model: nn.Module,
    factory: Callable[[str, nn.Module], AttentionPolicy],
    *,
    types: tuple[type[nn.Module], ...] = (nn.Module,),
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    predicate: Callable[[str, nn.Module], bool] | None = None,
) -> list[tuple[str, AttentionPolicy]]:
    """Attach an attention policy to every matching attention module of ``model``.

    ``model`` must be a transformers ``PreTrainedModel`` (it needs ``config`` and
    ``set_attn_implementation``). Returns ``(qualified_name, policy)`` pairs in
    model order. Modules that already carry a policy are skipped, so repeated
    calls are idempotent like ``inject``.
    """
    if not hasattr(model, "set_attn_implementation") or not hasattr(model, "config"):
        raise TypeError("attention policies require a transformers PreTrainedModel")

    def is_target(name: str, module: nn.Module) -> bool:
        return (
            is_attention_module(name, module)
            and not hasattr(module, POLICY_ATTR)
            and (predicate is None or predicate(name, module))
        )

    selected = select_modules(
        model, types=types, include=include, exclude=exclude, predicate=is_target
    )
    attached: list[tuple[str, AttentionPolicy]] = []
    for qual, module in selected:
        instance = factory(qual, module)
        if not isinstance(instance, AttentionPolicy):
            raise TypeError(f"factory returned {type(instance).__name__}, not an AttentionPolicy")
        instance.attach(qual, module)
        setattr(module, POLICY_ATTR, instance)
        attached.append((qual, instance))

    if attached and model not in _ACTIVE_MODELS:
        _register_interface()
        setattr(model, PREV_IMPL_ATTR, model.config._attn_implementation)
        _set_attn_implementation(model, ATTN_IMPL_KEY)
        _ACTIVE_MODELS.add(model)
    return attached


def uninject_attention(model: nn.Module) -> list[str]:
    """Remove every attention policy from ``model`` and restore its attention backend."""
    restored: list[str] = []
    for qual, module in model.named_modules():
        policy = getattr(module, POLICY_ATTR, None)
        if policy is None:
            continue
        policy.restore(module)
        delattr(module, POLICY_ATTR)
        restored.append(qual)

    if model in _ACTIVE_MODELS:
        _set_attn_implementation(model, getattr(model, PREV_IMPL_ATTR))
        delattr(model, PREV_IMPL_ATTR)
        _ACTIVE_MODELS.discard(model)
        if not _ACTIVE_MODELS:
            _unregister_interface()
    return restored


def attention_policies(model: nn.Module) -> list[tuple[str, AttentionPolicy]]:
    """``(qualified_name, policy)`` for every attention module carrying a policy."""
    return [
        (qual, getattr(module, POLICY_ATTR))
        for qual, module in model.named_modules()
        if hasattr(module, POLICY_ATTR)
    ]
