"""CPU tests for attention policies: eager equivalence and clean round-trip.

Uses a randomly initialised tiny Llama built from a config (no download) with
GQA (4 heads over 2 KV heads) so the repeat_kv path is exercised.
"""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from transformers import AttentionInterface, LlamaConfig, LlamaForCausalLM  # noqa: E402
from transformers.masking_utils import AttentionMaskInterface  # noqa: E402

from torch_model_injector import (  # noqa: E402
    ATTN_IMPL_KEY,
    AttentionPolicy,
    IdentityAttention,
    collect_stats,
    inject,
    summarize,
    uninject,
)
from torch_model_injector.attention import POLICY_ATTR, eager_attention  # noqa: E402
from torch_model_injector.policies import get_policy  # noqa: E402


@pytest.fixture
def llama():
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        attn_implementation="eager",
    )
    return LlamaForCausalLM(cfg).eval()


@pytest.fixture
def batch():
    torch.manual_seed(1)
    ids = torch.randint(0, 256, (2, 12))
    mask = torch.ones_like(ids)
    mask[1, :3] = 0  # left padding on the second row exercises the padding mask
    return ids, mask


def logits(model, batch):
    ids, mask = batch
    with torch.no_grad():
        return model(input_ids=ids, attention_mask=mask).logits


def test_identity_attention_matches_eager_exactly(llama, batch):
    baseline = logits(llama, batch)
    report = inject(llama, IdentityAttention)
    assert report.targets == [f"model.layers.{i}.self_attn" for i in range(3)]
    assert llama.config._attn_implementation == ATTN_IMPL_KEY
    assert torch.equal(logits(llama, batch), baseline)

    stats = collect_stats(llama)
    assert set(stats) == set(report.targets)
    assert stats["model.layers.0.self_attn"]["policy"] == "identity_attention"
    assert stats["model.layers.0.self_attn"]["stats"]["calls"] == 1
    assert stats["model.layers.0.self_attn"]["stats"]["mean_kv_length"] == 12.0
    assert summarize(stats)["targets"] == 3


def test_uninject_round_trips(llama, batch):
    baseline = logits(llama, batch)
    report = inject(llama, IdentityAttention)
    restored = uninject(llama)
    assert sorted(restored) == sorted(report.targets)
    assert llama.config._attn_implementation == "eager"
    assert not any(hasattr(m, POLICY_ATTR) for m in llama.modules())
    assert ATTN_IMPL_KEY not in AttentionInterface._global_mapping
    assert ATTN_IMPL_KEY not in AttentionMaskInterface._global_mapping
    assert collect_stats(llama) == {}
    assert torch.equal(logits(llama, batch), baseline)
    # A second cycle works from the restored state.
    inject(llama, IdentityAttention)
    assert torch.equal(logits(llama, batch), baseline)
    uninject(llama)


def test_include_filters_layers_and_rest_stays_eager(llama, batch):
    baseline = logits(llama, batch)
    report = inject(llama, IdentityAttention, include=["model.layers.1.self_attn"])
    assert report.targets == ["model.layers.1.self_attn"]
    # Untargeted layers run the eager reference under the injected interface.
    assert torch.equal(logits(llama, batch), baseline)
    assert collect_stats(llama)["model.layers.1.self_attn"]["stats"]["calls"] == 1
    uninject(llama)


def test_repeated_injection_is_idempotent(llama):
    inject(llama, IdentityAttention)
    assert inject(llama, IdentityAttention).targets == []
    uninject(llama)


def test_generation_with_kv_cache_matches_eager(llama):
    torch.manual_seed(2)
    ids = torch.randint(0, 256, (1, 8))
    with torch.no_grad():
        ref = llama.generate(ids, max_new_tokens=6, do_sample=False)
    inject(llama, IdentityAttention)
    with torch.no_grad():
        out = llama.generate(ids, max_new_tokens=6, do_sample=False)
    assert torch.equal(out, ref)
    # Prefill + 5 decode steps (the last token is not re-encoded).
    assert collect_stats(llama)["model.layers.0.self_attn"]["stats"]["calls"] == 6
    uninject(llama)


def test_custom_policy_receives_eager_mask(llama, batch):
    """The registered mask interface must hand policies the additive float eager mask."""
    seen = {}

    class Probe(AttentionPolicy):
        name = "probe"

        def attention(self, module, q, k, v, attention_mask, *, scaling, dropout=0.0, **kw):
            seen["mask"] = attention_mask
            seen["kwargs"] = set(kw)
            return eager_attention(module, q, k, v, attention_mask, scaling=scaling, dropout=0.0)

    inject(llama, Probe, include=["model.layers.0.self_attn"])
    logits(llama, batch)
    mask = seen["mask"]
    assert mask is not None and mask.shape == (2, 1, 12, 12) and mask.dtype == torch.float32
    assert mask[0, 0, 0, 1] < -1e30 and mask[0, 0, 0, 0] == 0  # causal
    assert mask[1, 0, 5, 0] < -1e30  # padding on row 1
    uninject(llama)


def test_attention_policy_rejects_forward_and_plain_modules():
    with pytest.raises(TypeError):
        IdentityAttention().forward(torch.nn.Linear(2, 2), torch.zeros(2))
    with pytest.raises(TypeError):
        inject(torch.nn.Linear(2, 2), IdentityAttention)


def test_registry_and_kind():
    assert get_policy("identity_attention") is IdentityAttention
    assert IdentityAttention.kind == "attention"
    assert get_policy("magnitude_prune").kind == "module"
