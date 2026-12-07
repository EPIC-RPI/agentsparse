"""CPU tests for the SparQ attention policy."""

import math
from types import SimpleNamespace

import pytest
import torch
from tmi_studies.sparq import SparQ, transfer_ratio

from torch_model_injector.attention import eager_attention
from torch_model_injector.policies import get_policy


def fake_module(groups=1):
    return SimpleNamespace(num_key_value_groups=groups, training=False)


def reference_sparq(q, K, V, r, k):
    """Paper Algorithm 1 for one head and one query, written with explicit gathers."""
    d = q.shape[-1]
    i1 = q.abs().topk(r).indices
    tau = math.sqrt(d * q[i1].abs().sum().item() / q.abs().sum().item())
    s_hat = torch.softmax(q[i1] @ K[:, i1].T / tau, dim=-1)
    i2 = s_hat.topk(k).indices
    alpha = s_hat[i2].sum()
    s = torch.softmax(q @ K[i2].T / math.sqrt(d), dim=-1)
    return alpha * (s @ V[i2]) + (1 - alpha) * V.mean(0)


def test_matches_paper_reference_single_query():
    torch.manual_seed(0)
    heads, S, d = 3, 40, 16
    q = torch.randn(1, heads, 1, d)
    K = torch.randn(1, heads, S, d)
    V = torch.randn(1, heads, S, d)
    policy = SparQ(r=4, k=8, gqa="per_head")
    out, _ = policy.attention(fake_module(), q, K, V, None, scaling=d**-0.5)
    for h in range(heads):
        ref = reference_sparq(q[0, h, 0], K[0, h], V[0, h], 4, 8)
        torch.testing.assert_close(out[0, 0, h], ref, atol=1e-5, rtol=1e-5)
    st = policy.stats()
    assert st["calls"] == 1 and st["realized_r"] == 4 and st["mean_realized_k"] == 8
    assert st["transfer_ratio"] == pytest.approx(transfer_ratio(4, 8, d, S))
    assert st["kv_bytes_dense"] == 2 * S * d * heads * 4


def test_dense_limits_reproduce_eager_exactly():
    torch.manual_seed(1)
    d, S = 8, 10
    q = torch.randn(2, 4, S, d)
    K = torch.randn(2, 2, S, d)  # GQA, 2 groups
    V = torch.randn(2, 2, S, d)
    mask = torch.full((2, 1, S, S), torch.finfo(torch.float32).min).triu(1)
    ref, _ = eager_attention(fake_module(2), q, K, V, mask, scaling=d**-0.5)
    for gqa in ("shared", "per_head"):
        policy = SparQ(r=d, k=S, gqa=gqa)
        out, _ = policy.attention(fake_module(2), q, K, V, mask, scaling=d**-0.5)
        assert torch.equal(out, ref)
        st = policy.stats()
        assert st["mean_alpha"] == 1.0 and st["transfer_ratio"] > 1.0  # no saving at full r, k


def test_causal_prefill_matches_per_query_decode():
    """Each prefill row must equal what a decode step over the same prefix computes."""
    torch.manual_seed(2)
    d, S = 8, 12
    q = torch.randn(1, 2, S, d)
    K = torch.randn(1, 2, S, d)
    V = torch.randn(1, 2, S, d)
    mask = torch.full((1, 1, S, S), torch.finfo(torch.float32).min).triu(1)
    full, _ = SparQ(r=3, k=4).attention(fake_module(), q, K, V, mask, scaling=d**-0.5)
    for t in range(S):
        step, _ = SparQ(r=3, k=4).attention(
            fake_module(),
            q[:, :, t : t + 1],
            K[:, :, : t + 1],
            V[:, :, : t + 1],
            None,
            scaling=d**-0.5,
        )
        torch.testing.assert_close(full[:, t : t + 1], step, atol=1e-5, rtol=1e-5)


def test_gqa_shared_reads_one_set_per_group():
    torch.manual_seed(3)
    d, S, heads, kv_heads = 8, 32, 4, 2
    q = torch.randn(1, heads, 1, d)
    K = torch.randn(1, kv_heads, S, d)
    V = torch.randn(1, kv_heads, S, d)
    shared = SparQ(r=2, k=4, gqa="shared")
    per_head = SparQ(r=2, k=4, gqa="per_head")
    shared.attention(fake_module(2), q, K, V, None, scaling=d**-0.5)
    per_head.attention(fake_module(2), q, K, V, None, scaling=d**-0.5)
    # Same ratio, but shared transfer is counted once per KV head.
    assert shared.stats()["transfer_ratio"] == pytest.approx(per_head.stats()["transfer_ratio"])
    assert per_head.stats()["kv_bytes_transferred"] == 2 * shared.stats()["kv_bytes_transferred"]


def test_padding_mask_limits_positions_and_accounting():
    d, S = 8, 10
    q = torch.randn(1, 1, 1, d)
    K = torch.randn(1, 1, S, d)
    V = torch.randn(1, 1, S, d)
    mask = torch.zeros(1, 1, 1, S)
    mask[..., :6] = torch.finfo(torch.float32).min  # only 4 positions visible
    policy = SparQ(r=d, k=S)
    out, w = policy.attention(fake_module(), q, K, V, mask, scaling=d**-0.5)
    assert torch.all(w[..., :6] == 0)
    st = policy.stats()
    assert st["mean_kv_length"] == S and st["mean_attended_positions"] == 4
    assert st["mean_realized_k"] == 4
    assert st["transfer_ratio"] == pytest.approx(transfer_ratio(d, S, d, 4))


def test_no_compensation_option():
    torch.manual_seed(4)
    d, S = 8, 20
    q, K, V = torch.randn(1, 1, 1, d), torch.randn(1, 1, S, d), torch.randn(1, 1, S, d)
    a, _ = SparQ(r=2, k=4, compensate=True).attention(fake_module(), q, K, V, None, scaling=0.5)
    b, _ = SparQ(r=2, k=4, compensate=False).attention(fake_module(), q, K, V, None, scaling=0.5)
    assert not torch.allclose(a, b)


def test_chunking_does_not_change_results():
    torch.manual_seed(5)
    d, S = 8, 23
    q, K, V = torch.randn(1, 2, S, d), torch.randn(1, 2, S, d), torch.randn(1, 2, S, d)
    mask = torch.full((1, 1, S, S), torch.finfo(torch.float32).min).triu(1)
    whole = SparQ(r=3, k=5, q_chunk=64)
    chunked = SparQ(r=3, k=5, q_chunk=5)
    a, wa = whole.attention(fake_module(), q, K, V, mask, scaling=d**-0.5)
    b, wb = chunked.attention(fake_module(), q, K, V, mask, scaling=d**-0.5)
    torch.testing.assert_close(a, b)
    torch.testing.assert_close(wa, wb)
    assert whole.stats()["kv_bytes_transferred"] == chunked.stats()["kv_bytes_transferred"]
    assert chunked.stats()["calls"] == 1


def test_dense_prefill_mode_and_dense_prefix():
    torch.manual_seed(6)
    d, S = 8, 16
    q, K, V = torch.randn(1, 2, S, d), torch.randn(1, 2, S, d), torch.randn(1, 2, S, d)
    mask = torch.full((1, 1, S, S), torch.finfo(torch.float32).min).triu(1)
    ref, _ = eager_attention(fake_module(), q, K, V, mask, scaling=d**-0.5)
    # prefill="dense": the multi-row call is exactly eager, single-row decode is sparse.
    dense = SparQ(r=2, k=4, prefill="dense")
    out, _ = dense.attention(fake_module(), q, K, V, mask, scaling=d**-0.5)
    assert torch.equal(out, ref)
    st = dense.stats()
    assert st["dense_rows"] == S and st["transfer_ratio"] == 1.0
    assert st["sparse_rows"] == 0 and st["mean_alpha"] is None
    assert st["transfer_ratio_sparse_rows"] is None
    step, _ = dense.attention(fake_module(), q[:, :, -1:], K, V, None, scaling=d**-0.5)
    st = dense.stats()
    assert st["sparse_rows"] == 1 and st["transfer_ratio"] < 1.0
    assert st["transfer_ratio_sparse_rows"] == pytest.approx(transfer_ratio(2, 4, d, S))
    assert st["mean_attended_positions_sparse_rows"] == S and 0 < st["mean_alpha"] < 1
    # dense_prefix: rows before the prefix are eager, later rows are sparse.
    pre = SparQ(r=2, k=4, dense_prefix=6, q_chunk=4)
    out, _ = pre.attention(fake_module(), q, K, V, mask, scaling=d**-0.5)
    assert torch.equal(out[:, :6], ref[:, :6])
    assert not torch.allclose(out[:, 6:], ref[:, 6:])
    assert pre.stats()["dense_rows"] == 6 and pre.stats()["sparse_rows"] == S - 6
    assert pre.stats()["transfer_ratio_sparse_rows"] < pre.stats()["transfer_ratio"]
    # A decode step past the prefix is sparse; before it, dense.
    late = SparQ(r=2, k=4, dense_prefix=6)
    late.attention(fake_module(), q[:, :, -1:], K, V, None, scaling=d**-0.5)
    assert late.stats()["dense_rows"] == 0
    early = SparQ(r=2, k=4, dense_prefix=6)
    early.attention(fake_module(), q[:, :, :1], K[:, :, :1], V[:, :, :1], None, scaling=d**-0.5)
    assert early.stats()["dense_rows"] == 1


def test_config_validation_and_registry():
    assert get_policy("sparq") is SparQ
    with pytest.raises(ValueError):
        SparQ(r=0)
    with pytest.raises(ValueError):
        SparQ(gqa="mean")
    with pytest.raises(ValueError):
        SparQ(prefill="sometimes")
    assert SparQ(r=16, k=64).to_json() == {
        "policy": "sparq",
        "kind": "attention",
        "config": {
            "r": 16,
            "k": 64,
            "gqa": "shared",
            "compensate": True,
            "prefill": "sparse",
            "dense_prefix": 0,
            "q_chunk": 1024,
            "g": 1,
            "b": 1,
            "layout": 0,
            "perm": None,
            "reuse": 1,
            "reuse_scope": "channels",
            "cache_bytes": 1,
            "max_burst_beats": 64,
            "tile_rows": None,
            "profile": False,
        },
    }


def test_end_to_end_on_tiny_llama():
    transformers = pytest.importorskip("transformers")
    from torch_model_injector import collect_stats, inject, summarize, uninject

    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        attn_implementation="eager",
    )
    model = transformers.LlamaForCausalLM(cfg).eval()
    ids = torch.randint(0, 256, (2, 24))
    with torch.no_grad():
        ref = model(ids).logits
    inject(model, SparQ, {"r": 4, "k": 8})
    with torch.no_grad():
        out = model(ids).logits
    assert out.shape == ref.shape and torch.isfinite(out).all()
    agg = summarize(collect_stats(model))
    assert agg["targets"] == 2
    assert 0 < agg["mean_transfer_ratio"] < 1
    assert agg["total_kv_bytes_transferred"] < agg["total_kv_bytes_dense"]
    with torch.no_grad():
        gen = model.generate(ids[:1, :8], max_new_tokens=4, do_sample=False)
    assert gen.shape == (1, 12)
    uninject(model)
    with torch.no_grad():
        assert torch.equal(model(ids).logits, ref)
