"""CPU tests for the hardware-granularity knobs of SparQ: channel groups, position
blocks, layouts (bytes/requests), calibrated permutations, temporal reuse, cost model."""

import json
import math
from types import SimpleNamespace

import pytest
import torch
from tmi_studies.hwcost import (
    ANCHOR_SHAPE,
    ANCHORS_US,
    HBMModel,
    access_pattern,
    anchor_check,
    anchored_model,
)
from tmi_studies.sparq import SparQ, group_transfer_ratio, transfer_ratio

from torch_model_injector.attention import eager_attention


def fake_module(groups=1):
    return SimpleNamespace(num_key_value_groups=groups, training=False)


def reference_grouped(q, K, V, r, k, g, b, perm=None):
    """Paper Algorithm 1 for one head/query, with channels chosen as aligned groups of g
    (by summed |q|, after relabelling channels by ``perm``) and positions as aligned
    blocks of b (by summed ŝ)."""
    d, S = q.shape[-1], K.shape[0]
    if perm is not None:
        q, K = q[perm], K[:, perm]
    gs = q.abs().view(d // g, g).sum(-1)
    top_groups = gs.topk(r // g).indices
    i1 = torch.cat([torch.arange(t * g, (t + 1) * g) for t in top_groups.tolist()])
    tau = math.sqrt(d * q[i1].abs().sum().item() / q.abs().sum().item())
    s_hat = torch.softmax(q[i1] @ K[:, i1].T / tau, dim=-1)
    nb = -(-S // b)
    bs = torch.nn.functional.pad(s_hat, (0, nb * b - S)).view(nb, b).sum(-1)
    top_blocks = bs.topk(min(k // b, nb)).indices
    i2 = torch.cat([torch.arange(t * b, min((t + 1) * b, S)) for t in top_blocks.tolist()])
    alpha = s_hat[i2].sum()
    s = torch.softmax(q @ K[i2].T / math.sqrt(d), dim=-1)
    return alpha * (s @ V[i2]) + (1 - alpha) * V.mean(0)


def test_groups_and_blocks_match_reference_and_identity_is_paper():
    torch.manual_seed(0)
    heads, S, d = 2, 45, 32
    q = torch.randn(1, heads, 1, d)
    K = torch.randn(1, heads, S, d)
    V = torch.randn(1, heads, S, d)
    for g, b in ((1, 1), (8, 1), (1, 4), (8, 4), (16, 8)):
        policy = SparQ(r=16, k=16, g=g, b=b, gqa="per_head")
        out, _ = policy.attention(fake_module(), q, K, V, None, scaling=d**-0.5)
        for h in range(heads):
            ref = reference_grouped(q[0, h, 0], K[0, h], V[0, h], 16, 16, g, b)
            torch.testing.assert_close(out[0, 0, h], ref, atol=1e-5, rtol=1e-5)
        st = policy.stats()
        assert st["groups"] == 16 // g and st["k_blocks"] == 16 // b
        assert st["transfer_ratio"] == pytest.approx(group_transfer_ratio(16, 16, d, S, b))
    # g=1, b=1 is exactly the paper (the S2 test's reference), same transfer closed form.
    assert group_transfer_ratio(16, 16, d, S, 1) == transfer_ratio(16, 16, d, S)


def test_identity_knobs_reproduce_default_policy_bit_exactly():
    torch.manual_seed(1)
    d, S = 8, 20
    q, K, V = torch.randn(1, 4, S, d), torch.randn(1, 2, S, d), torch.randn(1, 2, S, d)
    mask = torch.full((1, 1, S, S), torch.finfo(torch.float32).min).triu(1)
    a = SparQ(r=4, k=6)
    b = SparQ(r=4, k=6, g=1, b=1, layout=0, reuse=1)
    oa, wa = a.attention(fake_module(2), q, K, V, mask, scaling=d**-0.5)
    ob, wb = b.attention(fake_module(2), q, K, V, mask, scaling=d**-0.5)
    assert torch.equal(oa, ob) and torch.equal(wa, wb)
    assert a.stats()["kv_bytes_transferred"] == b.stats()["kv_bytes_transferred"]
    # Causal rows with fewer than k positions count only what exists (paper accounting).
    assert a.stats()["mean_realized_k"] == pytest.approx(sum(min(6, t + 1) for t in range(S)) / S)
    assert a.stats()["mean_channel_mass"] > 0.5 and a.stats()["mean_topr_hit"] == 1.0


def test_dense_limit_and_gqa_with_groups():
    torch.manual_seed(2)
    d, S = 16, 12
    q, K, V = torch.randn(2, 4, S, d), torch.randn(2, 2, S, d), torch.randn(2, 2, S, d)
    mask = torch.full((2, 1, S, S), torch.finfo(torch.float32).min).triu(1)
    ref, _ = eager_attention(fake_module(2), q, K, V, mask, scaling=d**-0.5)
    for layout in (0, 1, 2, 3, 4):
        policy = SparQ(r=d, k=S, g=8, b=4, layout=layout)
        out, _ = policy.attention(fake_module(2), q, K, V, mask, scaling=d**-0.5)
        assert torch.equal(out, ref)
        assert policy.stats()["mean_alpha"] == 1.0


def test_layout_bytes_and_requests_single_query():
    """One query, no mask, int8 cache: the hw_* stats equal the closed forms of hwcost."""
    torch.manual_seed(3)
    d, S, g, b, r, k = 128, 64, 16, 8, 32, 16
    q, K, V = torch.randn(1, 1, 1, d), torch.randn(1, 1, S, d), torch.randn(1, 1, S, d)
    for layout, tile in ((0, None), (1, None), (2, None), (3, None), (2, 16), (3, 16), (4, None)):
        policy = SparQ(r=r, k=k, g=g, b=b, layout=layout, gqa="per_head", tile_rows=tile)
        policy.attention(fake_module(), q, K, V, None, scaling=d**-0.5)
        st = policy.stats()
        beats = st["hw_step1_beats_per_row"]
        pat = access_pattern(
            layout,
            n=S,
            d=d,
            g=g,
            groups=r // g,
            b=b,
            k_blocks=k // b,
            step1_beats_per_row=beats,
            tile_rows=tile,
        )
        for name in ("step1_k", "step2_k", "step2_v"):
            assert st[f"hw_{name}_bytes_per_row"] == pytest.approx(pat["passes"][name]["bytes"])
            assert st[f"hw_{name}_requests_per_row"] == pytest.approx(
                pat["passes"][name]["requests"]
            )
        assert st["hw_bytes_per_position"] == pytest.approx(pat["bytes_per_position"])
        if layout == 0:
            assert 1 <= beats <= 2  # two groups of 16 channels touch one or two 64-byte beats
        else:
            assert st["hw_step1_k_bytes_per_row"] == r * S  # one byte per selected element
    # b=1 on a tiled store: step 2 pays d/g partial-beat pieces per row.
    one = SparQ(r=32, k=16, g=16, b=1, layout=2, tile_rows=16, gqa="per_head")
    one.attention(fake_module(), q, K, V, None, scaling=d**-0.5)
    assert one.stats()["hw_step2_k_requests_per_row"] == 16 * 8
    assert one.stats()["hw_step2_k_bytes_per_row"] == 16 * 8 * 64
    with pytest.raises(ValueError, match="tile_rows"):
        SparQ(b=8, tile_rows=12)
    # Split layout for a static set of 32 channels: step 1 is one run, step 2 two pieces/row.
    split = SparQ(r=32, k=16, g=32, b=1, layout=4, gqa="per_head")
    split.attention(fake_module(), q, K, V, None, scaling=d**-0.5)
    st = split.stats()
    assert st["hw_step1_k_requests_per_row"] == 1 and st["hw_step1_k_bytes_per_row"] == 32 * S
    assert st["hw_step2_k_requests_per_row"] == 2 * 16
    assert st["hw_step2_k_bytes_per_row"] == 16 * (64 + 2 * 64)  # 32-B piece + 96-B piece


def test_layout_accounting_honours_causal_boundary_and_blocks():
    torch.manual_seed(4)
    d, S, b = 16, 21, 4
    q, K, V = torch.randn(1, 1, S, d), torch.randn(1, 1, S, d), torch.randn(1, 1, S, d)
    mask = torch.full((1, 1, S, S), torch.finfo(torch.float32).min).triu(1)
    policy = SparQ(r=8, k=8, g=8, b=b, layout=2, gqa="per_head")
    policy.attention(fake_module(), q, K, V, mask, scaling=d**-0.5)
    st = policy.stats()
    # Row t sees t+1 positions; whole blocks are read, the last one partially.
    expect_pos = [min(8, t + 1) if t + 1 <= 8 else None for t in range(S)]
    assert st["mean_realized_k"] <= 8
    assert st["mean_realized_k"] >= sum(p for p in expect_pos if p) / S
    assert st["hw_step2_k_requests_per_row"] <= 2 * (d // 8)  # ≤ k_blocks tiles-per-block
    assert st["hw_step2_v_requests_per_row"] <= 2


def test_temporal_reuse_channels_prefill_matches_decode_and_reduces_nothing():
    torch.manual_seed(5)
    d, S, T = 8, 13, 4
    q, K, V = torch.randn(1, 2, S, d), torch.randn(1, 2, S, d), torch.randn(1, 2, S, d)
    mask = torch.full((1, 1, S, S), torch.finfo(torch.float32).min).triu(1)
    full = SparQ(r=3, k=4, reuse=T, reuse_scope="channels", q_chunk=5)
    out_full, _ = full.attention(fake_module(), q, K, V, mask, scaling=d**-0.5)
    fresh = SparQ(r=3, k=4)
    out_fresh, _ = fresh.attention(fake_module(), q, K, V, mask, scaling=d**-0.5)
    # Anchor rows (0, T, 2T, …) equal the fresh policy; the others generally differ.
    for t in range(0, S, T):
        torch.testing.assert_close(out_full[:, t], out_fresh[:, t])
    assert not torch.allclose(out_full, out_fresh)
    # The same computation, token by token through the carried state.
    step = SparQ(r=3, k=4, reuse=T, reuse_scope="channels")
    for t in range(S):
        o, _ = step.attention(
            fake_module(),
            q[:, :, t : t + 1],
            K[:, :, : t + 1],
            V[:, :, : t + 1],
            None,
            scaling=d**-0.5,
        )
        torch.testing.assert_close(out_full[:, t : t + 1], o, atol=1e-5, rtol=1e-5)
    st = full.stats()
    assert st["anchor_rows"] == len(range(0, S, T))
    assert st["kv_bytes_transferred"] == fresh.stats()["kv_bytes_transferred"]  # no byte saving
    assert step.stats()["anchor_rows"] == st["anchor_rows"]
    assert 0 < st["mean_channel_overlap"] <= 1 and 0 <= st["mean_position_overlap"] <= 1


def test_temporal_reuse_positions_skips_step_one_and_reads_new_rows():
    torch.manual_seed(6)
    d, S, T = 8, 14, 3
    q, K, V = torch.randn(1, 2, S, d), torch.randn(1, 1, S, d), torch.randn(1, 1, S, d)
    mask = torch.full((1, 1, S, S), torch.finfo(torch.float32).min).triu(1)
    full = SparQ(r=4, k=4, reuse=T, reuse_scope="positions", q_chunk=4)
    out_full, _ = full.attention(fake_module(2), q, K, V, mask, scaling=d**-0.5)
    step = SparQ(r=4, k=4, reuse=T, reuse_scope="positions")
    for t in range(S):
        o, _ = step.attention(
            fake_module(2),
            q[:, :, t : t + 1],
            K[:, :, : t + 1],
            V[:, :, : t + 1],
            None,
            scaling=d**-0.5,
        )
        torch.testing.assert_close(out_full[:, t : t + 1], o, atol=1e-5, rtol=1e-5)
    st, fresh = full.stats(), SparQ(r=4, k=4)
    fresh.attention(fake_module(2), q, K, V, mask, scaling=d**-0.5)
    assert st["kv_bytes_transferred"] < fresh.stats()["kv_bytes_transferred"]
    # Only anchor rows read the channel pass.
    assert st["hw_step1_k_requests_per_row"] < fresh.stats()["hw_step1_k_requests_per_row"]
    # Non-anchor rows read up to T-1 rows beyond k.
    assert st["mean_realized_k"] <= 4 + (T - 1)


def test_reuse_state_resets_on_new_sequence_and_dense_prefill():
    torch.manual_seed(7)
    d, S = 8, 9
    q, K, V = torch.randn(1, 1, S, d), torch.randn(1, 1, S, d), torch.randn(1, 1, S, d)
    mask = torch.full((1, 1, S, S), torch.finfo(torch.float32).min).triu(1)
    policy = SparQ(r=2, k=4, reuse=4, prefill="dense")
    policy.attention(fake_module(), q, K, V, mask, scaling=d**-0.5)  # dense prefill
    assert policy._state is None
    policy.attention(fake_module(), q[:, :, -1:], K, V, None, scaling=d**-0.5)  # decode anchor
    assert policy._state is not None and policy._state.pos == S - 1
    policy.attention(fake_module(), q, K, V, mask, scaling=d**-0.5)  # new sequence resets
    assert policy._state is None


def _perm_file(tmp_path, target, perm):
    f = tmp_path / "perm.json"
    f.write_text(json.dumps({"model": "test", "per_target": {target: {"perm": perm}}}))
    return str(f)


def test_permutation_is_exact_and_changes_only_group_membership(tmp_path):
    torch.manual_seed(8)
    d, S, heads, kv_heads = 16, 30, 4, 2
    q, K, V = (
        torch.randn(1, heads, S, d),
        torch.randn(1, kv_heads, S, d),
        torch.randn(1, kv_heads, S, d),
    )
    mask = torch.full((1, 1, S, S), torch.finfo(torch.float32).min).triu(1)
    perm = [torch.randperm(d).tolist() for _ in range(kv_heads)]
    path = _perm_file(tmp_path, "x", perm)
    ref, _ = eager_attention(fake_module(2), q, K, V, mask, scaling=d**-0.5)
    # Dense limit: the permuted policy equals eager (up to summation order).
    dense = SparQ(r=d, k=S, perm=path)
    dense.attach("x", None)
    out, _ = dense.attention(fake_module(2), q, K, V, mask, scaling=d**-0.5)
    torch.testing.assert_close(out, ref)
    # g=1: single-channel selection is permutation-invariant, so outputs agree.
    plain, permuted = SparQ(r=4, k=8), SparQ(r=4, k=8, perm=path)
    permuted.attach("x", None)
    a, _ = plain.attention(fake_module(2), q, K, V, mask, scaling=d**-0.5)
    b, _ = permuted.attention(fake_module(2), q, K, V, mask, scaling=d**-0.5)
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
    # g>1: the permutation decides which channels form a group, so results differ but the
    # per-head reference with the same relabelling reproduces them.
    grouped = SparQ(r=8, k=8, g=4, perm=path, gqa="per_head")
    grouped.attach("x", None)
    q1 = q[:, :, :1]
    out, _ = grouped.attention(fake_module(2), q1, K[:, :, :1], V[:, :, :1], None, scaling=d**-0.5)
    K1, V1 = K[:, :, :1], V[:, :, :1]
    for h in range(heads):
        p = torch.tensor(perm[h // 2])
        ref = reference_grouped(q1[0, h, 0], K1[0, h // 2], V1[0, h // 2], 8, 8, 4, 1, perm=p)
        torch.testing.assert_close(out[0, 0, h], ref, atol=1e-5, rtol=1e-5)


def test_permutation_file_validation(tmp_path):
    with pytest.raises(ValueError, match="perm file not found"):
        SparQ(perm=str(tmp_path / "missing.json"))
    bad = _perm_file(tmp_path, "x", [[0, 0, 1, 2]])
    with pytest.raises(ValueError, match="not a permutation"):
        SparQ(perm=bad).attach("x", None)
    with pytest.raises(ValueError, match="no permutation for target"):
        SparQ(perm=bad).attach("y", None)


def test_pair_permutation_commutes_with_rope():
    """A pair-preserving channel permutation (channel i moves with i + d/2) folds into the
    q/k projection rows exactly, provided the head's rotary frequencies are permuted too:
    rope(P x; θ) == P rope(x; π θ)."""
    pytest.importorskip("transformers")
    from tmi_studies.calibrate import pair_permutation
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    torch.manual_seed(9)
    d, L = 16, 7
    counts = torch.rand(d)
    perm = torch.tensor(pair_permutation(counts.tolist()))
    half = d // 2
    assert torch.equal(perm[half:], perm[:half] + half)  # pairs stay pairs
    inv_freq = 1.0 / (10000 ** (torch.arange(0, d, 2).float() / d))
    pos = torch.arange(L).float()

    def tables(freqs):
        emb = torch.cat([torch.outer(pos, freqs)] * 2, -1)
        return emb.cos()[None], emb.sin()[None]

    x = torch.randn(1, 1, L, d)
    cos, sin = tables(inv_freq)
    rot, _ = apply_rotary_pos_emb(x, x, cos, sin)
    cos_p, sin_p = tables(inv_freq[perm[:half]])
    rot_p, _ = apply_rotary_pos_emb(x[..., perm], x[..., perm], cos_p, sin_p)
    torch.testing.assert_close(rot[..., perm], rot_p)


def test_profile_and_permutation_builder(tmp_path):
    torch.manual_seed(10)
    from tmi_studies.calibrate import build_permutation, concentration

    d, S = 16, 40
    q, K, V = torch.randn(1, 2, S, d), torch.randn(1, 1, S, d), torch.randn(1, 1, S, d)
    q[..., 3] = 50.0  # an outlier channel every query selects
    q[..., 11] = -50.0
    policy = SparQ(r=4, k=8, profile=True)
    policy.attention(fake_module(2), q, K, V, None, scaling=d**-0.5)
    prof = policy.profile()
    assert prof["rows"] == S and len(prof["selection_frequency"]) == 1
    freq = prof["selection_frequency"][0]
    assert freq[3] == 1.0 and freq[11] == 1.0 and abs(sum(freq) - 4) < 1e-9
    perm = build_permutation(freq, pairs=False)
    assert set(perm[:2]) == {3, 11}
    # Concentration: after permuting, the top group of 4 holds the two outliers.
    before = concentration(freq, list(range(d)), g=4, groups=1)
    after = concentration(freq, perm, g=4, groups=1)
    assert after >= before and after >= 0.5
    pp = build_permutation(freq, pairs=True)
    assert sorted(pp) == list(range(d)) and pp[8:] == [c + 8 for c in pp[:8]]
    il = build_permutation(freq, pairs="interleave")
    assert sorted(il) == list(range(d)) and il[1::2] == [c + 8 for c in il[0::2]]
    assert il[:2] == [3, 11]  # the outliers are one RoPE pair (3, 3 + d/2): it comes first


def test_cost_model_reproduces_hardware_points_and_anchors():
    for layout, g, groups, b, kb, expect in (
        (1, 16, 2, 8, 32, 48.0),
        (1, 16, 1, 8, 32, 32.0),
        (1, 16, 4, 8, 32, 80.0),
        (1, 4, 8, 8, 32, 48.0),
        (1, 64, 1, 8, 32, 80.0),
        (1, 16, 2, 32, 8, 48.0),
        (1, 16, 2, 8, 64, 64.0),
        (0, 16, 2, 8, 32, 144.0),
    ):
        pat = access_pattern(layout, n=4096, g=g, groups=groups, b=b, k_blocks=kb)
        assert pat["bytes_per_position"] == expect
    assert (
        access_pattern(0, n=4096, g=16, groups=2, b=8, k_blocks=32, step1_beats_per_row=1)[
            "bytes_per_position"
        ]
        == 80.0
    )
    # Single tiled layout: same bytes as the copy, one K copy, tile-granular step 2.
    one = access_pattern(2, n=4096, g=16, groups=2, b=8, k_blocks=32)
    two = access_pattern(1, n=4096, g=16, groups=2, b=8, k_blocks=32)
    assert one["bytes"] == two["bytes"] and one["k_copies"] == 1 and two["k_copies"] == 2
    assert one["passes"]["step2_k"]["requests"] == 32 * 8
    assert one["passes"]["step2_k"]["beats_per_request"] == 2.0
    dense = access_pattern(0, **ANCHOR_SHAPE, dense=True)
    assert dense["bytes_per_position"] == 256.0
    hbm = anchored_model()
    rows = {r["anchor"]: r for r in anchor_check(hbm)}
    assert rows["dense"]["ratio"] == pytest.approx(1.0)
    for name in ANCHORS_US:
        if name.startswith("tiled"):
            assert 0.9 < rows[name]["ratio"] < 1.1  # the tiled anchors are reproduced
    assert rows["row-major r32 k256 (2 beats/row)"]["ratio"] < 0.7  # and this one is not
    assert HBMModel().efficiency(1) == 0.55 and HBMModel().efficiency(64) == 0.99
    assert 0.55 < HBMModel().efficiency(2) < 0.99
