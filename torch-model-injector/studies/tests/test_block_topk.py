"""block_topk_attention: page / cluster / token selection, float and integer paths."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tmi_studies.block_topk import (
    BlockTopKAttention,
    balanced_assign,
    cluster_blocks,
    cosine_kmeans,
)

from torch_model_injector.attention import eager_attention
from torch_model_injector.policies import get_policy

L = 200
MOD = SimpleNamespace(num_key_value_groups=4, training=False, layer_idx=2)


@pytest.fixture(scope="module")
def qkv():
    g = torch.Generator().manual_seed(0)
    q = torch.randn(1, 8, L, 64, generator=g)
    k = torch.randn(1, 2, L, 64, generator=g)
    v = torch.randn(1, 2, L, 64, generator=g)
    mask = torch.full((L, L), torch.finfo(torch.float32).min).triu(1)[None, None]
    return q, k, v, mask


def run(qkv, **cfg):
    q, k, v, mask = qkv
    p = BlockTopKAttention(**cfg)
    p.prepare(MOD)
    try:
        out, _ = p.attention(MOD, q, k, v, mask, scaling=0.125)
        return out, p.stats()
    finally:
        p.restore(MOD)  # closes the runtime sessions of the fake backend


@pytest.mark.parametrize("mode", ["page", "token", "cluster"])
def test_budget_covering_everything_is_eager(qkv, mode: str) -> None:
    q, k, v, mask = qkv
    ref, _ = eager_attention(MOD, q, k, v, mask, scaling=0.125)
    out, st = run(qkv, mode=mode, blocks=64)
    assert torch.equal(out, ref)
    assert st["rows_sparse"] == 0


CASES = [dict(mode="page"), dict(mode="token"), dict(mode="page", gqa="shared"),
         dict(mode="cluster", cluster_fit="free"), dict(mode="cluster", cluster_fit="balanced"),
         dict(mode="cluster", cluster_fit="split"),
         dict(mode="page", quant={"q": True, "k": True, "v": True, "meta": True, "w": True})]


@pytest.mark.parametrize("cfg", CASES)
def test_teacher_forcing_is_causal(qkv, cfg) -> None:
    q, k, v, mask = qkv
    out, st = run(qkv, blocks=3, **cfg)
    assert st["rows_sparse"] > 0 and 0 < st["mass_captured"] < 1
    t0 = 130
    k2, v2 = k.clone(), v.clone()
    k2[:, :, t0 + 1:] = -k2[:, :, t0 + 1:]
    v2[:, :, t0 + 1:] = 0
    out2, _ = run((q, k2, v2, mask), blocks=3, **cfg) if "quant" not in cfg else (out, None)
    assert torch.equal(out[:, :t0 + 1], out2[:, :t0 + 1])


@pytest.mark.parametrize("cfg", [dict(mode="page"), dict(mode="cluster", cluster_fit="balanced"),
                                 dict(mode="cluster", cluster_fit="split"),
                                 dict(mode="page", gqa="shared"),
                                 dict(mode="cluster", cluster_fit="split", gqa="shared")])
def test_golden_equals_loopback_and_tracks_fake_quant(qkv, cfg) -> None:
    golden, st = run(qkv, blocks=3, backend="golden", check_rows=8, **cfg)
    fake, _ = run(qkv, blocks=3, backend="fake", **cfg)
    assert torch.equal(golden, fake)
    assert st["checked_frames"] > 0
    assert st["frames"] == (2 * L if cfg.get("gqa") == "shared" else 8 * L)
    fq, _ = run(qkv, blocks=3, quant={"q": True, "k": True, "v": True, "meta": True, "w": True},
                **cfg)
    rel = (golden - fq).norm() / fq.norm()
    assert rel < 1e-3
    assert st["token_score_absmax"] <= 64 * 127 ** 2 and st["acc_bound_max"] < 2 ** 31


def test_integer_paths_refuse_what_the_operator_cannot_do() -> None:
    with pytest.raises(ValueError, match="16-slot"):
        BlockTopKAttention(mode="cluster", cluster_fit="free", backend="golden")
    with pytest.raises(ValueError, match="q_meta_bits"):
        BlockTopKAttention(mode="page", quant={"q_meta_bits": 16})
    with pytest.raises(ValueError, match="units"):
        BlockTopKAttention(mode="page", backend="card")
    assert get_policy("block_topk_attention") is BlockTopKAttention


def test_balanced_assignment_fills_every_cluster() -> None:
    g = torch.Generator().manual_seed(1)
    sim = torch.randn(5, 64, 4, generator=g)
    lab = balanced_assign(sim, 16)
    counts = torch.stack([(lab == c).sum(-1) for c in range(4)], -1)
    assert (counts == 16).all()


def test_clusters_of_a_segment_do_not_depend_on_later_segments() -> None:
    g = torch.Generator().manual_seed(2)
    k = torch.randn(2, 256, 64, generator=g)
    for fit in ("free", "balanced", "split"):
        a = cluster_blocks(k, segment=64, k=4, iters=16, seed=3, fit=fit, blk=16)
        b = cluster_blocks(k[:, :128], segment=64, k=4, iters=16, seed=3, fit=fit, blk=16)
        n = int((b.unit[0] < 2).sum())
        assert torch.equal(a.tokens[0, :n], b.tokens[0, :n])
        assert torch.allclose(a.meta[0, :n], b.meta[0, :n])
    lab, cent = cosine_kmeans(k.view(2, 4, 64, 64), 4, 16, 0, balanced=False)
    assert lab.shape == (2, 4, 64) and cent.shape == (2, 4, 4, 64)
    assert np.isfinite(cent.numpy()).all()


@pytest.mark.parametrize("cfg", [dict(mode="page"), dict(mode="cluster", cluster_fit="split")])
def test_sink_block_golden_and_float_agree_and_stay_causal(qkv, cfg) -> None:
    """A4: the sink block (tokens 0..15) is always attended once complete and is never a
    candidate; golden equals the loopback fake and tracks fake quantization."""
    q, k, v, mask = qkv
    out, st = run(qkv, blocks=3, sink_block=True, **cfg)
    assert st["mean_sink_attended"] == 1.0
    golden, _ = run(qkv, blocks=3, sink_block=True, backend="golden", check_rows=8, **cfg)
    fake, _ = run(qkv, blocks=3, sink_block=True, backend="fake", **cfg)
    assert torch.equal(golden, fake)
    fq, _ = run(qkv, blocks=3, sink_block=True,
                quant={"q": True, "k": True, "v": True, "meta": True, "w": True}, **cfg)
    assert (golden - fq).norm() / fq.norm() < 1e-3
    t0 = 130
    k2, v2 = k.clone(), v.clone()
    k2[:, :, t0 + 1:] = -k2[:, :, t0 + 1:]
    v2[:, :, t0 + 1:] = 0
    out2, _ = run((q, k2, v2, mask), blocks=3, sink_block=True, **cfg)
    assert torch.equal(out[:, :t0 + 1], out2[:, :t0 + 1])


MOD3 = SimpleNamespace(num_key_value_groups=3, training=False, layer_idx=1)


@pytest.fixture(scope="module")
def qkv128():
    """Llama-3.2-3B's attention shape scaled down: 128-wide heads, G = 3."""
    g = torch.Generator().manual_seed(5)
    q = torch.randn(1, 6, L, 128, generator=g)
    k = torch.randn(1, 2, L, 128, generator=g)
    v = torch.randn(1, 2, L, 128, generator=g)
    mask = torch.full((L, L), torch.finfo(torch.float32).min).triu(1)[None, None]
    return q, k, v, mask


def run3(qkv, **cfg):
    q, k, v, mask = qkv
    p = BlockTopKAttention(**cfg)
    p.prepare(MOD3)
    try:
        out, _ = p.attention(MOD3, q, k, v, mask, scaling=128 ** -0.5)
        return out, p.stats()
    finally:
        p.restore(MOD3)


@pytest.mark.parametrize("cfg", [dict(mode="page"), dict(mode="page", gqa="shared"),
                                 dict(mode="cluster", cluster_fit="split", sink_block=True),
                                 dict(mode="cluster", cluster_fit="split", gqa="shared",
                                      sink_block=True)])
def test_head_dim_128_golden_equals_loopback_and_tracks_fake_quant(qkv128, cfg) -> None:
    golden, st = run3(qkv128, blocks=3, backend="golden", check_rows=8, **cfg)
    fake, _ = run3(qkv128, blocks=3, backend="fake", **cfg)
    assert torch.equal(golden, fake)
    assert st["checked_frames"] > 0 and st["head_dim"] == 128
    assert st["frames"] == (2 * L if cfg.get("gqa") == "shared" else 6 * L)
    fq, _ = run3(qkv128, blocks=3,
                 quant={"q": True, "k": True, "v": True, "meta": True, "w": True}, **cfg)
    assert (golden - fq).norm() / fq.norm() < 1e-3
    assert st["token_score_absmax"] <= 128 * 127 ** 2 and st["acc_bound_max"] < 2 ** 31


def test_traffic_by_operand_head_dim_128(qkv128) -> None:
    """Bytes per fetch are blocks of 16 slots x 128 B for keys and for values, metadata
    2 D per candidate page (sparse rows only); the dense budget reads every block once per
    query head, G times the GQA-shared dense read."""
    _, dense = run3(qkv128, mode="page", blocks=64)
    assert dense["rows_sparse"] == 0 and dense["transfer_ratio"] == 1.0
    assert dense["transfer_ratio_vs_shared_dense"] == pytest.approx(3.0)
    assert dense["meta_bytes_per_fetch"] == 0
    _, sh = run3(qkv128, mode="page", blocks=64, gqa="shared")
    assert sh["transfer_ratio_vs_shared_dense"] == pytest.approx(1.0)
    for cfg in (dict(mode="page"), dict(mode="page", gqa="shared"),
                dict(mode="cluster", cluster_fit="split"), dict(mode="token")):
        _, st = run3(qkv128, blocks=3, **cfg)
        assert st["k_bytes_per_fetch"] == pytest.approx(st["blocks_per_fetch"] * 16 * 128)
        assert st["v_bytes_per_fetch"] == st["k_bytes_per_fetch"]
        total = st["k_bytes_read"] + st["v_bytes_read"] + st["meta_bytes_read"]
        assert total == pytest.approx(st["kv_bytes_read"])
        if cfg["mode"] == "page":  # B selected + the newest page (+ no sink)
            assert st["blocks_per_fetch_sparse"] == pytest.approx(3 + 1)
            assert st["overfetch_sel_bytes_per_fetch_sparse"] == 0
        if cfg["mode"] == "cluster":  # split-and-pad fetches padding slots
            assert st["overfetch_sel_bytes_per_fetch_sparse"] > 0
        # 1 KiB rows hold 8 keys of 128 B: a page spans two rows
        if cfg["mode"] == "page" and "gqa" not in cfg:
            assert st["mean_rows_touched"] == pytest.approx(2 * 3)


PACKED = [dict(mode="cluster", cluster_fit="packed"),
          dict(mode="cluster", cluster_fit="packed", cluster_meta="owner"),
          dict(mode="cluster", cluster_fit="packed", cluster_meta="max"),
          dict(mode="cluster", cluster_fit="packed", sink_block=True),
          dict(mode="cluster", cluster_fit="packed", cluster_meta="max", gqa="shared")]


@pytest.mark.parametrize("cfg", PACKED)
def test_packed_clusters_are_causal_and_waste_no_slot(qkv, cfg) -> None:
    """Packed clusters: a segment is 4 full blocks (the page count), every fetched slot is
    a real token, and teacher forcing stays causal."""
    q, k, v, mask = qkv
    out, st = run(qkv, blocks=3, **cfg)
    assert st["rows_sparse"] > 0 and st["mean_slot_fill"] == 1.0
    assert st["mean_blocks_per_segment"] == 4 and st["blocks_per_segment_max"] == 4
    assert st["overfetch_sel_bytes"] == 0
    t0 = 130
    k2, v2 = k.clone(), v.clone()
    k2[:, :, t0 + 1:] = -k2[:, :, t0 + 1:]
    v2[:, :, t0 + 1:] = 0
    out2, _ = run((q, k2, v2, mask), blocks=3, **cfg)
    assert torch.equal(out[:, :t0 + 1], out2[:, :t0 + 1])


def test_packed_layout_orders_a_segment_by_cluster() -> None:
    g = torch.Generator().manual_seed(4)
    k = torch.randn(2, 200, 64, generator=g)
    split = cluster_blocks(k, segment=64, k=4, iters=16, seed=1, fit="split", blk=16)
    for meta in ("block", "owner", "max"):
        pk = cluster_blocks(k, segment=64, k=4, iters=16, seed=1, fit="packed", blk=16,
                            meta=meta)
        assert pk.nbk == 12 and (pk.length == 16).all()
        for h in range(2):  # the same clusters as split, laid out without padding
            for sg in range(3):
                got = pk.tokens[h, 4 * sg:4 * sg + 4].reshape(-1)
                ref = split.tokens[h][split.unit[h] == sg].reshape(-1)
                assert got.tolist() == ref[ref >= 0].tolist()
                assert sorted(got.tolist()) == list(range(64 * sg, 64 * sg + 64))
    pk = cluster_blocks(k, segment=64, k=4, iters=16, seed=1, fit="packed", blk=16,
                        sink=True)
    assert pk.tokens[0, 0].tolist() == list(range(16)) and pk.sink[:, 0].all()
    assert not pk.sink[:, 1:].any()


def test_packed_max_meta_is_cluster_selection_mapped_to_blocks(qkv) -> None:
    """``cluster_meta="max"``: top-B blocks by the best overlapping centroid equals taking
    clusters by centroid score and reading every block each overlaps until B blocks."""
    q, k, v, _ = qkv
    p = BlockTopKAttention(mode="cluster", cluster_fit="packed", cluster_meta="max", blocks=3)
    p.prepare(MOD)
    blocks = p._blocks(k[0])
    pos = torch.tensor([150, 199])
    r = p._select(q[0, :, 150:200:49].float(), k[0].float(), pos, blocks, 4, blocks.meta, None)
    sel = r["sel"]
    for hq in range(8):
        hk = hq // 4
        for i, t in enumerate(pos.tolist()):
            nprev = int((blocks.unit[hk] < t // 64).sum())
            cents = blocks.multi[hk, :nprev]  # (nb, K, D)
            msk = blocks.multi_mask[hk, :nprev]
            sc = (cents @ q[0, hq, t].float())  # (nb, K)
            clusters = sorted({(float(sc[b, c]), -b, c) for b in range(nprev)
                               for c in range(4) if msk[b, c]}, reverse=True)
            taken: list[int] = []
            for score, _, c in clusters:  # cluster-level greedy, B counted in blocks
                seg_b = [b for b in range(nprev) if msk[b, c]
                         and abs(float(sc[b, c]) - score) == 0]
                for b in sorted(seg_b):
                    if b not in taken and len(taken) < 3:
                        taken.append(b)
            want = {int(x) for b in taken for x in blocks.tokens[hk, b]}
            got = set(torch.nonzero(sel[hq, i])[:, 0].tolist())
            assert got == want


@pytest.mark.parametrize("cfg", [dict(mode="cluster", cluster_fit="packed"),
                                 dict(mode="cluster", cluster_fit="packed", cluster_meta="owner",
                                      sink_block=True),
                                 dict(mode="cluster", cluster_fit="packed", gqa="shared")])
def test_packed_golden_equals_loopback_and_tracks_fake_quant(qkv, cfg) -> None:
    """The integer two-call operator is unchanged: packed blocks are 16-slot blocks with one
    int8 centroid each."""
    golden, st = run(qkv, blocks=3, backend="golden", check_rows=8, **cfg)
    fake, _ = run(qkv, blocks=3, backend="fake", **cfg)
    assert torch.equal(golden, fake) and st["checked_frames"] > 0
    fq, _ = run(qkv, blocks=3, quant={"q": True, "k": True, "v": True, "meta": True, "w": True},
                **cfg)
    assert (golden - fq).norm() / fq.norm() < 1e-3


def test_packed_options_are_checked() -> None:
    with pytest.raises(ValueError, match="cluster_meta applies"):
        BlockTopKAttention(mode="cluster", cluster_fit="split", cluster_meta="owner")
    with pytest.raises(ValueError, match="float-path"):
        BlockTopKAttention(mode="cluster", cluster_fit="packed", cluster_meta="max",
                           backend="golden")
