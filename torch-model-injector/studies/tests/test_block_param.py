"""``block_topk_attention`` with blocks other than the operator's 16 slots and segments
other than 64 tokens: the statistics follow the parameters."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
from tmi_studies.block_topk import BlockTopKAttention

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
        p.attention(MOD, q, k, v, mask, scaling=0.125)
        return p.stats()
    finally:
        p.restore(MOD)


def test_block_32_segment_128_counts_pages_and_newest_blocks_by_the_parameters(qkv) -> None:
    """Packed clusters, 32-slot blocks, 128-token segments, budget 2: a query at ``pos``
    reads its 2 selected blocks plus the newest blocks of its open segment,
    ``ceil((pos + 1 - 128 * (pos // 128)) / 32)``; the cache holds one closed segment (4
    clustered blocks) and the open segment's 72 tokens in ``ceil(72 / 32) = 3`` pages.
    Before the fix the open segment was counted in 16-slot pages (``ba.BLK``: 5) and the
    newest blocks from 64-token segments (``usize = 64``): 9 resident blocks and
    3.444 blocks per sparse fetch instead of 7 and 3.667."""
    blk, seg, budget = 32, 128, 2
    st = run(qkv, mode="cluster", cluster_fit="packed", block=blk, segment=seg, clusters=4,
             blocks=budget)
    assert st["resident_blocks_max"] == seg // blk + math.ceil((L - seg) / blk)  # 4 + 3
    sparse = range(seg, L)  # candidates (4 closed-segment blocks) exceed the budget
    newest = [math.ceil((p + 1 - seg * (p // seg)) / blk) for p in sparse]
    assert st["blocks_per_fetch_sparse"] == pytest.approx(budget + sum(newest) / len(newest))
    assert st["rows_sparse"] == 8 * len(sparse)
    total = st["k_bytes_read"] + st["v_bytes_read"] + st["meta_bytes_read"]
    assert total == pytest.approx(st["kv_bytes_read"])


def test_default_blocks_are_unchanged(qkv) -> None:
    """16-slot blocks and 64-token segments: the same counts as the constants gave."""
    st = run(qkv, mode="cluster", cluster_fit="packed", blocks=2)
    assert st["resident_blocks_max"] == 3 * 4 + math.ceil((L - 192) / 16)
    sparse = [p for p in range(L) if (p // 64) * 4 > 2]
    newest = [math.ceil((p + 1 - 64 * (p // 64)) / 16) for p in sparse]
    assert st["blocks_per_fetch_sparse"] == pytest.approx(2 + sum(newest) / len(newest))
