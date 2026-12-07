"""Block-sparse attention over the KV cache (page-wise after Quest, cluster-wise after STARC)
as an attention policy, with float evaluation, fake quantization, the integer golden model
of the two-call operator (``units.block_attention``) and the statistics that size hardware.

**Selection, per query at position t** (one query head; ``gqa="shared"`` sums block scores
over the query heads of a KV head and selects once for the group). The cache is cut into
blocks of ``block`` (16) slots; ``blocks`` = ``B`` is the budget.

- ``mode="page"`` (Quest, Tang et al. 2024, arXiv:2406.10774): block ``b`` = tokens
  ``16b .. 16b+15``; metadata = per-channel min and max of its keys; score = Quest's bound
  ``sum_c max(q_c max_c, q_c min_c)``. Candidates: pages before the one holding ``t``; that
  newest page is always attended densely (Quest attends the newest page). ``n_cand =
  t // 16``, ``n_dense = 1``.
- ``mode="cluster"`` (STARC, ASPLOS '26, section 5 and Algorithm 1): the cache is cut into
  segments of ``segment`` = 64 tokens; once a segment is complete its keys are clustered by
  cosine K-means (``clusters`` = 4, random initialisation, at most ``iters`` = 16 Lloyd
  iterations; keys only, values inherit the labels), its tokens are remapped so each cluster
  is contiguous, and the clusters stay fixed for the rest of the sequence. The query scores
  every centroid by ``q . mu`` (Algorithm 1 line 19) and the best are retrieved; the tokens
  of the current, unclustered segment are always attended (line 23). Assignment is by the
  dot product of the normalised key with the centroid, and the centroid is the mean of its
  normalised members, not re-normalised (Table 1: MAC_AB against the stored centroid; the
  update averages). Three ways to fit clusters to memory blocks (``cluster_fit``):

  - ``"free"``: the paper as published. Variable-size clusters, top clusters until the
    token budget ``16 B`` is reached, the last one truncated to its first tokens (line 22).
    Not mappable onto 16-slot blocks; the reference for the two below.
  - ``"balanced"``: the K-means assignment step is capacity-constrained (exactly
    ``segment / clusters`` = 16 tokens per cluster: deferred acceptance, each unassigned key
    proposes to its most similar non-full cluster, which keeps its most similar proposers),
    so a segment is exactly 4 blocks. Departs from STARC.
  - ``"split"``: free clusters, each split into ceil(len / 16) blocks of 16 slots, the last
    one padded (padding masked on the host); each block carries its cluster's centroid, so
    the blocks of a cluster tie and are taken in storage order. Departs from STARC.
  - ``"packed"``: free clusters laid out contiguously: within a segment, tokens ordered by
    cluster (clusters in label order, tokens in position order inside a cluster) and cut
    into 16-slot blocks with no padding, so a block may hold the tail of one cluster and the
    head of the next (and a segment is exactly ``segment / 16`` blocks, the page count).
    Every token of a selected block is attended, neighbours from another cluster included
    (the over-fetch is used). Block metadata (``cluster_meta``): ``"block"`` the centroid of
    the block's own tokens (mean of their normalised keys), ``"owner"`` the centroid of the
    cluster owning most of its slots (ties to the lower label), or ``"max"`` (float path
    only) the best score over the clusters the block overlaps: selecting clusters by
    centroid and reading every block they overlap, ``B`` counted in blocks read, which is
    STARC's cluster-level retrieval on a block memory. ``"block"`` and ``"owner"`` keep the
    operator's contract (one int8 vector per block).

  Candidates: blocks of complete segments before the segment holding ``t``. The
  current segment's tokens ``64 (t // 64) .. t`` are attended densely.
- ``mode="token"``: the exact top ``16 B`` tokens by ``q . k`` among the candidates of page
  mode (shared: by the group's summed softmax), plus the dense newest page: the upper
  bound of selection quality, at token granularity.

Every rule only looks at positions ``<= t``, so a teacher-forced pass scores each token as
a decode step at ``t`` would (STARC clusters a segment only when it is complete, and only
queries after it use those clusters). Exceptions, stated: the per-channel key scale and the
centroid scale of the integer paths are computed over the whole resident cache
(the A1 format of ``units.block_attention`` fixes a static calibration; here it is taken
from the evaluated window itself).

**Numerics** (``backend``):

- ``"float"``: the attention math of eager attention over the selected tokens (model dtype,
  bit-identical to eager when nothing is excluded). ``quant`` adds fake quantization per
  operand, to measure each one's cost: ``{"q", "k", "v", "meta", "w"}`` true/false and
  ``"k_scale": "channel" | "token"`` (A1: keys int8 per channel per KV head, the key scale
  folded into the query before quantizing it per vector; values int8 per token, the value
  scale folded into int16 weights per query; page metadata = the exact min/max of the
  integer keys; centroids int8 in the key integer domain with one scale per KV head).
- ``"golden"``: the integer operator: ``select_and_score`` and ``weighted_gather`` of
  ``units.block_attention`` (torch fast paths; ``check_rows`` frames per call recomputed by
  the NumPy reference, which must agree bit for bit), softmax on the host in float32.
- ``"fake"`` / ``"sim"`` / ``"card"``: the same two calls through an operator runtime
  session (``opbackend.Operator``): the loopback fake (``fake``, never evidence), or
  ``agentsparse.runtime`` with ``backend_options.units = {"select": ..., "gather": ...}``.

**Statistics** (rows where selection excludes something, ``n_cand > B``, unless named
otherwise): blocks scored and selected per query, real tokens attended, attention mass the
selection captures (dense softmax over the float scores), KV bytes read per query against
the dense unit (``B >= n_cand``: every block, no metadata pass) and against the GQA-shared
dense read, bytes by operand (keys, values, metadata), blocks read and over-fetch per fetch
(one query of one fetch head), memory rows touched (``row_bytes`` = 1 KiB rows: 16 keys at
D = 64, 8 at D = 128) and contiguous runs of rows, slot fill (real tokens per slot fetched);
with the integer paths also the block-score, token-score and accumulator ranges and how
often the B-th and the (B+1)-th candidate tie. Bytes are counted in 16-slot blocks of
``16 D`` bytes, so they follow the head width.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from torch_model_injector.attention import AttentionPolicy, repeat_kv
from torch_model_injector.metrics import RunningMean

from .units import block_attention as ba

_MODES = ("page", "cluster", "token")
_FITS = ("free", "balanced", "split", "packed")
_CMETA = ("block", "owner", "max")
_GQA = ("per_head", "shared")
_BACKENDS = ("float", "golden", "fake", "sim", "card")
_QKEYS = ("q", "k", "v", "meta", "w")
NONE_UNIT = 1 << 40  # unit of a padding block: never a candidate
QW = ba.WMAX


# --------------------------------------------------------------------------- quantization
def fake_quant(x: torch.Tensor, dim: int | tuple[int, ...], qmax: int
               ) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric quantization over ``dim`` (the injector's rule: ``s = absmax / qmax``,
    round half to even, clamp): returns the integer values (as floats) and the scale."""
    amax = x.abs().amax(dim=dim, keepdim=True).float()
    scale = torch.where(amax > 0, amax / qmax, torch.ones_like(amax))
    return torch.round(x.float() / scale).clamp_(-qmax, qmax), scale


# --------------------------------------------------------------------------- clustering
def balanced_assign(sim: torch.Tensor, cap: int) -> torch.Tensor:
    """Capacity-constrained assignment of ``sim`` ``(..., N, K)`` (N = K cap): deferred
    acceptance, ties to the lower key index. Returns labels ``(..., N)``."""
    n, k = sim.shape[-2:]
    lab = torch.full(sim.shape[:-1], -1, dtype=torch.long, device=sim.device)
    count = torch.zeros(*sim.shape[:-2], k, dtype=torch.long, device=sim.device)
    ar = torch.arange(n, device=sim.device).expand(*sim.shape[:-2], n).contiguous()
    neg = torch.finfo(sim.dtype).min
    for _ in range(k + 1):
        un = lab < 0
        if not un.any():
            break
        full = count >= cap
        best = sim.masked_fill(full[..., None, :], neg).argmax(-1)
        for c in range(k):
            prop = un & (best == c)
            val = torch.where(prop, sim[..., c], torch.full_like(sim[..., c], neg))
            order = val.sort(dim=-1, descending=True, stable=True).indices
            rank = torch.empty_like(order).scatter_(-1, order, ar)
            acc = prop & (rank < (cap - count[..., c])[..., None])
            lab = torch.where(acc, torch.full_like(lab, c), lab)
            count[..., c] += acc.sum(-1)
    return lab


def cosine_kmeans(keys: torch.Tensor, k: int, iters: int, seed: int, balanced: bool,
                  steps: list | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Cosine K-means of every segment: ``keys`` ``(H, nseg, N, D)``. Random initialisation
    (``k`` distinct keys of the segment, from a CPU generator: segment ``s`` gets the same
    draw whatever the number of segments), at most ``iters`` iterations, stopping when no
    label changes. Returns labels ``(H, nseg, N)`` and centroids ``(H, nseg, k, D)`` (the
    means of the normalised members; an empty cluster keeps its centroid). ``steps``: a
    list that receives ``(H, nseg)`` the assignment steps each segment needed on its own
    (the step whose labels equal the previous step's; ``iters`` when it never settled)."""
    h, nseg, n, _ = keys.shape
    x = nn.functional.normalize(keys.float(), dim=-1)
    g = torch.Generator().manual_seed(seed)
    init = torch.rand(nseg, h, n, generator=g).argsort(-1)[..., :k].permute(1, 0, 2)
    init = init.to(keys.device)
    cent = x.gather(2, init[..., None].expand(-1, -1, -1, x.shape[-1]))
    lab = None
    done = torch.full((h, nseg), max(1, iters), dtype=torch.long, device=keys.device)
    for it in range(max(1, iters)):
        sim = x @ cent.transpose(-1, -2)
        new = balanced_assign(sim, n // k) if balanced else sim.argmax(-1)
        onehot = nn.functional.one_hot(new, k).float()  # (H, nseg, N, k)
        cnt = onehot.sum(2)
        mean = onehot.transpose(-1, -2) @ x / cnt.clamp_min(1)[..., None]
        cent = torch.where(cnt[..., None] > 0, mean, cent)
        if lab is not None:
            same = (lab == new).all(-1)
            done = torch.where(same & (done > it + 1), torch.full_like(done, it + 1), done)
            if bool(same.all()):
                break
        lab = new
    if steps is not None:
        steps.append(done)
    return lab, cent


# --------------------------------------------------------------------------- blocks
@dataclass
class Blocks:
    """The block structure of one call's cache, per KV head (padded to ``nbk`` blocks).

    ``unit[h, b]``: a block is a candidate for the query at ``t`` when ``unit < t // usize``
    (page: its index; cluster: its segment). ``tokens[h, b, s]``: the position in slot
    ``s`` (-1 = padding); ``length``: real tokens. ``blk_of``/``off_of`` ``(H, S)``: the
    block and slot of every position (``nbk`` = none). ``row_of``: the storage row of every
    clustered position (contiguity statistics). ``meta``: page ``(H, nbk, 2, D)`` min/max,
    cluster ``(H, nbk, D)`` centroids (float)."""

    unit: torch.Tensor
    tokens: torch.Tensor
    length: torch.Tensor
    blk_of: torch.Tensor
    off_of: torch.Tensor
    row_of: torch.Tensor
    meta: torch.Tensor
    usize: int
    sink: torch.Tensor | None = None  # (H, nbk) bool: the A4 sink block (never a candidate)
    # packed clusters, cluster_meta "max": the centroids of the clusters each block overlaps
    multi: torch.Tensor | None = None  # (H, nbk, K, D)
    multi_mask: torch.Tensor | None = None  # (H, nbk, K) bool

    @property
    def nbk(self) -> int:
        return int(self.unit.shape[1])


def page_blocks(key: torch.Tensor, blk: int, sink: bool = False) -> Blocks:
    """``key`` ``(H, S, D)`` float; ``sink``: page 0 is the A4 sink block."""
    h, s, d = key.shape
    nb = -(-s // blk)
    dev = key.device
    pos = torch.arange(nb * blk, device=dev)
    tokens = torch.where(pos < s, pos, torch.full_like(pos, -1)).view(nb, blk)
    pad = nb * blk - s
    kp = nn.functional.pad(key.float(), (0, 0, 0, pad))
    valid = (pos < s).view(1, nb, blk, 1)
    kb = kp.view(h, nb, blk, d)
    mn = kb.masked_fill(~valid, math.inf).amin(2)
    mx = kb.masked_fill(~valid, -math.inf).amax(2)
    p = torch.arange(s, device=dev)
    return Blocks(unit=torch.arange(nb, device=dev).expand(h, nb).contiguous(),
                  tokens=tokens.expand(h, nb, blk).contiguous(),
                  length=(tokens >= 0).sum(-1).expand(h, nb).contiguous(),
                  blk_of=(p // blk).expand(h, s).contiguous(),
                  off_of=(p % blk).expand(h, s).contiguous(),
                  row_of=p.expand(h, s).contiguous(),
                  meta=torch.stack([mn, mx], 2), usize=blk,
                  sink=(torch.arange(nb, device=dev) == 0).expand(h, nb).contiguous() & sink)


def packed_blocks(key: torch.Tensor, lab: torch.Tensor, cent: torch.Tensor, *, segment: int,
                  blk: int, sink: bool, meta: str) -> Blocks:
    """Packed layout of clustered segments (``cluster_fit="packed"``): ``lab`` ``(H, nseg,
    segment)`` (-1 = the sink tokens of segment 0), ``cent`` ``(H, nseg, K, D)``. Tokens of a
    segment ordered by (label, position) and cut into 16-slot blocks; block ``b`` holds
    storage rows ``16 b .. 16 b + 15``."""
    h, s, d = key.shape
    dev = key.device
    nseg, k = lab.shape[1], cent.shape[2]
    per = segment // blk  # blocks per segment
    nbk = nseg * per
    ar = torch.arange(segment, device=dev)
    order = (lab * segment + ar).argsort(-1)  # (H, nseg, N): the sink (-1) first, in order
    tokens = (order + (torch.arange(nseg, device=dev) * segment)[None, :, None])
    tokens = tokens.reshape(h, nbk, blk)
    lab_s = lab.gather(-1, order).reshape(h, nseg, per, blk)
    x = nn.functional.normalize(key[:, :nseg * segment].float(), dim=-1)
    xs = x.gather(1, tokens.reshape(h, -1, 1).expand(-1, -1, d)).view(h, nseg, per, blk, d)
    onehot = nn.functional.one_hot(lab_s.clamp_min(0), k) * (lab_s >= 0)[..., None]
    count = onehot.sum(3)  # (H, nseg, per, K) slots of each cluster per block
    is_sink = (lab_s < 0).all(-1).reshape(h, nbk) if sink else torch.zeros(
        h, nbk, dtype=torch.bool, device=dev)
    multi = mask = None
    if meta == "block":
        m = xs.mean(3)
    elif meta == "owner":  # most slots; argmax returns the first maximum (lower label)
        own = count.argmax(-1)  # (H, nseg, per)
        m = cent.gather(2, own[..., None].expand(-1, -1, -1, d))
    elif meta == "max":
        m = torch.zeros(h, nseg, per, d, device=dev)
        multi = cent[:, :, None].expand(-1, -1, per, -1, -1).reshape(h, nbk, k, d)
        mask = (count > 0).reshape(h, nbk, k)
    else:
        raise ValueError(f"cluster_meta must be one of {_CMETA}, got {meta!r}")
    m = m.reshape(h, nbk, d).masked_fill(is_sink[..., None], 0.0)
    flat = tokens.reshape(h, -1)
    slot = torch.arange(nbk * blk, device=dev).expand(h, -1)
    blk_of = torch.full((h, s), nbk, dtype=torch.long, device=dev)
    off_of = torch.zeros(h, s, dtype=torch.long, device=dev)
    row_of = torch.zeros(h, s, dtype=torch.long, device=dev)
    blk_of.scatter_(1, flat, slot // blk)
    off_of.scatter_(1, flat, slot % blk)
    row_of.scatter_(1, flat, slot)
    return Blocks(unit=(torch.arange(nbk, device=dev) // per).expand(h, nbk).contiguous(),
                  tokens=tokens, length=torch.full((h, nbk), blk, device=dev),
                  blk_of=blk_of, off_of=off_of, row_of=row_of, meta=m, usize=segment,
                  sink=is_sink, multi=multi, multi_mask=mask)


def cluster_blocks(key: torch.Tensor, *, segment: int, k: int, iters: int, seed: int,
                   fit: str, blk: int, sink: bool = False, meta: str = "block",
                   steps: list | None = None) -> Blocks:
    """STARC's clustering of every complete segment of ``key`` ``(H, S, D)``, laid out as
    blocks (``fit``: free clusters, balanced clusters, or clusters split into blocks).
    ``sink`` (A4): tokens ``0 .. blk-1`` are an unclustered page block 0 and segment 0
    clusters only its other tokens. ``steps``: receives the K-means steps of every
    segment (``cosine_kmeans``)."""
    h, s, d = key.shape
    dev = key.device
    nseg = s // segment
    width = segment if fit == "free" else blk
    if nseg == 0:
        z = torch.zeros(h, 1, dtype=torch.long, device=dev)
        return Blocks(unit=z + NONE_UNIT, tokens=torch.full((h, 1, width), -1, device=dev),
                      length=z, blk_of=torch.ones(h, s, dtype=torch.long, device=dev),
                      off_of=torch.zeros(h, s, dtype=torch.long, device=dev),
                      row_of=torch.zeros(h, s, dtype=torch.long, device=dev),
                      meta=torch.zeros(h, 1, d, device=dev), usize=segment)
    seg_keys = key[:, :nseg * segment].reshape(h, nseg, segment, d)
    if sink:
        if fit == "balanced":
            raise ValueError("the sink block is defined for free and split clusters")
        # segment 0 without the sink tokens, then the other segments as usual
        lab0, cent0 = cosine_kmeans(seg_keys[:, :1, blk:], k, iters, seed, False, steps)
        lab = torch.full((h, nseg, segment), -1, dtype=torch.long, device=dev)
        lab[:, :1, blk:] = lab0
        cent = torch.zeros(h, nseg, k, d, device=dev)
        cent[:, :1] = cent0
        if nseg > 1:
            lab[:, 1:], cent[:, 1:] = cosine_kmeans(seg_keys[:, 1:], k, iters, seed + 1, False,
                                                    steps)
    else:
        lab, cent = cosine_kmeans(seg_keys, k, iters, seed, fit == "balanced", steps)
    if fit == "packed":
        return packed_blocks(key, lab, cent, segment=segment, blk=blk, sink=sink, meta=meta)
    lab_c = lab.cpu().numpy()
    units, toks, cents = [], [], []
    blk_of = np.full((h, s), -1, dtype=np.int64)
    off_of = np.zeros((h, s), dtype=np.int64)
    row_of = np.zeros((h, s), dtype=np.int64)
    for hh in range(h):
        u, t, c = [], [], []
        for sg in range(nseg):
            packed = 0
            if sink and sg == 0:  # the sink block: tokens 0 .. blk-1 in order
                piece = np.arange(blk)
                blk_of[hh, piece] = 0
                off_of[hh, piece] = piece
                row_of[hh, piece] = piece
                packed = blk
                u.append(0)
                t.append(np.concatenate([piece, np.full(width - blk, -1)]) if width > blk
                         else piece)
                c.append((-1, -1))
            for cl in range(k):
                mem = np.nonzero(lab_c[hh, sg] == cl)[0] + sg * segment
                if not len(mem):
                    continue
                pieces = [mem] if fit == "free" else [mem[i:i + blk]
                                                     for i in range(0, len(mem), blk)]
                for piece in pieces:
                    b = len(u)
                    slots = np.full(width, -1, dtype=np.int64)
                    slots[:len(piece)] = piece
                    blk_of[hh, piece] = b
                    off_of[hh, piece] = np.arange(len(piece))
                    row_of[hh, piece] = (sg * segment + packed + np.arange(len(piece))
                                         if fit == "free" else b * blk + np.arange(len(piece)))
                    packed += len(piece)
                    u.append(sg)
                    t.append(slots)
                    c.append((sg, cl))
        units.append(u)
        toks.append(t)
        cents.append(c)
    nbk = max(len(u) for u in units)
    unit = np.full((h, nbk), NONE_UNIT, dtype=np.int64)
    tokens = np.full((h, nbk, width), -1, dtype=np.int64)
    ci = np.zeros((h, nbk, 2), dtype=np.int64)
    for hh in range(h):
        n = len(units[hh])
        unit[hh, :n] = units[hh]
        tokens[hh, :n] = np.stack(toks[hh])
        ci[hh, :n] = cents[hh]
    blk_of = np.where(blk_of < 0, nbk, blk_of)
    is_sink = torch.from_numpy(ci[..., 0] < 0).to(dev)
    cit = torch.from_numpy(np.maximum(ci, 0)).to(dev)
    meta = cent[torch.arange(h, device=dev)[:, None], cit[..., 0], cit[..., 1]]
    meta = meta.masked_fill(is_sink[..., None], 0.0)  # the sink block has no centroid
    tok_t = torch.from_numpy(tokens).to(dev)
    return Blocks(unit=torch.from_numpy(unit).to(dev), tokens=tok_t,
                  length=(tok_t >= 0).sum(-1), blk_of=torch.from_numpy(blk_of).to(dev),
                  off_of=torch.from_numpy(off_of).to(dev),
                  row_of=torch.from_numpy(row_of).to(dev), meta=meta, usize=segment,
                  sink=is_sink)


# --------------------------------------------------------------------------- the policy
class BlockTopKAttention(AttentionPolicy):
    """Block-sparse attention: ``mode`` page (Quest bound per 16-token page), cluster
    (STARC: cosine K-means per 64-token segment, ``cluster_fit`` free/balanced/split) or
    token (exact top tokens, the selection upper bound); ``blocks`` = B blocks of 16 slots
    per query; ``gqa`` per_head (the A1 operator) or shared. ``backend`` float (with
    optional fake ``quant``), golden (the integer two-call operator), fake/sim/card (the
    same through a runtime session). Stats: blocks scored/selected, attended tokens,
    attention mass captured, KV bytes vs the dense unit, rows touched and runs, integer
    ranges and ties (integer paths)."""

    name = "block_topk_attention"
    summable_stats = ("kv_bytes_dense", "kv_bytes_read", "k_bytes_read", "v_bytes_read",
                      "meta_bytes_read", "blocks_read", "overfetch_bytes", "fetches",
                      "fetches_sparse", "kv_head_tokens", "dense_shared_bytes", "rows_total",
                      "rows_sparse", "frames", "checked_frames")
    #: worst cases per layer: the summary reports their maximum over layers (they size
    #: the unit: block capacity, candidate count, accumulator and score widths)
    max_stats = ("blocks_per_segment_max", "resident_blocks_max", "blocks_scored_max",
                 "block_score_absmax", "token_score_absmax", "acc_absmax", "acc_bound_max",
                 "weight_max")
    headline_stats = ("mass_captured", "transfer_ratio", "attended_tokens", "rows_touched")
    weight_stat = "kv_bytes_dense"
    #: the traffic and sizing an accuracy record of this policy carries (AGENTS.md item 4)
    record_stats = {
        "kv_bytes_per_token_kv_head": "bytes", "dense_bytes_per_token_kv_head": "bytes",
        "transfer_ratio": "ratio", "transfer_ratio_vs_shared_dense": "ratio",
        "k_bytes_per_fetch": "bytes", "v_bytes_per_fetch": "bytes",
        "meta_bytes_per_fetch": "bytes", "blocks_per_fetch": "count",
        "mass_captured": "fraction", "resident_blocks_max": "count",
        "blocks_scored_max": "count", "acc_absmax": "1", "acc_bound_max": "1",
        "checked_frames": "count",
    }

    def __init__(
        self,
        mode: str = "page",
        blocks: int = 16,
        block: int = 16,
        gqa: str = "per_head",
        cluster_fit: str = "balanced",
        segment: int = 64,
        clusters: int = 4,
        iters: int = 16,
        seed: int = 0,
        quant: dict[str, Any] | None = None,
        backend: str = "float",
        backend_options: dict[str, Any] | None = None,
        check_rows: int = 2,
        q_chunk: int = 256,
        shared_q_scale: str = "frame",
        sink_block: bool = False,
        row_bytes: int = 1024,
        capture: dict[str, Any] | None = None,
        sink: int = 0,
        cluster_meta: str = "block",
    ) -> None:
        if mode not in _MODES:
            raise ValueError(f"mode must be one of {_MODES}, got {mode!r}")
        if cluster_fit not in _FITS:
            raise ValueError(f"cluster_fit must be one of {_FITS}, got {cluster_fit!r}")
        if gqa not in _GQA:
            raise ValueError(f"gqa must be one of {_GQA}, got {gqa!r}")
        if backend not in _BACKENDS:
            raise ValueError(f"backend must be one of {_BACKENDS}, got {backend!r}")
        if sink_block and (mode == "token" or (mode == "cluster"
                                                and cluster_fit == "balanced")):
            raise ValueError("sink_block (A4) applies to page mode and free or split clusters")
        if shared_q_scale not in ("query", "frame"):
            raise ValueError("shared_q_scale must be 'query' or 'frame'")
        if sink < 0 or (sink and backend != "float"):
            raise ValueError("sink (always attend the first tokens) is a float-path "
                             "measurement: the A1 operator has no extra dense range")
        if blocks < 1 or block < 1 or q_chunk < 1 or check_rows < 0:
            raise ValueError("blocks, block, q_chunk must be positive, check_rows >= 0")
        if cluster_meta not in _CMETA:
            raise ValueError(f"cluster_meta must be one of {_CMETA}, got {cluster_meta!r}")
        packed = mode == "cluster" and cluster_fit == "packed"
        if cluster_meta != "block" and not packed:
            raise ValueError("cluster_meta applies to cluster_fit 'packed'")
        if packed and segment % block:
            raise ValueError("packed clusters need segment to be a multiple of block")
        if packed and cluster_meta == "max" and (backend != "float" or quant):
            raise ValueError("cluster_meta 'max' (the best of several centroids per block) is "
                             "a float-path measurement: the operator has one vector per block")
        if segment % clusters or (cluster_fit == "balanced" and segment // clusters != block):
            raise ValueError("balanced clusters need segment == clusters * block")
        quant = dict(quant or {})
        bad = set(quant) - {*_QKEYS, "k_scale", "q_meta_bits"}
        if bad:
            raise ValueError(f"quant: unknown keys {sorted(bad)} "
                             f"(known: {_QKEYS}, k_scale, q_meta_bits)")
        qmb = quant.get("q_meta_bits")
        if qmb is not None and (not quant.get("q") or not 2 <= int(qmb) <= 24):
            raise ValueError("quant.q_meta_bits (the selection query's width) needs q: true "
                             "and 2..24 bits")
        if quant.get("k_scale", "channel") not in ("channel", "token"):
            raise ValueError("quant.k_scale must be 'channel' or 'token'")
        integer = backend != "float"
        if integer:
            if mode == "token" or (mode == "cluster" and cluster_fit == "free"):
                raise ValueError("the integer operator has 16-slot blocks: mode page, or "
                                 "cluster with cluster_fit balanced or split")
            if block != ba.BLK:
                raise ValueError("the integer operator (A1) has blocks of 16 slots")
            if quant:
                raise ValueError("quant applies to backend float; the integer paths "
                                 "quantize every operand as A1 states")
        if backend in ("sim", "card") and not (backend_options or {}).get("units"):
            raise ValueError("backend sim/card needs backend_options.units = "
                             "{'select': <unit>, 'gather': <unit>}")
        super().__init__(mode=mode, blocks=blocks, block=block, gqa=gqa,
                         cluster_fit=cluster_fit, segment=segment, clusters=clusters,
                         iters=iters, seed=seed, quant=quant or None, backend=backend,
                         backend_options=backend_options or None, check_rows=check_rows,
                         q_chunk=q_chunk, row_bytes=row_bytes, capture=capture,
                         **({"sink": sink} if sink else {}),
                         **({"shared_q_scale": shared_q_scale}
                            if shared_q_scale != "frame" else {}),
                         **({"sink_block": True} if sink_block else {}),
                         **({"cluster_meta": cluster_meta} if packed else {}))
        self.mode, self.B, self.blk, self.gqa = mode, blocks, block, gqa
        self.fit, self.segment, self.k, self.iters, self.seed = (cluster_fit, segment,
                                                                 clusters, iters, seed)
        self.quant = {q: bool(quant.get(q, False)) for q in _QKEYS}
        self.k_scale = quant.get("k_scale", "channel")
        self.q_meta_bits = quant.get("q_meta_bits")
        self.backend, self.backend_options = backend, dict(backend_options or {})
        self.check_rows, self.q_chunk, self.row_bytes = check_rows, q_chunk, row_bytes
        self.capture = dict(capture) if capture else None
        self.sink = sink
        self.shared_q_scale = shared_q_scale
        self.sink_block = bool(sink_block)
        self.cluster_meta = cluster_meta
        self._captured = False
        self._ops: dict[str, Any] = {}
        self._rng = np.random.default_rng(seed)
        self._s: dict[str, Any] = {}
        self._g: dict[str, torch.Tensor] = {}
        self._host: dict[str, Any] = {}
        self._calls = 0
        self._kv_len = RunningMean()
        self.layer = 0
        self._gf = 1  # queries per frame of the integer operator (A2: G)
        self._dim = ba.D  # channels per head (the operator's D), set by the first call

    # ------------------------------------------------------------------ setup
    def prepare(self, module: nn.Module) -> None:
        self.layer = int(getattr(module, "layer_idx", 0) or 0)

    def restore(self, module: nn.Module) -> None:
        for op in self._ops.values():
            op.close()
        self._ops.clear()

    def _blocks(self, key: torch.Tensor, steps: list | None = None) -> Blocks:
        if self.mode == "cluster":
            return cluster_blocks(key, segment=self.segment, k=self.k, iters=self.iters,
                                  seed=self.seed + 1009 * self.layer, fit=self.fit,
                                  blk=self.blk, sink=self.sink_block, meta=self.cluster_meta,
                                  steps=steps)
        return page_blocks(key, self.blk, sink=self.sink_block)

    # ------------------------------------------------------------------ core
    def attention(self, module, query, key, value, attention_mask, *, scaling, dropout=0.0,
                  **kw):
        bsz, heads, q_len, dim = query.shape
        kv_heads, kv_len = key.shape[1], key.shape[2]
        self._calls += 1
        self._dim = dim
        self._kv_len.update(float(kv_len))
        if bsz != 1:
            raise ValueError("block_topk_attention evaluates batch size 1 (positions are "
                             "block-aligned from the start of the cache)")
        first = kv_len - q_len
        groups = heads // kv_heads
        neg = torch.finfo(query.dtype).min
        allowed = None if attention_mask is None else attention_mask[0, 0] > neg / 2
        blocks = None if self.mode == "token" else self._blocks(key[0])
        if blocks is not None:  # resident block counts (they size the unit's block capacity)
            nseg = kv_len // self.segment if self.mode == "cluster" else 0
            real = (blocks.unit < NONE_UNIT).sum(1).double()  # clustered blocks per KV head
            if self.mode == "cluster" and nseg:
                self._mean("blocks_per_segment", real / nseg)
                per_seg = torch.zeros(blocks.unit.shape[0], nseg + 1, device=key.device)
                per_seg.scatter_add_(1, blocks.unit.clamp_max(nseg), torch.ones_like(
                    blocks.unit, dtype=per_seg.dtype))
                self._max("blocks_per_segment_max", per_seg[:, :nseg].max())
            # resident blocks of the whole cache: clustered blocks + the current segment's
            # pages (cluster), or the pages (page)
            # pages of ``block`` slots (the operator's 16 only when block = 16)
            tail = -(-(kv_len - nseg * self.segment) // self.blk) if self.mode == "cluster" else 0
            self._max("resident_blocks_max", real.max() + tail)
            self._mean("resident_blocks", real + tail)
        if self.backend != "float":
            return self._integer(module, query, key, value, allowed, scaling, blocks)
        outs = []
        for lo in range(0, q_len, self.q_chunk):
            hi = min(lo + self.q_chunk, q_len)
            outs.append(self._float_chunk(module, query[:, :, lo:hi], key, value,
                                          None if allowed is None else allowed[lo:hi],
                                          scaling, dropout, first + lo, groups, blocks))
        out = torch.cat(outs, dim=2)
        return out.transpose(1, 2).contiguous(), None

    # ------------------------------------------------------------------ selection
    def _select(self, qf: torch.Tensor, kf: torch.Tensor, pos: torch.Tensor,
                blocks: Blocks | None, groups: int, meta: torch.Tensor | None,
                p_dense: torch.Tensor) -> dict[str, torch.Tensor]:
        """Token masks of the selection for one chunk. ``qf`` ``(H, L, D)`` float32 (the
        query as the selector sees it), ``kf`` ``(KVH, S, D)``, ``pos`` ``(L,)``.
        Returns ``sel`` ``(X, L, S)`` (X = H, or KVH when shared), ``dense`` ``(L, S)``,
        ``n_cand`` ``(L,)`` and per-row block counts."""
        h, lq, d = qf.shape
        kvh, s = kf.shape[0], kf.shape[1]
        shared = self.gqa == "shared" and groups > 1
        x = kvh if shared else h
        j = torch.arange(s, device=qf.device)
        if self.mode == "token":
            dstart = (pos // self.blk) * self.blk
            cand = j[None] < dstart[:, None]  # (L, S)
            if shared:
                sc = p_dense.view(kvh, groups, lq, s).sum(1)
            else:
                sc = (qf @ repeat_kv(kf[None], groups)[0].transpose(1, 2))
            sc = sc.masked_fill(~cand[None], -math.inf)
            t_budget = self.B * self.blk
            kk = min(t_budget, s)
            top = sc.topk(kk, dim=-1).indices
            sel = torch.zeros(x, lq, s, dtype=torch.bool, device=qf.device)
            sel.scatter_(-1, top, True)
            sel &= cand[None]
            n_cand = cand.sum(-1).float() / self.blk  # candidate tokens, in blocks
            dense = (j[None] >= dstart[:, None]) & (j[None] <= pos[:, None])
            return {"sel": sel, "dense": dense, "n_cand": n_cand, "x": x, "shared": shared,
                    "n_sel_blocks": sel.sum(-1).float() / self.blk}
        assert blocks is not None and meta is not None
        nbk = blocks.nbk
        if self.mode == "page":
            mn, mx = meta[:, :, 0], meta[:, :, 1]  # (KVH, nbk, D)
            mx_h, mn_h = (repeat_kv(m[None], groups)[0] for m in (mx, mn))
            score = (qf.clamp_min(0) @ mx_h.transpose(1, 2)
                     + qf.clamp_max(0) @ mn_h.transpose(1, 2))
        elif blocks.multi is not None:  # packed, "max": the best overlapping cluster
            mm = repeat_kv(blocks.multi.reshape(kvh, nbk * self.k, d)[None], groups)[0]
            sc = (qf @ mm.transpose(1, 2)).view(h, lq, nbk, self.k)
            if shared:  # a cluster's score is summed over the frame's queries first
                sc = sc.view(kvh, groups, lq, nbk, self.k).sum(1)
            msk = blocks.multi_mask if shared else repeat_kv(
                blocks.multi_mask[None].float(), groups)[0].bool()
            score = sc.masked_fill(~msk[:, None], -math.inf).amax(-1)
            score = torch.where(torch.isfinite(score), score, torch.zeros_like(score))
        else:
            score = qf @ repeat_kv(meta[None], groups)[0].transpose(1, 2)  # (H, L, nbk)
        if shared and blocks.multi is None:
            score = score.view(kvh, groups, lq, nbk).sum(1)
        sel_unit = pos // blocks.usize  # (L,)
        unit = blocks.unit if not shared else blocks.unit
        unit_x = unit if shared or x == kvh else repeat_kv(unit[None, :, None], groups)[0, :, 0]
        cand = unit_x[:, None, :] < sel_unit[None, :, None]  # (X, L, nbk)
        ln = blocks.length if x == kvh else repeat_kv(blocks.length[None, :, None],
                                                      groups)[0, :, 0]
        cand &= (ln > 0)[:, None, :]
        if blocks.sink is not None and self.sink_block:
            snk = (blocks.sink if x == kvh
                   else repeat_kv(blocks.sink[None, :, None], groups)[0, :, 0])
            cand &= ~snk[:, None, :]
        masked = score.masked_fill(~cand, -math.inf)
        order = masked.sort(dim=-1, descending=True, stable=True).indices
        n_cand = cand.sum(-1)  # (X, L)
        if self.mode == "cluster" and self.fit == "free":
            lsort = (ln[:, None, :].expand_as(masked).gather(-1, order)
                     * cand.gather(-1, order))
            before = torch.cumsum(lsort, -1) - lsort
            take_s = (self.B * self.blk - before).clamp(min=0)
            take_s = torch.minimum(take_s, lsort)
            take = torch.zeros_like(lsort).scatter_(-1, order, take_s)
            nsel = (take > 0).sum(-1).float()
        else:
            rank = torch.empty_like(order).scatter_(
                -1, order, torch.arange(nbk, device=qf.device).expand_as(order).contiguous())
            take = (cand & (rank < self.B)).long() * self.blk
            nsel = (take > 0).sum(-1).float()
        take = nn.functional.pad(take, (0, 1))  # the "no block" column
        bo = blocks.blk_of if x == kvh else repeat_kv(blocks.blk_of[None, :, :, None],
                                                      groups)[0, :, :, 0]
        oo = blocks.off_of if x == kvh else repeat_kv(blocks.off_of[None, :, :, None],
                                                      groups)[0, :, :, 0]
        tk = take.gather(-1, bo[:, None, :].expand(x, lq, s))
        sel = tk > oo[:, None, :]
        dstart = (pos // blocks.usize) * blocks.usize
        dense = (j[None] >= dstart[:, None]) & (j[None] <= pos[:, None])
        if self.sink_block:  # A4: the sink block (tokens 0..15) once it is complete
            dense |= (j[None] < self.blk) & (pos[:, None] // blocks.usize >= 1)
        return {"sel": sel, "dense": dense, "n_cand": n_cand, "x": x, "shared": shared,
                "n_sel_blocks": nsel, "score": masked, "cand": cand}

    # ------------------------------------------------------------------ float path
    def _quantized(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                   groups: int) -> dict[str, Any]:
        """Fake-quantized operands (float32): q as the selector and scorer see it, keys,
        values, value scales and key channel scales."""
        qf, kf, vf = query[0].float(), key[0].float(), value[0].float()
        out: dict[str, Any] = {"q": qf, "k": kf, "v": vf, "sv": None, "vint": vf, "sk": None}
        qz = self.quant
        if qz["k"] or qz["q"] or qz["meta"]:
            _, sk = fake_quant(kf, dim=1, qmax=ba.QMAX)  # (KVH, 1, D) per channel
            out["sk"] = sk
        if qz["k"]:
            if self.k_scale == "channel":
                ki, sk = fake_quant(kf, dim=1, qmax=ba.QMAX)
            else:
                ki, sk = fake_quant(kf, dim=2, qmax=ba.QMAX)
            out["k"] = ki * sk
        if qz["q"]:
            fold = qz["k"] and self.k_scale == "channel"
            skh = repeat_kv(out["sk"][None], groups)[0] if fold else 1.0  # (H, 1, D)
            qh, sq = self._fq_query(qf * skh, groups, ba.QMAX)
            out["q"] = qh / skh
            qm = (1 << (int(self.q_meta_bits) - 1)) - 1 if self.q_meta_bits else ba.QMAX
            qs, sqs = (qh, sq) if qm == ba.QMAX else self._fq_query(qf * skh, groups, qm)
            # the selector sees what the operator sums: with per-query scales in a shared
            # frame, the integer block scores of the G queries (each real score / its scale)
            per_query = self.gqa == "shared" and groups > 1 and self.shared_q_scale == "query"
            out["q_sel"] = (qs / sqs if per_query else qs) / skh
        if qz["v"]:
            vi, sv = fake_quant(vf, dim=2, qmax=ba.QMAX)  # per token
            out["v"], out["vint"], out["sv"] = vi * sv, vi, sv
        return out

    def _fq_query(self, q: torch.Tensor, groups: int, qmax: int
                  ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-vector query quantization: one scale per query, or in a shared frame (the G
        queries of a KV head at one position) one scale for the frame
        (``shared_q_scale="frame"``, the default: the frame's integer block-score sum is then
        the sum of the real scores; ``"query"`` measured worse: 12.42 against 11.66 on
        TinyLlama document 1, page B=16). Returns the dequantized query and its scale."""
        if self.gqa == "shared" and groups > 1 and self.shared_q_scale == "frame":
            h, lq, d = q.shape
            qg = q.view(h // groups, groups, lq, d)
            qi, sq = fake_quant(qg, dim=(1, 3), qmax=qmax)
            return (qi * sq).view(h, lq, d), sq.expand(-1, groups, -1, -1).reshape(h, lq, 1)
        qi, sq = fake_quant(q, dim=2, qmax=qmax)
        return qi * sq, sq

    def _meta(self, blocks: Blocks, kq: torch.Tensor, sk: torch.Tensor | None) -> torch.Tensor:
        """Block metadata as the selector sees it (``kq``: the keys after quantization)."""
        if self.mode == "page":
            if self.quant["meta"] and not self.quant["k"] and sk is not None:
                kq = torch.round(kq / sk).clamp(-ba.QMAX, ba.QMAX) * sk
            return page_blocks(kq, self.blk).meta if kq is not None else blocks.meta
        meta = blocks.meta
        if self.quant["meta"] and sk is not None:
            mi, sm = fake_quant(meta / sk, dim=(1, 2), qmax=ba.QMAX)
            meta = mi * sm * sk
        return meta

    def _float_chunk(self, module, q, key, value, allowed, scaling, dropout, first, groups,
                     blocks):
        h, lq, s = q.shape[1], q.shape[2], key.shape[2]
        dev = q.device
        pos = first + torch.arange(lq, device=dev)
        j = torch.arange(s, device=dev)
        causal = j[None] <= pos[:, None]
        if allowed is not None:
            causal = causal & allowed
        krep = repeat_kv(key, groups)
        exact = (q[0].float() @ krep[0].float().transpose(1, 2)) * scaling
        p_dense = torch.softmax(exact.masked_fill(~causal[None], -math.inf), -1)
        fq = any(self.quant.values())
        if fq:
            Z = self._quantized(q, key, value, groups)  # noqa: N806
            meta = (None if blocks is None else
                    self._meta(blocks, Z["k"] if self.quant["k"] else key[0].float(), Z["sk"]))
            qsel, ksel = Z.get("q_sel", Z["q"]), Z["k"]
        else:
            Z = None  # noqa: N806
            meta = None if blocks is None else blocks.meta
            qsel, ksel = q[0].float(), key[0].float()
        r = self._select(qsel, ksel, pos, blocks, groups, meta, p_dense)
        sel = r["sel"]
        sel_h = (sel[:, None].expand(-1, groups, -1, -1).reshape(h, lq, s) if r["shared"]
                 else sel)
        att = (sel_h | r["dense"][None]) & causal[None]
        if self.sink:  # the first tokens always attended (StreamingLLM's sink; not STARC)
            att |= (j < self.sink)[None, None, :] & causal[None]
        if not fq:
            scores = torch.matmul(q, krep.transpose(2, 3)) * scaling
            scores = scores.masked_fill(~att[None], torch.finfo(q.dtype).min)
            w = nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
            w = nn.functional.dropout(w, p=dropout, training=module.training)
            out = torch.matmul(w, repeat_kv(value, groups))
        else:
            kz = repeat_kv(Z["k"][None], groups)[0]
            lg = (Z["q"] @ kz.transpose(1, 2)) * scaling
            p = torch.softmax(lg.masked_fill(~att, -math.inf), -1)
            vint = repeat_kv(Z["vint"][None], groups)[0]
            a = p
            if Z["sv"] is not None:
                a = p * repeat_kv(Z["sv"][None], groups)[0].transpose(1, 2)
            if self.quant["w"]:
                ai, sw = fake_quant(a, dim=2, qmax=QW)
                a = ai * sw
            v_use = vint if Z["sv"] is not None else repeat_kv(value, groups)[0].float()
            out = (a @ v_use)[None].to(q.dtype)
        n_cand = r["n_cand"]
        if n_cand.dim() == 1:
            n_cand = n_cand[None].expand(r["x"], -1)
        if self.mode == "cluster":
            row_of = blocks.row_of
        else:
            row_of = torch.arange(s, device=dev)[None].expand(key.shape[1], s)
        if not r["shared"]:
            row_of = repeat_kv(row_of[None, :, :, None], groups)[0, :, :, 0]
        self._account(sel, n_cand.float(), r["n_sel_blocks"], att, causal, p_dense, pos,
                      row_of, r["shared"], groups)
        return out

    # ------------------------------------------------------------------ accounting
    # Statistics accumulate as device tensors (no host sync per call): totals in
    # ``_g[key]``, means as ``_g["sum:" + key]`` over ``_g["n:" + key]``, maxima in
    # ``_g["max:" + key]``; ``stats()`` reads them once.
    def _add(self, key: str, value: torch.Tensor | float) -> None:
        if not isinstance(value, torch.Tensor):  # host numbers stay on the host
            self._s[key] = self._s.get(key, 0) + value
            return
        v = value.double()
        self._g[key] = v if key not in self._g else self._g[key] + v

    def _mean(self, key: str, values: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        if mask is None:
            self._add("sum:" + key, values.double().sum())
            self._add("n:" + key, float(values.numel()))
        else:
            self._add("sum:" + key, (values.double() * mask).sum())
            self._add("n:" + key, mask.double().sum())

    def _max(self, key: str, value: torch.Tensor) -> None:
        v = value.double()
        k = "max:" + key
        self._g[k] = v if k not in self._g else torch.maximum(self._g[k], v)

    def _account(self, sel, n_cand, nsel, att, causal, p_dense, pos, row_of, shared,
                 groups, b_row: torch.Tensor | None = None,
                 dstart: torch.Tensor | None = None) -> None:
        """Record one chunk. ``sel`` ``(X, L, S)``: tokens selected (not the dense ones) per
        fetch head (X = query heads, or KV heads when shared); ``n_cand``, ``nsel``
        ``(X, L)`` in blocks; ``att`` ``(H, L, S)``: tokens attended; ``p_dense``: the
        dense softmax of the float scores; ``row_of`` ``(X, S)``: storage row per position.
        A subclass with a budget per row passes it as ``b_row`` ``(X, L)`` (the default:
        ``B``) and an always-read range that starts before the current unit as ``dstart``
        ``(L,)``."""
        h, lq, s = att.shape
        x = sel.shape[0]
        dev = att.device
        dim = self._dim
        blk = self.blk
        sparse = n_cand > (self.B if b_row is None else b_row)  # (X, L)
        sp_h = (sparse[:, None].expand(-1, groups, -1).reshape(h, lq) if shared else sparse)
        mass = (p_dense * att).sum(-1)  # (H, L)
        self._add("rows_total", h * lq)
        self._add("rows_sparse", sp_h.sum())
        self._mean("mass_captured_all", mass)
        rt = max(1, self.row_bytes // dim)  # keys per memory row (int8 keys of D bytes)

        def touched_units(per: int) -> torch.Tensor:
            # storage units of ``per`` slots holding a selected token; a static bound on
            # storage rows (no host sync): split clusters use at most clusters + segment //
            # block - 1 blocks per segment, under twice the page count
            nu = -(-s // per) * (2 if self.mode == "cluster" else 1) + 8
            u = torch.zeros(x, lq, nu + 1, dtype=torch.int32, device=dev)
            u.scatter_add_(-1, (row_of // per).clamp_max(nu)[:, None, :].expand(-1, lq, -1),
                           sel.to(torch.int32))
            return u[..., :nu] > 0

        touched = touched_units(rt)  # memory rows (row_bytes): contiguity statistics
        nt = touched.sum(-1).double()
        # 16-slot storage blocks holding a selected token: what the operator reads (for D =
        # 64 and 1 KiB rows the same count as the rows; pages and split clusters: exactly
        # the selected blocks; free clusters and tokens: the blocks their tokens fall in)
        nb_sel = (touched if rt == blk else touched_units(blk)).sum(-1).double()
        usize = self.segment if self.mode == "cluster" else blk  # the selection's unit
        if dstart is None:
            dstart = (pos // usize) * usize
        n_dense_blk = (-(-(pos + 1 - dstart) // blk)).double()  # (L,) the newest blocks
        n_sink_blk = ((pos >= usize).double() if self.sink_block
                      else torch.zeros_like(n_dense_blk))
        mw = 2 * dim if self.mode == "page" else dim if self.mode == "cluster" else 0
        slot_b = blk * dim  # bytes of one block of keys (and of values)
        # per query and fetch head: the selected, dense and sink blocks, keys and values,
        # plus one metadata entry per candidate block; dense unit: every block, no metadata
        blocks_rd = nb_sel + (n_dense_blk + n_sink_blk)[None]
        meta_b = n_cand.double() * mw
        if self.sink:  # one more dense range (counted in full; may overlap the selection)
            blocks_rd = blocks_rd + -(-self.sink // blk)
        dense_blk = (-(-(pos + 1) // blk)).double()[None].expand_as(nt)
        blocks_rd = torch.where(sparse, blocks_rd, dense_blk)
        meta_b = torch.where(sparse, meta_b, torch.zeros_like(meta_b))
        kv_b = blocks_rd * slot_b  # keys (and the same again for values)
        read = 2 * kv_b + meta_b
        dense_b = dense_blk * slot_b * 2
        per_kv = 1 if shared else groups  # fetch heads per KV head
        # traffic by operand (summed over fetch heads and queries): keys, values, metadata,
        # blocks; over-fetch = K+V bytes of fetched slots holding no visible token (split
        # padding and truncated free clusters in the selection, future slots of the newest
        # block); the GQA-shared dense baseline reads every block once per KV head
        real = sel.sum(-1).double()
        visible = (pos + 1).double()[None].expand_as(nt)
        real_rd = torch.where(sparse, real + (pos + 1 - dstart).double()[None]
                              + n_sink_blk[None] * blk + (self.sink if self.sink else 0),
                              visible)
        over_sel = torch.where(sparse, nb_sel * blk - real, torch.zeros_like(real))
        self._add("k_bytes_read", kv_b.sum())
        self._add("v_bytes_read", kv_b.sum())
        self._add("meta_bytes_read", meta_b.sum())
        self._add("blocks_read", blocks_rd.sum())
        self._add("overfetch_bytes", ((blocks_rd * blk - real_rd).clamp_min(0)
                                      * dim * 2).sum())
        self._add("overfetch_sel_bytes", (over_sel * dim * 2).sum())
        self._add("fetches", float(x * lq))
        self._add("fetches_sparse", sparse.double().sum())
        self._add("k_bytes_read_sparse", (kv_b * sparse).sum())
        self._add("meta_bytes_read_sparse", (meta_b * sparse).sum())
        self._add("blocks_read_sparse", (blocks_rd * sparse).sum())
        self._add("overfetch_sel_bytes_sparse", (over_sel * dim * 2 * sparse).sum())
        self._s["fetch_heads_per_kv_head"] = per_kv
        self._s["query_heads_per_kv_head"] = groups
        self._s["head_dim"] = dim
        self._add("kv_bytes_read", read.sum())
        self._add("kv_bytes_dense", dense_b.sum())
        self._add("kv_head_tokens", lq * x // per_kv)
        self._add("dense_shared_bytes", dense_b.sum() / per_kv)
        sph = sp_h.double()
        spx = sparse.double()
        self._mean("mass_captured", mass, sph)
        # position 0 (the attention sink of most decoders): attended, and its dense mass
        self._mean("sink_attended", att[..., 0], sph)
        self._mean("sink_mass", p_dense[..., 0], sph)
        self._mean("attended_tokens", att.sum(-1), sph)
        self._mean("visible_tokens", causal.sum(-1)[None].expand(h, -1), sph)
        self._mean("blocks_scored", n_cand, spx)
        self._max("blocks_scored_max", n_cand.max())
        self._mean("blocks_selected", nsel, spx)
        runs = (touched[..., 1:] & ~touched[..., :-1]).sum(-1) + touched[..., 0]
        self._mean("rows_touched", nt, spx)
        self._mean("row_runs", runs, spx)
        self._mean("selected_tokens", real, spx)
        self._mean("slot_fill", real / (nt * rt).clamp_min(1), spx)
        self._add("kv_bytes_read_sparse", (read * spx).sum())
        self._add("kv_bytes_dense_sparse", (dense_b * spx).sum())

    # ------------------------------------------------------------------ integer path
    def _op(self, which: str) -> Any:
        if which not in self._ops:
            from torch_model_injector.opbackend import Operator

            name = ("select_and_score" if which == "select" else "weighted_gather")
            unit = (self.backend_options.get("units", {}).get(which)
                    or f"tmi_studies.units.block_attention:{name}")
            opts = {k: v for k, v in self.backend_options.items() if k != "units"}
            self._ops[which] = Operator(self.backend if self.backend != "golden" else "fake",
                                        unit, self._params(), opts)
        return self._ops[which]

    def _params(self) -> dict[str, int]:
        p = {"B": self.B, "MODE": ba.MODES[self.mode], "SINK_MAX": 1}
        if self._gf > 1:
            p["G"] = self._gf
        if self._dim != ba.D:  # 128-wide heads (Llama-3.2-3B): 4 query beats, 2 KiB blocks
            p["D"] = self._dim
        return p

    def _call(self, which: str, stream: torch.Tensor, residents: list[torch.Tensor],
              detail: bool = False) -> Any:
        p = self._params()
        if self.backend == "golden":
            if which == "select":
                return ba.select_and_score_torch(stream, *residents, detail=detail, **p)
            return ba.weighted_gather_torch(stream, *residents, **p)
        op = self._op(which)
        handles = [op.to(r.cpu().numpy()) for r in residents]
        try:
            y = op(stream.cpu().numpy(), *handles).to(stream.device)
        finally:
            for t in handles:
                t.free()
        if detail:  # statistics come from the in-process fast path on the same operands
            _, det = ba.select_and_score_torch(stream, *residents, detail=True, **p)
            return y, det
        return y

    def _check(self, which: str, stream: torch.Tensor, residents: list[torch.Tensor],
               got: torch.Tensor) -> None:
        if not self.check_rows or stream.shape[0] == 0:
            return
        idx = np.sort(self._rng.choice(stream.shape[0], min(self.check_rows, stream.shape[0]),
                                       replace=False))
        xs = stream[torch.from_numpy(idx).to(stream.device)].cpu().numpy()
        key = tuple(id(r) for r in residents)
        if self._host.get("key") != key:  # residents are shared by the chunks of a group
            self._host = {"key": key, "arrays": [r.cpu().numpy() for r in residents],
                          "keep": residents}
        res = self._host["arrays"]
        fn = ba.select_and_score if which == "select" else ba.weighted_gather
        ref = fn(xs, *res, **self._params())
        g = got[torch.from_numpy(idx).to(got.device)].cpu().numpy()
        if not np.array_equal(ref, g):
            bad = np.argwhere(ref != g)[0]
            raise RuntimeError(
                f"block_topk_attention layer {self.layer}: {which} ({self.backend}) disagrees "
                f"with the NumPy golden model at frame {int(idx[bad[0]])}, word {int(bad[1])}: "
                f"{int(g[tuple(bad)])} != {int(ref[tuple(bad)])}")
        self._s["checked_frames"] = self._s.get("checked_frames", 0) + len(idx)

    def _integer(self, module, query, key, value, allowed, scaling, blocks: Blocks):
        """The two-call integer operator, per KV head (and, for clusters, per segment: the
        cache layout a decode step at that position sees)."""
        _, heads, q_len, dim = query.shape
        kvh, s = key.shape[1], key.shape[2]
        groups = heads // kvh
        dev = query.device
        first = s - q_len
        pos_all = first + torch.arange(q_len, device=dev)
        out = torch.zeros(heads, q_len, dim, dtype=torch.float32, device=dev)
        kf, vf, qf = key[0].float(), value[0].float(), query[0].float()
        ki, sk = fake_quant(kf, dim=1, qmax=ba.QMAX)  # (KVH, S, D), (KVH, 1, D)
        vi, sv = fake_quant(vf, dim=2, qmax=ba.QMAX)  # per token
        ki, vi = ki.to(torch.int8), vi.to(torch.int8)
        mode = ba.MODES[self.mode]
        cap = self.capture is not None and not self._captured and (
            self.layer in self.capture.get("layers", [self.layer]))
        captured: dict[str, Any] = {}
        shared = self.gqa == "shared" and groups > 1
        self._gf = groups if shared else 1
        for g in range(kvh):
            qg = qf[g * groups:(g + 1) * groups] * sk[g]  # fold key scales: (G, L, D)
            # one scale per query (per-head frames) or per frame of G queries (shared)
            frame = shared and self.shared_q_scale == "frame"
            qi, sq = fake_quant(qg, dim=(0, 2) if frame else 2, qmax=ba.QMAX)
            sq = sq.expand(groups, -1, -1)
            qi = qi.to(torch.int8)
            e_n = ba.select_and_score_params(**self._params())["E"]
            # frames per call: bounded so the fast path's (frames, E, 16, 64) float64 gather
            # stays near 512 MB (a shared frame has G queries but one gather)
            rows_per = max(1, (1 << 26) // (e_n * ba.BLK * dim) // (1 if shared else groups))
            for base in self._groups(blocks, g, pos_all, s):
                stored = self._storage(base, g, ki, vi, blocks, sk, mode)
                for lo in range(0, len(base["rows"]), rows_per):
                    grp = {**base, "rows": base["rows"][lo:lo + rows_per]}
                    captured = self._group_call(grp, g, groups, qi, sq, sv, pos_all, allowed,
                                                scaling, stored, out, blocks, qf, kf, cap,
                                                captured, sk)
        if cap:
            self._captured = True
        return out[None].transpose(1, 2).to(query.dtype).contiguous(), None

    def _group_call(self, grp, g, groups, qi, sq, sv, pos_all, allowed, scaling, stored,
                    out, blocks, qf, kf, cap, captured, sk) -> dict[str, Any]:
        """Both calls for one chunk of a frame group, the host softmax between them; the
        dequantized result is written into ``out``. Returns the capture state. Frames are
        one query head each (``G = 1``) or the ``G`` query heads of the KV head (shared)."""
        keys_st, vals_st, meta_st, pos_tab = stored
        dim = qi.shape[-1]
        dev = qi.device
        rows = grp["rows"]
        pos = pos_all[rows]
        lg_ = len(pos)
        gf = self._gf
        if gf > 1:  # frame = one position, G queries
            f = lg_
            qfr = qi[:, rows].permute(1, 0, 2).reshape(f, gf * dim)
            pos_f, rows_f = pos, rows[:, None].expand(f, gf)
            heads = torch.arange(gf, device=dev)[None].expand(f, gf)
            sq_f = sq[:, rows, 0].T
        else:  # frame = one query head at one position (head-major)
            f = groups * lg_
            qfr = qi[:, rows].reshape(f, dim)
            pos_f, rows_f = pos.repeat(groups), rows.repeat(groups)[:, None]
            heads = torch.arange(groups, device=dev).repeat_interleave(lg_)[:, None]
            sq_f = sq[:, rows, 0].reshape(f, 1)
        ncand = grp["n_cand"](pos)
        ndense = grp["n_dense"](pos)
        nsink = grp["n_sink"](pos)
        rep_f = 1 if gf > 1 else groups
        x1 = self._pack_q(qfr, ncand.repeat(rep_f), ndense.repeat(rep_f), nsink.repeat(rep_f))
        out1, det = self._call("select", x1, [meta_st, keys_st], detail=True)
        self._check("select", x1, [meta_st, keys_st], out1)
        e = ba.select_and_score_params(**self._params())["E"]
        iw = 8 * -(-e // 16)
        entries = det["entries"]  # (F, E), -1 unused
        sc = out1[:, iw:].reshape(f, e, ba.BLK, gf).permute(0, 3, 1, 2).double()  # (F,G,E,16)
        ptab = pos_tab[entries.clamp_min(0)]  # (F, E, 16)
        valid = (entries[..., None] >= 0) & (ptab >= 0) & (ptab <= pos_f[:, None, None])
        if allowed is not None:
            al = allowed[rows].repeat(rep_f, 1)  # (F, S)
            valid &= al.gather(1, ptab.clamp_min(0).reshape(f, -1)).reshape(valid.shape)
        vg = valid[:, None]  # (F, 1, E, 16)
        lg = (sc * sq_f[..., None, None].double() * scaling).masked_fill(~vg, -math.inf)
        pr = torch.softmax(lg.reshape(f, gf, -1).float(), -1).reshape(f, gf, e, ba.BLK)
        a = pr * (sv[g, ptab.clamp_min(0), 0] * valid)[:, None]
        wi, sw = fake_quant(a, dim=(2, 3), qmax=QW)  # int16 per query
        x2 = self._pack_w(entries, wi.long().permute(0, 2, 3, 1))  # slot-major (A3)
        acc = self._call("gather", x2, [vals_st])
        self._check("gather", x2, [vals_st], acc)
        res = (acc.double().reshape(f, gf, dim) * sw.reshape(f, gf, 1).double()).float()
        out[(g * groups + heads).reshape(-1), rows_f.reshape(-1)] = res.reshape(-1, dim)
        self._int_stats(det, out1, acc, wi, valid, iw)
        self._int_account(qf[g * groups:(g + 1) * groups, rows], kf[g], pos,
                          None if allowed is None else allowed[rows], scaling,
                          entries, ptab, valid, ncand - nsink, groups, blocks, g)
        # the chunk that holds the newest position (pages), or the last segment (clusters)
        last = (int(rows[-1]) == len(pos_all) - 1 if self.mode == "page"
                else grp["seg"] == int(pos_all[-1]) // self.segment)
        if cap and g == 0 and not captured.get("done") and last:
            captured = self._capture(dict(
                q=x1, meta=meta_st, keys=keys_st, values=vals_st, out1=out1, x2=x2,
                acc=acc, pos=pos_f, head=heads, sq=sq_f, sw=sw.reshape(f, gf),
                sk=sk[g, 0], sv=sv[g, :, 0], pos_tab=pos_tab, result=res, kv_head=g),
                captured)
        return captured

    def _groups(self, blocks: Blocks, g: int, pos_all: torch.Tensor, s: int):
        """Frame groups sharing one cache layout: pages, one group; clusters, one group per
        segment of the query positions (blocks of earlier segments clustered, the current
        segment stored as pages)."""
        dev = pos_all.device
        if self.mode == "page":
            yield {"rows": torch.arange(len(pos_all), device=dev),
                   "n_cand": lambda p: p // ba.BLK,
                   "n_dense": lambda p: torch.ones_like(p), "seg": None,
                   "n_sink": lambda p: ((p // ba.BLK >= 1) & self.sink_block).long()}
            return
        seg = pos_all // self.segment
        unit = blocks.unit[g]
        for sg in torch.unique(seg).tolist():
            rows = torch.nonzero(seg == sg)[:, 0]
            npre = int((unit < sg).sum())
            yield {"rows": rows, "seg": sg, "npre": npre,
                   "n_cand": lambda p, n=npre: torch.full_like(p, n),
                   "n_dense": lambda p: (p % self.segment) // ba.BLK + 1,
                   "n_sink": lambda p, n=npre: torch.full_like(p, int(self.sink_block and n > 0))}

    def _storage(self, grp, g, ki, vi, blocks, sk, mode):
        """Resident keys, values, metadata and the slot -> position table for one group."""
        s = ki.shape[1]
        dev = ki.device
        if self.mode == "page":
            nb = -(-s // ba.BLK)
            pad = nb * ba.BLK - s
            keys_st = nn.functional.pad(ki[g], (0, 0, 0, pad))
            vals_st = nn.functional.pad(vi[g], (0, 0, 0, pad))
            kb = keys_st.view(nb, ba.BLK, -1).long()
            meta = torch.cat([kb.amin(1), kb.amax(1)], 1).to(torch.int8)
            p = torch.arange(nb * ba.BLK, device=dev)
            return keys_st, vals_st, meta, torch.where(p < s, p, -1).view(nb, ba.BLK)
        npre, sg = grp["npre"], grp["seg"]
        tok = blocks.tokens[g, :npre]  # (npre, 16)
        p0 = sg * self.segment
        nat = torch.arange(p0, p0 + self.segment, device=dev)
        nat = torch.where(nat < s, nat, -1).view(-1, ba.BLK)
        ptab = torch.cat([tok, nat], 0)
        gat = ptab.clamp_min(0)
        live = (ptab >= 0)[..., None]
        keys_st = (ki[g][gat] * live).reshape(-1, ki.shape[-1]).to(torch.int8)
        vals_st = (vi[g][gat] * live).reshape(-1, vi.shape[-1]).to(torch.int8)
        cen = blocks.meta[g, :npre] / sk[g]  # key integer domain
        allc = blocks.meta[g, blocks.unit[g] < NONE_UNIT] / sk[g]
        amax = allc.abs().max() if allc.numel() else torch.ones((), device=dev)
        sm = torch.where(amax > 0, amax / ba.QMAX, torch.ones_like(amax))
        mi = torch.round(cen / sm).clamp(-ba.QMAX, ba.QMAX)
        meta = torch.cat([mi, torch.zeros(nat.shape[0], mi.shape[1], device=dev)], 0)
        return keys_st, vals_st, meta.to(torch.int8), ptab

    @staticmethod
    def _pack_q(q: torch.Tensor, n_cand: torch.Tensor, n_dense: torch.Tensor,
                n_sink: torch.Tensor) -> torch.Tensor:
        f = q.shape[0]
        x = torch.zeros(f, 32 + q.shape[1], dtype=torch.int8, device=q.device)
        for i, v in enumerate((n_cand, n_dense, n_sink)):
            lo, hi = v & 0xFF, (v >> 8) & 0xFF
            x[:, 2 * i] = torch.where(lo > 127, lo - 256, lo).to(torch.int8)
            x[:, 2 * i + 1] = torch.where(hi > 127, hi - 256, hi).to(torch.int8)
        x[:, 32:] = q
        return x

    @staticmethod
    def _pack_w(entries: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        f, e = entries.shape
        iw = 16 * -(-e // 16)
        idx = torch.full((f, iw), -1, dtype=torch.int16, device=entries.device)
        idx[:, :e] = entries.to(torch.int16)  # -1 is 0xFFFF
        return torch.cat([idx, w.reshape(f, -1).to(torch.int16)], 1)

    def _int_stats(self, det, out1, acc, wi, valid, iw) -> None:
        cand, score = det["cand"], det["score"]
        self._max("block_score_absmax", (score.abs() * cand).max())
        self._max("token_score_absmax", out1[:, iw:].abs().max())
        self._max("acc_absmax", acc.abs().max())
        self._max("acc_bound_max", (wi.abs() * ba.QMAX).sum((2, 3)).max())
        self._max("weight_max", wi.max())
        nc = det["n_cand"] - det["n_sink"]  # candidates proper
        over = (nc > self.B).double()
        sm = score.masked_fill(~cand, torch.iinfo(torch.long).min)
        k = min(self.B + 1, sm.shape[1])
        if k == self.B + 1:
            top = sm.topk(k, dim=-1).values
            self._mean("boundary_tie_rate", top[:, self.B - 1] == top[:, self.B], over)
        self._add("frames", int(out1.shape[0]))
        self._mean("slots_valid_per_frame", valid.sum((1, 2)))

    def _int_account(self, qg, kg, pos, allowed, scaling, entries, ptab, valid, ncand,
                     groups, blocks, g) -> None:
        """Statistics of one integer group, in the float recorder's terms."""
        lg_, s = len(pos), kg.shape[0]
        f = entries.shape[0]
        dev = qg.device
        shared = self._gf > 1
        j = torch.arange(s, device=dev)
        causal = j[None] <= pos[:, None]
        if allowed is not None:
            causal = causal & allowed
        exact = (qg @ kg.T) * scaling  # (G, Lg, S)
        p_dense = torch.softmax(exact.masked_fill(~causal[None], -math.inf), -1)
        nsel = torch.minimum(ncand, torch.full_like(ncand, self.B)).repeat(f // lg_)  # (F,)
        e_i = torch.arange(entries.shape[1], device=dev)[None] - 1  # after the sink entry
        is_sel = (e_i >= 0) & (e_i < nsel[:, None])
        flat = ptab.clamp_min(0).reshape(f, -1)
        att = torch.zeros(f, s, dtype=torch.int32, device=dev).scatter_add_(
            1, flat, valid.reshape(f, -1).to(torch.int32)) > 0
        svm = (valid & is_sel[..., None]).reshape(f, -1).to(torch.int32)
        sel = torch.zeros(f, s, dtype=torch.int32, device=dev).scatter_add_(1, flat, svm) > 0
        x = 1 if shared else groups
        att = att.view(x, lg_, s).expand(groups, lg_, s)
        sel = sel.view(x, lg_, s)
        row_of = blocks.row_of[g] if self.mode == "cluster" else j
        nc = ncand[None].expand(x, -1).float()
        self._account(sel, nc, nsel.view(x, lg_).float(), att, causal, p_dense, pos,
                      row_of[None].expand(x, s), shared, groups)

    # ------------------------------------------------------------------ capture
    def _capture(self, d: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
        """Save one group's operands and results (KV head 0 of the first call of the named
        layers) for testbenches: ``frames`` frames evenly spread."""
        out_dir = Path(self.capture["dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        n = d["q"].shape[0]
        k = min(int(self.capture.get("frames", 64)), n)
        idx = torch.from_numpy(np.linspace(0, n - 1, k).round().astype(np.int64)).to(
            d["q"].device)
        arrays = {}
        for name, v in d.items():
            if not isinstance(v, torch.Tensor):
                arrays[name] = np.asarray(v)
                continue
            if name in ("q", "out1", "x2", "acc", "pos", "head", "sq", "sw", "result"):
                v = v[idx]
            arrays[name] = v.cpu().numpy()
        tag = f"{self.mode}{'_' + self.fit if self.mode == 'cluster' else ''}"
        if self._gf > 1:
            tag += f"_G{self._gf}"
        if self.sink_block:
            tag += "_sink"
        path = out_dir / f"layer{self.layer:02d}_kvh{d['kv_head']}_{tag}_B{self.B}.npz"
        np.savez_compressed(path, **arrays, params=np.array(str(self._params())))
        return {"done": True, "path": str(path)}

    # ------------------------------------------------------------------ self-check
    @classmethod
    def dense_config(cls, config: dict[str, Any], tokens: int) -> dict[str, Any]:
        """A budget of ``tokens`` blocks, above any candidate count: every row reads the
        dense unit's blocks."""
        return {**config, "blocks": int(tokens)}

    def traffic_invariants(self, stats: dict[str, Any], dense: bool) -> list[str]:
        """Keys + values + metadata = the total, per run and per fetch; bytes per token per
        KV head and the transfer ratios are those totals over their denominators; at the
        dense budget no row is sparse, no metadata is read, the ratio against the dense
        unit is 1 and against the GQA-shared dense read the fetch heads per KV head."""
        from torch_model_injector.selfcheck import close, mismatch

        st, out = stats, []
        need = ("kv_bytes_read", "k_bytes_read", "v_bytes_read", "meta_bytes_read",
                "kv_bytes_dense", "fetches")
        if any(st.get(k) is None for k in need):
            return [f"traffic stats missing: {[k for k in need if st.get(k) is None]}"]
        parts = st["k_bytes_read"] + st["v_bytes_read"] + st["meta_bytes_read"]
        if not close(parts, st["kv_bytes_read"]):
            out.append(mismatch("k + v + meta bytes", parts, st["kv_bytes_read"]))
        per = sum(st.get(k, 0.0) for k in ("k_bytes_per_fetch", "v_bytes_per_fetch",
                                           "meta_bytes_per_fetch"))
        if not close(per, st["kv_bytes_read"] / st["fetches"]):
            out.append(mismatch("bytes per fetch by operand", per,
                                st["kv_bytes_read"] / st["fetches"]))
        if not close(st.get("transfer_ratio"), st["kv_bytes_read"] / st["kv_bytes_dense"]):
            out.append(mismatch("transfer_ratio", st.get("transfer_ratio"),
                                st["kv_bytes_read"] / st["kv_bytes_dense"]))
        if st.get("kv_head_tokens"):
            want = st["kv_bytes_read"] / st["kv_head_tokens"]
            if not close(st.get("kv_bytes_per_token_kv_head"), want):
                out.append(mismatch("kv_bytes_per_token_kv_head",
                                    st.get("kv_bytes_per_token_kv_head"), want))
        if dense:
            g = st.get("fetch_heads_per_kv_head")
            for name, got, want in (("transfer_ratio", st.get("transfer_ratio"), 1.0),
                                    ("transfer_ratio_vs_shared_dense",
                                     st.get("transfer_ratio_vs_shared_dense"), g),
                                    ("meta_bytes_read", st["meta_bytes_read"], 0.0),
                                    ("rows_sparse", st.get("rows_sparse"), 0)):
                if not close(got, want):
                    out.append("dense budget: " + mismatch(name, got, want))
        return out

    # ------------------------------------------------------------------ stats
    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": self.mode, "blocks": self.B, "block": self.blk, "gqa": self.gqa,
            "cluster_fit": self.fit if self.mode == "cluster" else None,
            "backend": self.backend, "quant": self.quant if any(self.quant.values()) else None,
            "k_scale": self.k_scale if self.quant["k"] else None,
            "calls": self._calls, "mean_kv_length": self._kv_len.mean,
        }
        g = {k: float(v) for k, v in self._g.items()}  # one transfer per tensor, at the end
        for k, v in self._s.items():
            if k.startswith("n:") or k in ("rows_total", "kv_head_tokens", "frames",
                                           "fetches"):
                g[k] = g.get(k, 0.0) + float(v)
        for k in ("fetch_heads_per_kv_head", "query_heads_per_kv_head", "head_dim"):
            if k in self._s:
                out[k] = self._s[k]
        for k, v in g.items():
            if k.startswith("sum:"):
                name = k[4:]
                n = g.get("n:" + name, 0.0)
                key = name if name.startswith("mass_captured") else f"mean_{name}"
                out[key] = v / n if n else None
            elif k.startswith("max:"):
                out[k[4:]] = v
            elif not k.startswith("n:"):
                out[k] = int(v) if k in ("rows_total", "rows_sparse", "frames") else v
        if "checked_frames" in self._s:
            out["checked_frames"] = self._s["checked_frames"]
        if g.get("kv_bytes_dense"):
            out["transfer_ratio"] = g["kv_bytes_read"] / g["kv_bytes_dense"]
        if g.get("kv_bytes_dense_sparse"):
            out["transfer_ratio_sparse_rows"] = (g["kv_bytes_read_sparse"]
                                                 / g["kv_bytes_dense_sparse"])
        if g.get("kv_head_tokens"):
            # bytes per query token per KV head (all its query heads): what GQA sharing saves
            out["kv_bytes_per_token_kv_head"] = g["kv_bytes_read"] / g["kv_head_tokens"]
            out["dense_bytes_per_token_kv_head"] = (g["dense_shared_bytes"]
                                                    / g["kv_head_tokens"])
            # against the GQA-shared dense read (every block once per KV head)
            out["transfer_ratio_vs_shared_dense"] = (g["kv_bytes_read"]
                                                     / g["dense_shared_bytes"])
        # per fetch (one query of one fetch head: a query head, or a KV head's G-query frame
        # when shared), over every query and over the sparse rows only
        if g.get("fetches"):
            n = g["fetches"]
            for k in ("k_bytes_read", "v_bytes_read", "meta_bytes_read", "blocks_read",
                      "overfetch_bytes", "overfetch_sel_bytes"):
                if k in g:
                    out[k.replace("_read", "") + "_per_fetch"] = g[k] / n
        if g.get("fetches_sparse"):
            n = g["fetches_sparse"]
            for k in ("k_bytes_read", "meta_bytes_read", "blocks_read",
                      "overfetch_sel_bytes"):
                if k + "_sparse" in g:
                    out[k.replace("_read", "") + "_per_fetch_sparse"] = g[k + "_sparse"] / n
        return out


__all__ = ["BlockTopKAttention", "Blocks", "balanced_assign", "cluster_blocks",
           "cosine_kmeans", "fake_quant", "page_blocks"]
