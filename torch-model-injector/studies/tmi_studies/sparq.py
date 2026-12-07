"""SparQ Attention (Ribar et al., arXiv:2312.04985) as an attention policy, with the
hardware-granularity knobs (``docs/decisions.md``, 2026-09-07).

Per query (Algorithm 1 of the paper), with ``d`` the head dimension, ``S`` the
number of cached positions, ``r`` channels and ``k`` positions:

1. ``i1 = argtopk(|q|, r)``; approximate scores from those channels only,
   ``ŝ = softmax(q[i1]·K[:, i1]ᵀ / sqrt(d · ‖q[i1]‖₁ / ‖q‖₁))`` — reading ``r``
   of the ``d`` channels of every cached key;
2. ``i2 = argtopk(ŝ, k)``; exact attention ``s = softmax(q·K[i2]ᵀ / sqrt(d))``
   over those positions only, reading full K and V rows for ``k`` positions;
3. mean-value compensation for the dropped mass, ``α = Σ ŝ[i2]``,
   ``y = α·s·V[i2] + (1 − α)·mean(V)``.

The KV cache is not modified: SparQ changes what is *read*, so applying it to
every query position of a full-sequence (prefill) forward computes exactly
what a token-by-token decode with SparQ would, given the same context — which
is what loglikelihood evals need. Sparsity is *simulated*: the exact step
masks the dense score matrix rather than gathering rows, which is
arithmetically identical (masked positions get zero weight) and keeps one code
path for prefill and decode. The memory saving is reported, not realised —
that is the hardware track's job.

**Hardware-granularity knobs.** The FPGA reads whole 64-byte beats and
prefers long contiguous runs, so the free-form selections above are
parameterised along the axes the hardware implements:

- ``g`` — channels are selected as whole *groups* of ``g`` contiguous channels
  (``r = g · groups``), scored by the group's summed ``|q|``. ``g=1`` is the paper.
- ``b`` — positions are selected as whole *blocks* of ``b`` consecutive
  positions (``k = b · k_blocks``), scored by the block's summed ``ŝ``. ``b=1``
  is the paper.
- ``layout`` — how the cache is assumed to be stored, which changes nothing in
  the math and everything in the access pattern: ``0`` row-major K, ``1``
  row-major K plus a channel-major copy, ``2``/``3`` a single tiled layout,
  ``4`` a split store for a static channel set (``hwcost`` documents them).
  ``stats()`` reports bytes, requests and beats per request of each pass
  under that layout (``hw_*`` keys, beat-granular,
  int8 cache elements by default — ``cache_bytes``; ``tile_rows`` is the
  storage tile height of the tiled layouts when it differs from ``b``).
- ``perm`` — a calibration file (``tmi calibrate``) holding one channel
  permutation per (layer, KV head); the policy relabels the channel axis of
  ``q`` and ``K`` by it before selection, so contiguous groups after
  relabelling can be *any* calibrated set of channels. Exact: a joint
  permutation of ``q`` and ``K`` leaves every dot product unchanged (up to
  summation order), and it is a static wiring of the cache writer.
- ``reuse`` — temporal reuse: the selection is recomputed only every ``reuse``
  tokens. ``reuse_scope="channels"`` keeps the channel set of the anchor token
  (a stable fetch pattern; no byte saving); ``"positions"`` keeps the anchor's
  position set too, so step 1 is skipped for the other ``reuse − 1`` tokens
  and only the rows that arrived since the anchor are read in addition.

With ``g=1, b=1, layout=0, reuse=1`` and no permutation the policy is exactly
the paper's algorithm and reproduces its numbers on TinyLlama and Llama-3.2.

**GQA.** Llama 3.x shares each K/V head across a group of query heads. With
``gqa="shared"`` (default) channels are chosen from the group-summed ``|q|``
and positions from the group-summed ``ŝ``, so the whole group reads the same
``r`` channels and ``k`` rows and the transfer is counted once per KV head.
``gqa="per_head"`` selects independently per query head and counts transfer per
query head (a no-deduplication upper bound).

**Regimes.** ``prefill="sparse"`` (default) applies SparQ to every query
position, including prefill rows: a full-sequence loglikelihood pass then
scores each token exactly as a SparQ decode of that token would (the paper's
mechanism, applied to every token). ``prefill="dense"`` is the paper's
deployment protocol: prompt processing (``q_len > 1``) runs the eager
reference and only single-token decode steps use SparQ. ``dense_prefix=n``
additionally keeps queries at absolute positions ``< n`` dense in either mode.
Query rows are processed in chunks of ``q_chunk`` so memory scales with
``q_chunk × S`` rather than ``S²`` (results are row-independent; chunking does
not change them).

``stats()`` reports the transfer over the whole run (``transfer_ratio``) and
over sparse rows only (``transfer_ratio_sparse_rows``: the decode-phase number
when the prefill is dense); ``mean_alpha`` and
``mean_attended_positions_sparse_rows`` are likewise over sparse rows.
``mean_kv_length`` is the cache length per call (same meaning as for every
attention policy); ``mean_attended_positions`` is the causal/padding-visible
count per query row, which is what the transfer estimate uses. Selection
quality and stability (sparse rows): ``mean_channel_mass`` (fraction of
``‖q‖₁`` in the channels read), ``mean_topr_hit`` (fraction of the paper's
per-query top-``r`` channels the read set contains), ``mean_channel_overlap``
and ``mean_position_overlap`` (fraction of the fresh selection shared with the
previous token's).

**Transfer metric** (the paper's), per query and per (KV) head, in elements:
dense ``2·S·d``; SparQ ``r·S + 2·k·d + d`` (K channels, K+V rows, mean V).
``S`` counts positions the query may attend to (causal/padding), ``k`` is
clipped to ``S`` and ``r`` to ``d``. Bytes use the cache dtype size.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn

from torch_model_injector.attention import AttentionPolicy, eager_attention, repeat_kv
from torch_model_injector.metrics import RunningMean

from .hwcost import BEAT_BYTES, LAYOUT_NAMES

_GQA_MODES = ("shared", "per_head")
_PREFILL_MODES = ("sparse", "dense")
_REUSE_SCOPES = ("channels", "positions")
_PERM_CACHE: dict[str, dict[str, Any]] = {}


def load_permutations(path: str) -> dict[str, Any]:
    """Read (and cache) a calibration file; ``per_target[name]["perm"]`` is ``(kv_heads, d)``."""
    key = str(Path(path).resolve())
    if key not in _PERM_CACHE:
        doc = json.loads(Path(path).read_text())
        if "per_target" not in doc:
            raise ValueError(f"{path}: not a calibration file (no 'per_target')")
        _PERM_CACHE[key] = doc
    return _PERM_CACHE[key]


@dataclass
class _ReuseState:
    """The last anchor token's selection, carried across calls (decode steps)."""

    pos: int  # absolute position of the anchor token
    batch: int
    chan: torch.Tensor  # (B, Hsel, 1, D) bool
    positions: torch.Tensor | None  # (B, Hsel, 1, S_anchor) bool, scope="positions"
    alpha: torch.Tensor | None  # (B, H, 1) float32


class SparQ(AttentionPolicy):
    """SparQ Attention (arXiv:2312.04985): top-r query channels approximate the scores,
    exact attention over the top-k positions, mean-value compensation for the rest.

    ``r``/``k`` are absolute channel/position counts (clipped to the head dim /
    cache length). Hardware knobs: ``g`` channels per contiguous group (``r`` must
    be a multiple), ``b`` positions per block (``k`` must be a multiple),
    ``layout`` 0 row-major / 1 tiled copy / 2-3 single tiled / 4 split static set
    (affects stats only),
    ``perm`` a ``tmi calibrate`` file with per-(layer, KV head) channel
    permutations, ``reuse`` T recomputes the selection every T tokens
    (``reuse_scope`` "channels" or "positions"). ``gqa="shared"`` makes a KV
    head's whole query group read one channel and position set. ``prefill="dense"``
    keeps prompt processing dense (the paper's deployment protocol);
    ``dense_prefix`` keeps the first n positions dense. Stats: estimated KV-cache
    bytes transferred vs dense (whole run and sparse rows only), realized r/k,
    retained mass ``alpha``, and per-layout bytes/requests per pass (``hw_*``).
    """

    name = "sparq"
    summable_stats = ("kv_bytes_dense", "kv_bytes_transferred")
    headline_stats = (
        "transfer_ratio",
        "transfer_ratio_sparse_rows",
        "alpha",
        "attended_positions",
        "hw_bytes_per_position",
        "hw_requests_per_row",
    )

    def __init__(
        self,
        r: int = 32,
        k: int = 128,
        gqa: str = "shared",
        compensate: bool = True,
        prefill: str = "sparse",
        dense_prefix: int = 0,
        q_chunk: int = 1024,
        g: int = 1,
        b: int = 1,
        layout: int = 0,
        perm: str | None = None,
        reuse: int = 1,
        reuse_scope: str = "channels",
        cache_bytes: int = 1,
        max_burst_beats: int = 64,
        tile_rows: int | None = None,
        profile: bool = False,
    ) -> None:
        if r < 1 or k < 1:
            raise ValueError(f"r and k must be positive, got r={r}, k={k}")
        if gqa not in _GQA_MODES:
            raise ValueError(f"gqa must be one of {_GQA_MODES}, got {gqa!r}")
        if prefill not in _PREFILL_MODES:
            raise ValueError(f"prefill must be one of {_PREFILL_MODES}, got {prefill!r}")
        if dense_prefix < 0 or q_chunk < 1:
            raise ValueError("dense_prefix must be >= 0 and q_chunk >= 1")
        if g < 1 or r % g:
            raise ValueError(f"g must be positive and divide r, got g={g}, r={r}")
        if b < 1 or k % b:
            raise ValueError(f"b must be positive and divide k, got b={b}, k={k}")
        if layout not in LAYOUT_NAMES:
            raise ValueError(f"layout must be one of {sorted(LAYOUT_NAMES)}, got {layout}")
        if reuse < 1:
            raise ValueError(f"reuse must be >= 1, got {reuse}")
        if reuse_scope not in _REUSE_SCOPES:
            raise ValueError(f"reuse_scope must be one of {_REUSE_SCOPES}, got {reuse_scope!r}")
        if cache_bytes < 1 or max_burst_beats < 1:
            raise ValueError("cache_bytes and max_burst_beats must be positive")
        if tile_rows is not None and (tile_rows < 1 or tile_rows % b):
            raise ValueError(f"tile_rows must be a positive multiple of b, got {tile_rows}, b={b}")
        if perm is not None and not Path(perm).is_file():
            raise ValueError(f"perm file not found: {perm}")
        super().__init__(
            r=r,
            k=k,
            gqa=gqa,
            compensate=compensate,
            prefill=prefill,
            dense_prefix=dense_prefix,
            q_chunk=q_chunk,
            g=g,
            b=b,
            layout=layout,
            perm=perm,
            reuse=reuse,
            reuse_scope=reuse_scope,
            cache_bytes=cache_bytes,
            max_burst_beats=max_burst_beats,
            tile_rows=tile_rows,
            profile=profile,
        )
        self.r, self.k, self.gqa, self.compensate = r, k, gqa, compensate
        self.prefill, self.dense_prefix, self.q_chunk = prefill, dense_prefix, q_chunk
        self.g, self.b, self.layout, self.perm_path = g, b, layout, perm
        self.reuse, self.reuse_scope = reuse, reuse_scope
        self.cache_bytes, self.max_burst_beats, self.profile_enabled = (
            cache_bytes,
            max_burst_beats,
            profile,
        )
        self.tile_rows = tile_rows
        self._perm: torch.Tensor | None = None  # (kv_heads, d) long
        self._state: _ReuseState | None = None
        self._kv_len = RunningMean()
        self._attended = RunningMean()
        self._k_real = RunningMean()
        self._alpha = RunningMean()
        self._r_real: int | None = None
        self._dense_rows = 0
        self._sparse_rows = 0
        self._elems_dense_sr = 0
        self._elems_sparq_sr = 0
        self._attended_sr = RunningMean()
        self._calls = 0
        self._elems_dense = 0
        self._elems_sparq = 0
        self._bytes_dense = 0
        self._bytes_sparq = 0
        # Selection quality / stability (sparse rows).
        self._chan_mass = RunningMean()
        self._topr_hit = RunningMean()
        self._chan_overlap = RunningMean()
        self._pos_overlap = RunningMean()
        self._anchor_rows = 0
        # Hardware access pattern (sparse rows, per fetch head): totals per pass.
        self._hw = {p: {"bytes": 0.0, "requests": 0.0} for p in ("step1_k", "step2_k", "step2_v")}
        self._hw_rows = 0.0  # rows × fetch heads
        self._hw_positions = 0.0  # Σ attended positions over those rows
        self._hw_s1_beats = RunningMean()
        # Calibration profile: selection counts and |q| mass fraction per (KV head, channel).
        self._prof_counts: torch.Tensor | None = None
        self._prof_mass: torch.Tensor | None = None
        self._prof_rows = 0

    # ------------------------------------------------------------------ setup
    def prepare(self, module: nn.Module) -> None:
        if self.perm_path is None:
            return
        doc = load_permutations(self.perm_path)
        entry = doc["per_target"].get(self.target_name)
        if entry is None:
            raise ValueError(
                f"{self.perm_path}: no permutation for target {self.target_name!r} "
                f"(has {sorted(doc['per_target'])[:3]}…)"
            )
        perm = torch.as_tensor(entry["perm"], dtype=torch.long)
        d = perm.shape[-1]
        if not torch.equal(perm.sort(-1).values, torch.arange(d).expand_as(perm)):
            raise ValueError(f"{self.perm_path}: {self.target_name!r} is not a permutation")
        self._perm = perm

    def restore(self, module: nn.Module) -> None:
        self._state = None

    # ------------------------------------------------------------------ core
    def attention(self, module, query, key, value, attention_mask, *, scaling, dropout=0.0, **kw):
        q_len, kv_len = query.shape[2], key.shape[2]
        first_pos = kv_len - q_len  # absolute position of the first query row (causal cache)
        self._calls += 1
        self._kv_len.update(float(kv_len))
        if first_pos == 0:
            self._state = None  # a new sequence

        # Rows that stay dense: the whole prefill under prefill="dense", and/or the prefix.
        dense_rows = q_len if (self.prefill == "dense" and q_len > 1) else 0
        dense_rows = max(dense_rows, min(q_len, self.dense_prefix - first_pos))
        if dense_rows >= q_len:
            out, weights = eager_attention(
                module, query, key, value, attention_mask, scaling=scaling, dropout=dropout
            )
            self._account_dense(query, key, attention_mask)
            return out, weights

        if self._perm is not None:
            perm = self._perm.to(query.device)
            key = key.gather(-1, perm[None, :, None, :].expand_as(key))
            heads, kv_heads = query.shape[1], key.shape[1]
            qperm = perm.repeat_interleave(heads // kv_heads, dim=0)
            query = query.gather(-1, qperm[None, :, None, :].expand_as(query))

        outs, wts = [], []
        for start in range(0, q_len, self.q_chunk):
            stop = min(start + self.q_chunk, q_len)
            mask = None if attention_mask is None else attention_mask[:, :, start:stop]
            o, w = self._sparq(
                module,
                query[:, :, start:stop],
                key,
                value,
                mask,
                scaling,
                dropout,
                n_dense=max(0, min(stop, dense_rows) - start),
                first_pos=first_pos + start,
            )
            outs.append(o)
            wts.append(w)
        out = outs[0] if len(outs) == 1 else torch.cat(outs, dim=2)
        weights = wts[0] if len(wts) == 1 else torch.cat(wts, dim=2)
        return out.transpose(1, 2).contiguous(), weights

    def _group_topk(self, score: torch.Tensor, size: int, count: int) -> torch.Tensor:
        """Top-``count`` aligned groups of ``size`` along the last dim, as a bool mask
        over the elements (the last dim is padded up to a multiple of ``size``)."""
        n = score.shape[-1]
        n_groups = -(-n // size)
        if n_groups * size != n:
            score = nn.functional.pad(score, (0, n_groups * size - n))
        grouped = score.view(*score.shape[:-1], n_groups, size).sum(-1) if size > 1 else score
        top = grouped.topk(min(count, n_groups), dim=-1).indices
        mask = torch.zeros_like(grouped, dtype=torch.bool).scatter_(-1, top, True)
        if size > 1:
            mask = (
                mask[..., None].expand(*mask.shape, size).reshape(*mask.shape[:-1], n_groups * size)
            )
        return mask[..., :n]

    def _anchor_plan(self, first_pos: int, q_len: int, n_dense: int, bsz: int) -> torch.Tensor:
        """Per row, the chunk-local index of the anchor whose selection it uses, or -1 for
        the carried state. Anchors are every ``reuse`` tokens from the last anchor."""
        idx = torch.arange(q_len)
        if self.reuse == 1 or n_dense >= q_len:
            return idx
        p0 = first_pos + n_dense
        st = self._state
        valid = st is not None and st.batch == bsz and st.pos < p0 <= st.pos + self.reuse
        next_anchor = st.pos + self.reuse if valid else p0
        p = first_pos + idx
        is_anchor = (p >= next_anchor) & ((p - next_anchor) % self.reuse == 0) & (idx >= n_dense)
        mark = torch.where(is_anchor, idx, torch.full_like(idx, -1))
        plan = torch.cummax(mark[n_dense:], dim=0).values  # latest anchor at or before the row
        return torch.cat([idx[:n_dense], plan])

    def _sparq(
        self, module, query, key, value, attention_mask, scaling, dropout, n_dense=0, first_pos=0
    ):
        """SparQ over one chunk of query rows; the first ``n_dense`` rows stay dense.

        Returns the output as ``(B, H, L, D)`` (not yet transposed) and the weights.
        """
        bsz, heads, q_len, dim = query.shape
        kv_heads, kv_len = key.shape[1], key.shape[2]
        groups = heads // kv_heads
        shared = self.gqa == "shared" and groups > 1
        if dim % self.g:
            raise ValueError(f"g={self.g} must divide the head dim {dim}")
        r = min(self.r, dim)
        k = min(self.k, kv_len)
        neg = torch.finfo(query.dtype).min
        dev = query.device

        # Positions each query may attend to (additive mask: 0 = allowed).
        allowed = None if attention_mask is None else attention_mask > neg / 2  # (B,1,L,S)

        key_states = repeat_kv(key, groups)
        value_states = repeat_kv(value, groups)

        # -- step 1: top-r channels (as groups of g) of |q|, approximate scores over all positions
        q_abs = query.abs()
        # Shared GQA: choose channels/positions from the group-summed statistic.
        sel_by = q_abs.view(bsz, kv_heads, groups, q_len, dim).sum(2) if shared else q_abs
        chan_fresh = self._group_topk(sel_by, self.g, r // self.g)  # (B,Hsel,L,D)
        idx = self._anchor_plan(first_pos, q_len, n_dense, bsz).to(dev)
        is_anchor = idx == torch.arange(q_len, device=dev)
        reusing = self.reuse > 1 and n_dense < q_len
        if reusing:
            st = self._state
            carried = (
                st.chan
                if (st is not None and (idx < 0).any())
                else torch.zeros_like(chan_fresh[:, :, :1])
            )
            chan = torch.cat([carried, chan_fresh], dim=2).index_select(2, idx + 1)
        else:
            chan = chan_fresh
        chan_sel = chan
        if shared:
            chan = chan[:, :, None].expand(bsz, kv_heads, groups, q_len, dim)
            chan = chan.reshape(bsz, heads, q_len, dim)
        q_masked = query * chan
        # Temperature: sqrt(d · ‖q[i1]‖₁/‖q‖₁), per head (paper eq. for ŝ).
        ratio = (q_abs * chan).sum(-1, dtype=torch.float32) / q_abs.sum(-1, dtype=torch.float32)
        ratio = ratio.clamp_min(torch.finfo(torch.float32).tiny)
        approx = torch.matmul(q_masked, key_states.transpose(2, 3)) * scaling
        approx = approx.float() / ratio.sqrt()[..., None]
        if attention_mask is not None:
            approx = approx + attention_mask.float()
        s_hat = torch.softmax(approx, dim=-1)  # (B,H,L,S) fp32

        # -- step 2: top-k positions (as blocks of b) by approximate score, exact attention there
        s_sel = s_hat.view(bsz, kv_heads, groups, q_len, kv_len).sum(2) if shared else s_hat
        # Masked positions score below any allowed one, so a row with fewer than k allowed
        # positions selects exactly its allowed ones (the accounting counts pos & allowed).
        s_rank = s_sel if allowed is None else s_sel.masked_fill(~allowed, -1.0)
        pos_fresh = self._group_topk(s_rank, self.b, k // self.b)  # (B,Hsel,L,S)
        alpha_fresh = 1.0 - (
            s_hat * ~self._expand(pos_fresh, shared, bsz, kv_heads, groups, heads)
        ).sum(-1)
        if reusing and self.reuse_scope == "positions":
            st = self._state
            if st is not None and (idx < 0).any():
                pad = kv_len - st.positions.shape[-1]
                carried_pos = (
                    nn.functional.pad(st.positions, (0, pad))
                    if pad > 0
                    else st.positions[..., :kv_len]
                )
                carried_alpha = st.alpha
            else:
                carried_pos = torch.zeros_like(pos_fresh[:, :, :1])
                carried_alpha = torch.ones_like(alpha_fresh[:, :, :1])
            pos_sel = torch.cat([carried_pos, pos_fresh], dim=2).index_select(2, idx + 1)
            anchor_abs = torch.where(
                idx >= 0, first_pos + idx, torch.full_like(idx, st.pos if st else 0)
            )
            j = torch.arange(kv_len, device=dev)
            band = (j[None, :] > anchor_abs[:, None]) & (
                j[None, :] <= (first_pos + torch.arange(q_len, device=dev))[:, None]
            )
            pos_sel = pos_sel | band  # rows that arrived since the anchor are always read
            alpha = torch.cat([carried_alpha, alpha_fresh], dim=2).index_select(2, idx + 1)
            step1 = is_anchor  # only anchors read the channel pass
        else:
            pos_sel, alpha = pos_fresh, alpha_fresh
            step1 = torch.ones(q_len, dtype=torch.bool, device=dev)
        pos = self._expand(pos_sel, shared, bsz, kv_heads, groups, heads)
        if n_dense:
            pos = pos.clone()
            pos[:, :, :n_dense] = True  # dense rows: every position selected, alpha == 1
            alpha = alpha.clone()
            alpha[:, :, :n_dense] = 1.0

        scores = torch.matmul(query, key_states.transpose(2, 3)) * scaling
        if attention_mask is not None:
            scores = scores + attention_mask
        scores = scores.masked_fill(~pos, neg)
        weights = nn.functional.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
        weights = nn.functional.dropout(weights, p=dropout, training=module.training)
        out = torch.matmul(weights, value_states)  # (B,H,L,D)

        # -- step 3: mean-value compensation for the dropped approximate mass
        if self.compensate:
            if allowed is None:
                v_mean = value.mean(2, keepdim=True).expand(bsz, kv_heads, q_len, dim)
            else:
                uniform = allowed.to(value.dtype)
                uniform = uniform / allowed.sum(-1, keepdim=True).clamp_min(1).to(value.dtype)
                v_mean = torch.matmul(uniform.expand(bsz, kv_heads, q_len, kv_len), value)
            v_mean = repeat_kv(v_mean, groups)
            a = alpha[..., None]
            out = (a * out.float() + (1.0 - a) * v_mean.float()).to(query.dtype)

        # -- carry the last anchor's selection to the next call / chunk
        if reusing and is_anchor.any():
            last = int(torch.nonzero(is_anchor)[-1])
            keep = pos_sel[:, :, last : last + 1]
            if allowed is not None:
                keep = keep & allowed[:, :, last : last + 1]
            self._state = _ReuseState(
                pos=first_pos + last,
                batch=bsz,
                chan=chan_sel[:, :, last : last + 1],
                positions=keep if self.reuse_scope == "positions" else None,
                alpha=alpha[:, :, last : last + 1] if self.reuse_scope == "positions" else None,
            )

        self._account(
            query,
            allowed,
            kv_len,
            r,
            kv_heads if shared else heads,
            alpha,
            n_dense,
            chan=chan_sel,
            pos=pos_sel,
            step1=step1,
            is_anchor=is_anchor,
            sel_by=sel_by,
            chan_fresh=chan_fresh,
            pos_fresh=pos_fresh,
            ratio=ratio,
        )
        return out, weights

    @staticmethod
    def _expand(mask, shared, bsz, kv_heads, groups, heads):
        if not shared:
            return mask
        n = mask.shape[-1]
        return (
            mask[:, :, None]
            .expand(bsz, kv_heads, groups, mask.shape[2], n)
            .reshape(bsz, heads, mask.shape[2], n)
        )

    # ------------------------------------------------------------------ accounting
    def _account_dense(self, query, key, attention_mask) -> None:
        """A fully dense call (prefill="dense" or prefix): transfer equals the dense read."""
        neg = torch.finfo(query.dtype).min
        allowed = None if attention_mask is None else attention_mask > neg / 2
        heads, kv_heads, kv_len = query.shape[1], key.shape[1], key.shape[2]
        shared = self.gqa == "shared" and heads > kv_heads
        self._account(
            query,
            allowed,
            kv_len,
            query.shape[-1],
            kv_heads if shared else heads,
            None,
            n_dense=query.shape[2],
        )

    def _account(
        self,
        query,
        allowed,
        kv_len,
        r,
        fetch_heads,
        alpha,
        n_dense=0,
        *,
        chan=None,
        pos=None,
        step1=None,
        is_anchor=None,
        sel_by=None,
        chan_fresh=None,
        pos_fresh=None,
        ratio=None,
    ) -> None:
        bsz, _, q_len, dim = query.shape
        if allowed is None:
            n_allowed = torch.full((bsz, 1, q_len), kv_len, device=query.device)
        else:
            n_allowed = allowed.sum(-1)  # (B,1,L)
        if pos is None:  # fully dense call
            k_real = n_allowed.clone()
            rows_s1 = n_allowed
        else:
            read = pos & allowed if allowed is not None else pos
            k_real = (
                read.sum(-1).double().mean(1, keepdim=True)
            )  # (B,1,L), mean over selecting heads
            rows_s1 = n_allowed * step1[None, None, :]
        per_row_dense = (2 * n_allowed * dim).double()
        per_row_sparq = (r * rows_s1 + 2 * k_real * dim + dim).double()
        if n_dense:
            per_row_sparq = per_row_sparq.clone()
            per_row_sparq[:, :, :n_dense] = per_row_dense[:, :, :n_dense]
            k_real = k_real.clone()
            k_real[:, :, :n_dense] = n_allowed[:, :, :n_dense]
        dense = per_row_dense.sum().item() * fetch_heads
        sparq = per_row_sparq.sum().item() * fetch_heads
        size = query.element_size()
        self._elems_dense += dense
        self._elems_sparq += sparq
        self._bytes_dense += dense * size
        self._bytes_sparq += sparq * size
        self._r_real = r
        rows = bsz * q_len
        self._attended.update(n_allowed.float().mean().item(), weight=rows)
        self._k_real.update(k_real.float().mean().item(), weight=rows)
        self._dense_rows += bsz * n_dense
        # Sparse-row view: the decode-phase numbers when prefill/prefix rows are dense.
        sparse_rows = bsz * (q_len - n_dense)
        if not sparse_rows:
            return
        self._sparse_rows += sparse_rows
        self._elems_dense_sr += per_row_dense[:, :, n_dense:].sum().item() * fetch_heads
        self._elems_sparq_sr += per_row_sparq[:, :, n_dense:].sum().item() * fetch_heads
        self._attended_sr.update(
            n_allowed[:, :, n_dense:].float().mean().item(), weight=sparse_rows
        )
        if alpha is not None:
            self._alpha.update(alpha[:, :, n_dense:].mean().item(), weight=sparse_rows)
        if pos is None:
            return
        sl = slice(n_dense, None)
        self._anchor_rows += int(is_anchor[sl].sum()) * bsz
        # Selection quality: |q| mass read, and how much of the paper's top-r it contains.
        self._chan_mass.update(ratio[:, :, sl].mean().item(), weight=sparse_rows)
        exact = chan_fresh if (self.g == 1 and self.reuse == 1) else self._group_topk(sel_by, 1, r)
        hit = (chan[:, :, sl] & exact[:, :, sl]).sum(-1).float() / r
        self._topr_hit.update(hit.mean().item(), weight=sparse_rows)
        # Stability of the fresh selection between consecutive tokens (within a call).
        if q_len - n_dense > 1:
            cf = chan_fresh[:, :, sl]
            ov = (cf[:, :, 1:] & cf[:, :, :-1]).sum(-1).float() / r
            self._chan_overlap.update(ov.mean().item(), weight=(q_len - n_dense - 1) * bsz)
            pf = pos_fresh[:, :, sl]
            if allowed is not None:
                pf = pf & allowed[:, :, sl]
            both = (pf[:, :, 1:] & pf[:, :, :-1]).sum(-1).float()
            ov = both / pf[:, :, 1:].sum(-1).clamp_min(1).float()
            self._pos_overlap.update(ov.mean().item(), weight=(q_len - n_dense - 1) * bsz)
        self._account_hw(
            n_allowed[:, :, sl], read[:, :, sl], chan[:, :, sl], step1[sl], fetch_heads
        )
        if self.profile_enabled:
            self._profile(sel_by[:, :, sl], chan_fresh[:, :, sl])

    def _account_hw(self, n_allowed, read, chan, step1, fetch_heads) -> None:
        """Beats/bytes and requests per pass under ``layout`` (the arithmetic of
        ``hwcost.access_pattern``, applied per row to the realized selection), summed over
        rows. Bytes are beat-granular: what the memory transfers, not the useful bytes."""
        e, beat, d = self.cache_bytes, BEAT_BYTES, chan.shape[-1]
        row_bytes = d * e
        beats_per_row = -(-row_bytes // beat)
        tile = self.tile_rows or self.b
        hsel = chan.shape[1]
        n_all = n_allowed.double().expand(-1, hsel, -1)  # (B,Hsel,L)
        rows_s1 = n_all * step1[None, None, :]
        groups_used = chan.sum(-1).double() / self.g
        # Row-major beats a row's selected channels touch (recorded under every layout, so a
        # run measures what row-major storage of the same selection would cost).
        cpb = max(beat // e, 1)
        padded = nn.functional.pad(chan, (0, beats_per_row * cpb - d))
        touched = padded.view(*chan.shape[:-1], beats_per_row, cpb).any(-1).sum(-1).double()
        self._hw_s1_beats.update(touched.mean().item(), weight=touched.numel())
        if self.layout == 0:
            s1_beats = rows_s1 * touched
            s1_req = rows_s1
        elif self.layout in (1, 2):
            run_beats = torch.ceil(rows_s1 * self.g * e / beat)
            s1_beats = groups_used * run_beats
            s1_req = groups_used * torch.ceil(run_beats / self.max_burst_beats)
        elif self.layout == 3:
            pieces = torch.ceil(rows_s1 / tile)
            s1_beats = groups_used * pieces * (-(-tile * self.g * e // beat))
            s1_req = groups_used * pieces
        else:  # 4: one channel-major run of the (static) selected set
            s1_beats = torch.ceil(rows_s1 * groups_used * self.g * e / beat)
            s1_req = torch.ceil(s1_beats / self.max_burst_beats)
        nb = -(-read.shape[-1] // self.b)
        cnt = (
            nn.functional.pad(read, (0, nb * self.b - read.shape[-1]))
            .view(*read.shape[:-1], nb, self.b)
            .sum(-1)
            .double()
        )  # rows read per selection block (B,Hsel,L,nb)
        blocks = (cnt > 0).double()
        row_major_beats = torch.ceil(cnt * row_bytes / beat)
        if self.layout in (0, 1) or (self.layout == 3 and tile == self.b):
            k_beats, k_req = row_major_beats.sum(-1), blocks.sum(-1)
        elif self.layout == 4:  # the selected channels' piece and the rest of the row
            rsel = self.r
            k_beats = (
                torch.ceil(cnt * rsel * e / beat) + torch.ceil(cnt * (d - rsel) * e / beat)
            ).sum(-1)
            k_req = (2 * blocks).sum(-1)
        else:  # d/g tile pieces of cnt·g bytes per block
            k_beats = (torch.ceil(cnt * self.g * e / beat) * (d // self.g)).sum(-1)
            k_req = (blocks * (d // self.g)).sum(-1)
        scale = fetch_heads / hsel  # per_head: Hsel == fetch heads; shared: Hsel == kv heads
        for name, bt, rq in (
            ("step1_k", s1_beats, s1_req),
            ("step2_k", k_beats, k_req),
            ("step2_v", row_major_beats.sum(-1), blocks.sum(-1)),
        ):
            self._hw[name]["bytes"] += bt.sum().item() * beat * scale
            self._hw[name]["requests"] += rq.sum().item() * scale
        self._hw_rows += n_all.numel() * scale
        self._hw_positions += n_all.sum().item() * scale

    def _profile(self, sel_by, chan_fresh) -> None:
        counts = chan_fresh.sum((0, 2)).double().cpu()
        mass = (sel_by / sel_by.sum(-1, keepdim=True).clamp_min(1e-30)).sum((0, 2)).double().cpu()
        if self._prof_counts is None:
            self._prof_counts, self._prof_mass = counts, mass
        else:
            self._prof_counts += counts
            self._prof_mass += mass
        self._prof_rows += sel_by.shape[0] * sel_by.shape[2]

    def profile(self) -> dict[str, Any] | None:
        """Calibration profile: per (selecting head, channel) selection frequency and mean
        ``|q|`` mass fraction over the sparse rows seen (``profile=True`` only)."""
        if self._prof_counts is None:
            return None
        return {
            "rows": self._prof_rows,
            "r": self.r,
            "selection_frequency": (self._prof_counts / self._prof_rows).tolist(),
            "mass_fraction": (self._prof_mass / self._prof_rows).tolist(),
        }

    def stats(self) -> dict[str, Any]:
        ratio = self._elems_sparq / self._elems_dense if self._elems_dense else None
        ratio_sr = self._elems_sparq_sr / self._elems_dense_sr if self._elems_dense_sr else None
        hw: dict[str, Any] = {}
        if self._hw_rows:
            total_b = total_r = 0.0
            for name, e in self._hw.items():
                hw[f"hw_{name}_bytes_per_row"] = e["bytes"] / self._hw_rows
                hw[f"hw_{name}_requests_per_row"] = e["requests"] / self._hw_rows
                hw[f"hw_{name}_beats_per_request"] = (
                    e["bytes"] / BEAT_BYTES / e["requests"] if e["requests"] else None
                )
                total_b += e["bytes"]
                total_r += e["requests"]
            hw["hw_bytes_per_row"] = total_b / self._hw_rows
            hw["hw_requests_per_row"] = total_r / self._hw_rows
            hw["hw_bytes_per_position"] = (
                total_b / self._hw_positions if self._hw_positions else None
            )
            hw["hw_step1_beats_per_row"] = self._hw_s1_beats.mean
        return {
            "r": self.r,
            "k": self.k,
            "gqa": self.gqa,
            "compensate": self.compensate,
            "prefill": self.prefill,
            "dense_prefix": self.dense_prefix,
            "g": self.g,
            "groups": self.r // self.g,
            "b": self.b,
            "k_blocks": self.k // self.b,
            "layout": self.layout,
            "layout_name": LAYOUT_NAMES[self.layout],
            "perm": self.perm_path,
            "reuse": self.reuse,
            "reuse_scope": self.reuse_scope,
            "cache_bytes": self.cache_bytes,
            "tile_rows": self.tile_rows or self.b,
            "calls": self._calls,
            "dense_rows": self._dense_rows,
            "sparse_rows": self._sparse_rows,
            "anchor_rows": self._anchor_rows,
            "mean_kv_length": self._kv_len.mean,
            "mean_attended_positions": self._attended.mean,
            "mean_attended_positions_sparse_rows": self._attended_sr.mean,
            "realized_r": self._r_real,
            "mean_realized_k": self._k_real.mean,
            "mean_alpha": self._alpha.mean,
            "mean_channel_mass": self._chan_mass.mean,
            "mean_topr_hit": self._topr_hit.mean,
            "mean_channel_overlap": self._chan_overlap.mean,
            "mean_position_overlap": self._pos_overlap.mean,
            "kv_bytes_dense": self._bytes_dense,
            "kv_bytes_transferred": self._bytes_sparq,
            "transfer_ratio": ratio,
            "transfer_ratio_sparse_rows": ratio_sr,
            **hw,
        }


def transfer_ratio(r: int, k: int, d: int, s: int) -> float:
    """Closed-form SparQ/dense transfer ratio for one query over ``s`` positions."""
    return (min(r, d) * s + 2 * min(k, s) * d + d) / (2 * s * d)


def group_transfer_ratio(r: int, k: int, d: int, s: int, b: int = 1) -> float:
    """Closed form with block-granular positions: ``k`` rounded to whole blocks of ``b``
    (blocks are aligned to position 0; the last block may be partial at ``s``)."""
    kk = min(k, math.ceil(s / b) * b)
    return (min(r, d) * s + 2 * min(kk, s) * d + d) / (2 * s * d)


__all__ = ["SparQ", "group_transfer_ratio", "load_permutations", "transfer_ratio"]
