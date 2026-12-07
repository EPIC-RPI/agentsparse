"""Precision-scaled, packed-page sparse attention: ``block_topk_attention``'s selection
(Quest pages or packed STARC clusters, the A4 sink block, grouped-query frames) with each
selected page read at the precision its rank sets (``units.scaled_page``).

Per query (one fetch head: a query head, or the G-query frame of a KV head with
``gqa="shared"``): the candidates are ranked by their block score (ties to the lower
block index, the parent's rule); rank ``r`` is read at the bits of its tier
(``tiers="8:4,4:8"``: ranks 0-3 at 8 bits, 4-11 at 4, the rest skipped); the sink page
and the newest page(s) at 8 bits. Keys int8 per channel (scale folded into the query, A1),
values int8 per token with a 16-bit per-token scale stored in the page, the query int8
per vector (per frame when shared) as the operator computes it: every score is an exact
integer ``q_int . k_rec``. ``softmax``: ``"float"`` (exact float32 softmax over those
scores, the reference) or the unit's integer forms ``"two_pass"``, ``"fixed_ref"`` (page
mode: the reference from the Quest bound of the attended pages) and ``"online"`` (entries
in the unit's order, sink, selected pages ascending, the open page or segment last; the
running reference raised at each entry and the accumulators shifted right by the
increase). Every integer form is checked bit for bit on sampled frames against
``units.scaled_page.attend``; the sampled frames also measure the online form against two
passes and both against the float softmax of the same integer scores.

``key_levels``: ``"code"`` (the default: a read at ``b`` bits keeps the high bits of the
window-scaled int8 key) or ``"page"`` (keys stored relative to their page's per-channel
min/max, ``units.scaled_page.level_code``: a read at ``b`` bits is a page-local ``b``-bit
code; the read needs the page's min/max, ``2 D`` bytes, counted under ``level_bytes``
unless the metadata pass of that row already read it). ``centroid`` (packed clusters):
``"float"`` (the float centroid of the block's normalised keys ranks the pages) or
``"int8"`` (that centroid quantised as the existing operator stores it, one scale per KV
head in the key integer domain).

Precision-tier analysis (every option off by default, so the labels of the points without
them stay as they were):

- ``rank="planes"`` (an alternative selector that was tried): the bound's top
  ``rank_widen B`` candidates (every candidate with 0, and then no metadata pass unless
  page-local levels need the min/max) are ranked by the approximate page mass of their top
  ``rank_planes`` key planes, the top ``B`` read and tiered by that rank. Keys and values
  sit in separate regions; the ranking planes of a selected page are reused by its read
  (counted once, ``units.scaled_page.plane_fetch_bytes``); ``plane_bytes`` counts the
  ranking planes, ``request_rounds`` the request rounds of a fetch (metadata, planes,
  read).
- ``rank``: ``"meta"`` (the default: the metadata score selects and tiers), ``"oracle"``
  (the true attention mass of each candidate page, the dense softmax of the float scores
  summed over the page and averaged over the frame's queries, selects and tiers: the upper
  bound of any predictor; the bytes are counted as for ``"meta"``, metadata pass included)
  or ``"oracle_tier"`` (the metadata selects, the true mass orders the selected pages into
  the tiers).
- ``key_bits`` / ``value_bits`` (0 = the tier's bits): every selected page's keys
  (values) read at that precision whatever its tier; the sink and newest page stay at 8.
  Keys and values then sit in separate regions (two ranges per page read).
- ``mass_stats``: how the true attention mass is spread over the candidate pages of every
  row with at least 32 candidates (top-n shares, effective page count, the mass ratio from
  rank to rank, rank correlation of the metadata score with the true mass, mass the
  predicted and the oracle top n capture, the mass gap between the point's tiers), by
  layer band (``_e`` layers 0-9, ``_m`` 10-18, ``_l`` 19 and later) and candidate-count
  bucket (``_c32`` 32-63 candidates, ``_c64``, ``_c128``, ``_c256`` 256 and more), and the
  frame output error against the dense float output, split into selection and precision.
- ``rank_stats`` (page mode): how well the Quest bound and approximate
  scores from the top one or two 2-bit key planes (truncated code, or page-local codes)
  rank the true page mass, alone over every candidate and as a second stage over the
  bound's top ``2 n`` or ``4 n`` pages (``rq_*``: Spearman, top-n overlap, captured mass;
  ``units.scaled_page`` plane-ranking functions). Bit planes as the selector were an
  alternative to the study's design, measured beside it.
- ``probe_rows``: per chunk, that many rows (with more candidates than a uniform 8-bit read
  of the point's bytes affords) are re-attended exactly under many allocations: every
  candidate page alone dropped or read at 6, 4 or 2 bits (keys and values, keys only,
  values only) against every candidate at 8 bits, and a menu of allocations at the point's
  key+value bytes (uniform 8, 6, 4, 2 bits; the 8/4 tiers; each in predicted and in oracle
  order; the allocation of the mass model, bits from ``mass^2 x noise(bits)``; the
  allocation of the measured single-page errors). Records the frame error of each, the
  fit of single-page error against page mass, and the bits per doubling of mass the
  measured-error allocation chooses.

Decode regime: ``prefill="dense"`` computes every call with more than one
query row exactly (eager math, in chunks of ``q_chunk`` rows: the softmax is per row), so a
generated answer's decode steps (one row each, the KV cache growing) are the only sparse
reads; ``"sparse"`` (the default) treats every row as a decode step (teacher forcing).
``sparse_tail`` (with ``prefill="dense"``): the last ``n`` rows of a
prefill call are read sparsely as well (each its own selection over the cache before it,
as decoding them one by one would): the question and answer header of a prompt whose
document was prefilled densely, so the first generated token already depends on the
sparse reads. ``dense_kernel="sdpa"``: the dense rows through torch's fused attention
(same math, other rounding) instead of eager math in row chunks.
``calib``: a directory of static scales written by an earlier run with ``calib_record``
(``layer<i>.pt``: per KV head the per-channel key absmax and the largest per-token value
scale, over every call of that run): the key scales and the value-scale unit are then fixed
from held-out data instead of the evaluated window, as a decoder writing int8 pages needs
(values that exceed the calibrated range clamp at 127; ``k_clip_frac`` counts them).
``probe_every``: the probe runs on every n-th call of a layer only. ``exact``: every call
is the eager reference in row chunks (the model's own bf16 keys and values, no pages): the
full-precision reference of a long-context run, which eager attention itself cannot hold
in memory at 16k tokens.

Clustered pages at long context (the study's main design, STARC centroids in place of the
Quest bound):

- ``centroid="int8"``: the centroids as the unit stores them (``units.scaled_page.
  centroid_int8``) and the pages ranked by the exact integer score of the int8 query frame
  against them (``centroid_score``), as the hardware ranks them (in earlier versions the
  integer centroids were dequantised and scored in float).
- ``cluster_at``: ``"segment"`` (the default, STARC's rule: every segment is clustered once
  it is complete; the open segment, at most ``segment`` tokens, is read at 8 bits) or
  ``"prefill"`` (the cache is clustered once, at prefill: the complete segments before the
  first row read sparsely, ``units.scaled_page.cluster_boundary``; every token after them,
  the decode steps' own included, is an unclustered tail read at 8 bits). Needs
  ``prefill="dense"``; the boundary is the first sparse row of a call with more than one
  row (``sparse_tail``) and stays for the single-row decode calls after it.
- ``budget`` = ``n`` (0: off): per fetch row the tier counts are fitted to the total bytes
  the Quest 8-bit read of ``n`` pages reads at that row (``quest_fetch_bytes``: its min/max
  metadata, ``n`` pages, the newest and the sink page), after this point's own always-read
  pages and its ranking metadata (``budget_tiers``): the tiers in order, each as many pages
  as fit, at most its count (``tiers="8:65536"`` reads as many 8-bit pages as fit). So
  points with other metadata (a centroid is ``D`` bytes per page, the min/max ``2 D``) or
  another always-read tail are matched on total bytes row by row. Float softmax,
  ``rank="meta"``, ``kv="kv"``, no fixed operand bits, no probe or mass statistics;
  page-local levels only on clustered pages (``2 D`` per page read).
- ``rank_stats`` on clustered pages: the centroid score's rank quality (``rq_*_cent``)
  beside the oracle's captured mass.
- Always-read pages and selected pages are counted apart (``tail_pages_per_fetch``,
  ``sink_pages_per_fetch``, ``sel_pages_per_fetch``, ``sel_k_bytes_per_fetch``,
  ``sel_v_bytes_per_fetch``); ``cluster_steps``: K-means assignment steps per segment
  (``block_topk.cosine_kmeans``, at most ``iters``), ``cluster_capped`` the share that used
  all ``iters``.

The fused frame (the engine's frame, ``units.spa_frame``): ``softmax="frame"`` (packed
clusters, int8 centroids, ``cluster_at="prefill"``, shared frames; allowed with ``budget``)
computes every row as the engine's frame does, ``units.spa_frame.attend_frame``: the
online base-2 softmax with one entry per page in the engine's order (sink, selected pages
ascending, the unclustered tail cut into pages of ``block`` tokens from the boundary; the
``online`` form keeps the tail as one entry). Against the float softmax the same pages
are read and only the softmax and the weighted sum change (the integer table, 8
fractional logit bits, floor shifts). ``check_rows`` sampled frames per call are
recomputed bit for bit by ``units.spa_golden_torch`` (``attend_frame``'s integers from the
policy's own int8 keys, values, scales, pages and centroids, on their device; tested
bit-exact against ``attend_frame``), or with ``check_with="image"`` written as a KV image
and recomputed by ``attend_frame`` from it alone; ``frame_hook`` (an attribute, set by
``tmi_studies.frames.collect_frames``) receives every frame. KV images (for the hook, a
capture or an engine) come from the torch writer (``units.spa_image_torch``) unless the
engine asks for another (``engine={"image": ...}``).

Traffic is counted per fetch from what the unit reads: per tier ``bits/2`` slices of
``T D / 2`` bytes (keys and values together), ``2 T`` bytes of value scales per page read,
metadata (``2 D`` per candidate page, ``D`` per candidate cluster block) on rows that need
a ranking (more candidates than the first tier holds), requests of at most 512 bytes. The
parent's byte statistics (8-bit blocks) are kept under ``full8_*``.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
from torch import nn

from torch_model_injector.attention import eager_attention, repeat_kv

from .block_topk import BlockTopKAttention, fake_quant, page_blocks
from .units import scaled_page as sp
from .units.spa_engine import TOTALS as ENGINE_TOTALS

_KV = ("kv", "k", "v")
_SOFT = ("float", "two_pass", "fixed_ref", "online", "frame")
_LEVELS = ("code", "page")
_CENTROID = ("float", "int8")
_BYTE_KEYS = ("k_bytes_per_fetch", "v_bytes_per_fetch", "meta_bytes_per_fetch",
              "kv_bytes_read", "transfer_ratio", "transfer_ratio_sparse_rows",
              "kv_bytes_per_token_kv_head", "dense_bytes_per_token_kv_head",
              "transfer_ratio_vs_shared_dense", "k_bytes_read", "v_bytes_read",
              "meta_bytes_read", "kv_bytes_read_sparse",
              "k_bytes_read_sparse", "meta_bytes_read_sparse", "k_bytes_per_fetch_sparse",
              "meta_bytes_per_fetch_sparse")
# kept under their names: kv_bytes_dense (the summary's layer weight), dense_shared_bytes
BURST = 512  #: bytes of a 16-beat AXI burst of 256-bit beats (the port's longest request)
SVMAX = 65535
_RANKS = ("meta", "oracle", "oracle_tier", "planes")
#: layer bands of the mass statistics (Llama-3.2-3B has 28 layers): early, middle, late
_BANDS = (("e", 0, 10), ("m", 10, 19), ("l", 19, 1 << 30))
#: candidate-count buckets of the mass statistics (lower bound; the last is open)
_CBUCKETS = (32, 64, 128, 256)
_TOPN = (1, 4, 8, 16, 32, 64)
_CAPN = (8, 16, 32, 64)
_RATIO_R = (3, 7, 15, 31, 63)
#: the mass statistics, each recorded overall, per layer band and per candidate bucket
_PM = ("pm_cand_mass", *(f"pm_top{n}" for n in _TOPN), "pm_eff_pages", "pm_eff_frac",
       *(f"pm_l2r_0_{r}" for r in _RATIO_R), "pm_spearman",
       *(f"pm_cap_pred_{n}" for n in _CAPN), *(f"pm_cap_oracle_{n}" for n in _CAPN),
       "pm_overlap_n8", "pm_tier_gap_pred", "pm_tier_gap_oracle", "pm_tier_gap_sel_oracle")
#: rank-quality statistics of the plane scores (``rank_stats``): scorers ``qb`` (the Quest
#: bound), ``qb4`` (the bound from min/max stored at 4 bits, rounded outward: half the
#: metadata bytes), ``qbc2`` (one min/max per two pages, the pair's bound for both: half the
#: metadata bytes), ``p1``/``p2`` (the top one or two key planes, truncated code), ``p1lv``/``p2lv``
#: (the same planes of page-local codes); two-stage ``2s<w>_<scorer>`` (the bound's top
#: ``w n``, then the scorer)
_RQ_SC = ("qb", "qb4", "qbc2", "p1", "p2", "p1lv", "p2lv")
_RQ_PL = (("p1", 1, False), ("p2", 2, False), ("p1lv", 1, True), ("p2lv", 2, True))
_RQ_W = (2, 4)
_RQ_SPLIT = (*(f"rq_sp_{v}" for v in _RQ_SC), *(f"rq_cap16_{v}" for v in _RQ_SC),
             "rq_cap16_oracle", *(f"rq_cap16_2s{w}_{v}" for w in _RQ_W for v, _, _ in _RQ_PL))
#: the centroid score's rank statistics on clustered pages (``rank_stats``)
_RQ_CL = ("rq_sp_cent", *(f"rq_{m}{n}_cent" for m in ("cap", "ov") for n in _CAPN))
_RQ = ("rq_ncand", *(f"rq_cap{n}_oracle" for n in _CAPN),
       *(f"rq_{m}{n}_{v}" for m in ("cap", "ov") for n in _CAPN for v in _RQ_SC),
       *(f"rq_{m}{n}_2s{w}_{v}" for m in ("cap", "ov") for n in _CAPN for w in _RQ_W
         for v, _, _ in _RQ_PL), *(f"rq_sp_{v}" for v in _RQ_SC))
_OE = ("oe_total", "oe_select", "oe_precision", "oe_keys", "oe_values")
#: the probe's menu of allocations at the point's key+value bytes (``o`` = oracle order)
_MENU = ("own", "u8", "u6", "u4", "u2", "t84", "u8o", "u6o", "u4o", "t84o", "mdl", "add")
_POPS = (("kv", (0, 2, 4, 6)), ("k", (2, 4, 6)), ("v", (2, 4, 6)))
_PR = (*(f"pr_err_{a}" for a in _MENU), "pr_err_own_additive", "pr_add_bits_slope",
       "pr_add_bits_read", "pr_mdl_bits_slope",
       *(f"pr_slope_{op}_b{b}" for op, bs in _POPS for b in bs),
       *(f"pr_noise_{op}_b{b}" for op, bs in _POPS for b in bs))


def _extend_blocks(b, s: int, blk: int):
    """Blocks of the first positions of a cache, extended to ``s`` positions that belong to
    no block (``cluster_at="prefill"``: the unclustered tail)."""
    import dataclasses

    h, c = b.blk_of.shape
    if c >= s:
        return b
    dev, nb, pad = b.blk_of.device, b.nbk, s - c
    tail = torch.arange(pad, device=dev).expand(h, pad)
    return dataclasses.replace(
        b, blk_of=torch.cat([b.blk_of, torch.full_like(tail, nb)], 1),
        off_of=torch.cat([b.off_of, torch.zeros_like(tail)], 1),
        row_of=torch.cat([b.row_of, nb * blk + tail], 1))


def _suffixes() -> tuple[str, ...]:
    return ("", *(f"_{b}" for b, _, _ in _BANDS), *(f"_c{c}" for c in _CBUCKETS))


class ScaledPageAttention(BlockTopKAttention):
    """Block-sparse attention with per-page precision tiers from the selection rank."""

    name = "scaled_page_attention"
    summable_stats = ("sp_fetches", "sp_kv_head_tokens", "sp_meta_bytes", "sp_scale_bytes",
                      "sp_requests", "sp_dense_ref_bytes", "sp_k_bytes", "sp_v_bytes",
                      "sp_level_bytes", "sp_plane_bytes", "sp_tail_pages", "sp_sink_pages",
                      "sp_sel_pages", "sp_sel_k_bytes", "sp_sel_v_bytes", "sp_budget_bytes",
                      *(f"sp_blocks_b{b}" for b in sp.BITS),
                      *(f"sp_k_bytes_b{b}" for b in sp.BITS),
                      *(f"sp_v_bytes_b{b}" for b in sp.BITS),
                      "checked_frames", "check_mismatches", "ref_violations", "den_zero_rows",
                      "pr_rows", "engine_frames_sent")
    max_stats = (*BlockTopKAttention.max_stats, "online_rel_diff_max", "ref_slack_log2_max",
                 "two_pass_float_err_max", "online_float_err_max",
                 # the run's engine totals (every layer reports the same: one engine)
                 "engine_calls", "engine_frames", "engine_mismatches", "engine_golden_checked",
                 "engine_bytes_read", "engine_requests", "engine_cycles",
                 "engine_image_bytes", "engine_images_compared", "engine_policy_calls",
                 "engine_fit_splits",
                 *ENGINE_TOTALS)
    weight_stat = "kv_bytes_dense"  # the parent's dense 8-bit bytes, kept under its name
    MIN_CAND = 32  #: rows of the mass and output-error statistics: at least this many candidates
    headline_stats = ("mass_captured", "bytes_per_token_kv_head", "ratio_vs_shared_dense")
    record_stats = {
        "bytes_per_token_kv_head": "bytes", "dense_ref_bytes_per_token_kv_head": "bytes",
        "ratio_vs_shared_dense": "ratio", "bytes_per_fetch": "bytes",
        "k_bytes_per_fetch": "bytes", "v_bytes_per_fetch": "bytes",
        "meta_bytes_per_fetch": "bytes", "scale_bytes_per_fetch": "bytes",
        "level_bytes_per_fetch": "bytes", "plane_bytes_per_fetch": "bytes",
        "request_rounds": "count",
        "requests_per_fetch": "count", "bytes_per_request": "bytes",
        "requests": "count", "beats_per_request": "beats", "bytes_read": "bytes",
        **{f"kv_bytes_b{b}_per_fetch": "bytes" for b in sp.BITS},
        **{f"blocks_b{b}_per_fetch": "count" for b in sp.BITS},
        "mass_captured": "fraction", "weight_tv_vs_8bit": "fraction",
        "low_tier_weight": "fraction", "low_tier_weight_8bit": "fraction",
        "logit_err_mean_b4": "1", "logit_err_rms_b4": "1",
        "logit_err_mean_b2": "1", "logit_err_rms_b2": "1",
        "ref_slack_log2": "1", "exp_zero_frac": "fraction", "check_mismatches": "count",
        "checked_frames": "count", "online_rel_diff_max": "1", "ref_violations": "count",
        "two_pass_float_err_max": "1", "online_float_err_max": "1",
        "den_zero_rows": "count", "k_clip_frac": "fraction",
        **{f"{k}{s}": "1" for k in _PM for s in _suffixes()},
        **{f"{k}{s}": "1" for k in _OE for s in ("", *(f"_{b}" for b, _, _ in _BANDS))},
        **{k: "1" for k in _PR}, "pr_rows": "count",
        **{k: "1" for k in _RQ},
        **{k: "1" for k in _RQ_CL},
        **{f"rq_{m}_cent{s}": "1" for m in ("sp", "cap16") for s in _suffixes() if s},
        "tail_pages_per_fetch": "count", "sink_pages_per_fetch": "count",
        "sel_pages_per_fetch": "count", "sel_k_bytes_per_fetch": "bytes",
        "sel_v_bytes_per_fetch": "bytes", "budget_bytes_per_fetch": "bytes",
        "budget_over_rows": "fraction", "cluster_steps": "count",
        "cluster_capped": "fraction", "cluster_steps_max": "count",
        **{f"{k}{s}": "1" for k in _RQ_SPLIT for s in _suffixes() if s},
    }

    def __init__(
        self,
        tiers: str = "8:16",
        mode: str = "page",
        block: int = 16,
        gqa: str = "shared",
        kv: str = "kv",
        repr: str = "twos",  # noqa: A002
        pad: float = 0.5,
        zero_filter: bool = False,
        softmax: str = "float",
        exp_w: int = 16,
        exp_f: int = 6,
        sink_block: bool = True,
        cluster_fit: str = "packed",
        cluster_meta: str = "block",
        segment: int = 64,
        clusters: int = 4,
        iters: int = 16,
        seed: int = 0,
        check_rows: int = 2,
        q_chunk: int = 256,
        key_levels: str = "code",
        centroid: str = "float",
        rank: str = "meta",
        key_bits: int = 0,
        value_bits: int = 0,
        mass_stats: bool = False,
        probe_rows: int = 0,
        probe_every: int = 1,
        rank_stats: bool = False,
        rank_planes: int = 1,
        rank_widen: int = 2,
        prefill: str = "sparse",
        sparse_tail: int = 0,
        dense_kernel: str = "eager",
        calib: str = "",
        calib_record: str = "",
        exact: bool = False,
        budget: int = 0,
        cluster_at: str = "segment",
        capture: dict[str, Any] | None = None,
        engine: dict[str, Any] | None = None,
        check_with: str = "torch",
    ) -> None:
        tl = sp.parse_tiers(tiers)
        if engine is not None and softmax != "frame":
            raise ValueError("engine: the fused-frame engine computes softmax='frame' frames")
        if capture is not None and softmax != "frame":
            raise ValueError("capture: operator-frame captures need softmax='frame' (the "
                             "engine's integers)")
        if cluster_at not in ("segment", "prefill") or (
                cluster_at == "prefill" and (mode != "cluster" or prefill != "dense")):
            raise ValueError("cluster_at: 'segment', or 'prefill' (clustered pages, "
                             "prefill='dense')")
        if budget < 0:
            raise ValueError("budget >= 0 (pages of the Quest 8-bit read; 0: off)")
        if budget and (rank != "meta" or kv != "kv" or key_bits or value_bits
                       or softmax not in ("float", "frame") or probe_rows or mass_stats
                       or (key_levels == "page" and mode != "cluster")):
            raise ValueError("budget: float or frame softmax, rank='meta', kv='kv', no "
                             "key_bits / "
                             "value_bits, no probe or mass statistics, page-local levels "
                             "only on clustered pages")
        if rank not in _RANKS:
            raise ValueError(f"rank must be one of {_RANKS}")
        if rank == "planes" and (mode != "page" or rank_planes not in (1, 2)
                                 or rank_widen < 0 or kv != "kv"):
            raise ValueError("rank='planes': page mode, kv='kv', rank_planes 1 or 2, "
                             "rank_widen >= 0 (0: every candidate)")
        for nm, b in (("key_bits", key_bits), ("value_bits", value_bits)):
            if b and b not in sp.BITS:
                raise ValueError(f"{nm}: 0 (the tier's bits) or one of {sp.BITS}")
        if (key_bits or value_bits) and kv != "kv":
            raise ValueError("key_bits / value_bits set the operands apart already: kv='kv'")
        if probe_rows < 0 or probe_every < 1:
            raise ValueError("probe_rows >= 0, probe_every >= 1")
        if prefill not in ("sparse", "dense"):
            raise ValueError("prefill must be 'sparse' or 'dense'")
        if sparse_tail < 0 or (sparse_tail and prefill != "dense"):
            raise ValueError("sparse_tail >= 0, and only with prefill='dense' (with 'sparse' "
                             "every row is read sparsely already)")
        if dense_kernel not in ("eager", "sdpa"):
            raise ValueError("dense_kernel must be 'eager' or 'sdpa'")
        if calib and calib_record:
            raise ValueError("calib (read static scales) or calib_record (write them)")
        if kv not in _KV:
            raise ValueError(f"kv must be one of {_KV}")
        if repr not in sp.REPRS:
            raise ValueError(f"repr must be one of {sp.REPRS}")
        if softmax not in _SOFT:
            raise ValueError(f"softmax must be one of {_SOFT}")
        if key_levels not in _LEVELS:
            raise ValueError(f"key_levels must be one of {_LEVELS}")
        if centroid not in _CENTROID or (centroid != "float" and mode != "cluster"):
            raise ValueError(f"centroid one of {_CENTROID}, and not float only for clusters")
        if centroid == "int8" and cluster_meta == "max":
            raise ValueError("centroid='int8' scores one int8 vector per page: cluster_meta "
                             "'block' or 'owner'")
        if mode not in ("page", "cluster"):
            raise ValueError("scaled_page_attention reads pages: mode page or cluster")
        if mode == "cluster" and cluster_fit not in ("packed", "split"):
            raise ValueError("clusters on pages: cluster_fit packed or split")
        if softmax == "frame" and (
                mode != "cluster" or cluster_fit != "packed" or centroid != "int8"
                or cluster_at != "prefill" or gqa != "shared" or kv != "kv" or zero_filter
                or rank != "meta" or key_bits or value_bits or probe_rows or block % 4):
            raise ValueError("softmax='frame' (the fused frame, units.spa_frame) is defined "
                             "for packed clusters with int8 centroids clustered at prefill, "
                             "gqa='shared', kv='kv', rank='meta', no zero filter, no fixed "
                             "operand bits or probe")
        if check_with not in ("torch", "image"):
            raise ValueError("check_with: 'torch' (the plain-tensor golden, "
                             "units.spa_golden_torch) or 'image' (attend_frame from the image)")
        if softmax == "fixed_ref" and mode != "page":
            raise ValueError("fixed_ref needs an upper bound per page: the Quest min/max "
                             "metadata of mode page (a centroid bounds nothing)")
        if not 0.0 <= pad <= 1.0:
            raise ValueError("pad is a fraction of the truncated range, in [0, 1]")
        if not (1 <= exp_f <= sp.FY and 4 <= exp_w <= 24):
            raise ValueError("exp_f in 1..8 table index bits, exp_w in 4..24")
        super().__init__(mode=mode, blocks=sum(n for _, n in tl), block=block, gqa=gqa,
                         cluster_fit=cluster_fit if mode == "cluster" else "split",
                         segment=segment, clusters=clusters, iters=iters, seed=seed,
                         backend="float", check_rows=check_rows, q_chunk=q_chunk,
                         sink_block=sink_block,
                         cluster_meta=cluster_meta if mode == "cluster" else "block")
        if mode == "cluster" and cluster_fit == "packed" and segment % block:
            raise ValueError("packed clusters need segment to be a multiple of block")
        # the user-facing configuration (provenance and labels): every knob, tiers a string
        self.config = {"tiers": ",".join(f"{b}:{n}" for b, n in tl), "mode": mode,
                       "block": block, "gqa": gqa, "kv": kv, "repr": repr, "pad": pad,
                       "zero_filter": bool(zero_filter), "softmax": softmax,
                       "sink_block": bool(sink_block), "seed": seed}
        if softmax != "float":
            self.config.update(exp_w=exp_w, exp_f=exp_f)
        if softmax == "online":  # the online form runs in the loop (recorded in labels)
            self.config["in_loop"] = "online"
        # non-default options only: the labels of the points without them stay as they were
        if key_levels != "code":
            self.config["key_levels"] = key_levels
        if centroid != "float":
            self.config["centroid"] = centroid
        if rank != "meta":
            self.config["rank"] = rank
        if rank == "planes":
            self.config.update(rank_planes=int(rank_planes), rank_widen=int(rank_widen))
        if key_bits:
            self.config["key_bits"] = int(key_bits)
        if value_bits:
            self.config["value_bits"] = int(value_bits)
        if mass_stats:
            self.config["mass_stats"] = True
        if probe_rows:
            self.config["probe_rows"] = int(probe_rows)
        if probe_every != 1:
            self.config["probe_every"] = int(probe_every)
        if rank_stats:
            self.config["rank_stats"] = True
        if prefill != "sparse":
            self.config["prefill"] = prefill
        if sparse_tail:
            self.config["sparse_tail"] = int(sparse_tail)
        if dense_kernel != "eager":
            self.config["dense_kernel"] = dense_kernel
        if calib:
            self.config["calib"] = calib
        if calib_record:
            self.config["calib_record"] = calib_record
        if exact:
            self.config["exact"] = True
        if budget:
            self.config["budget"] = int(budget)
        if cluster_at != "segment":
            self.config["cluster_at"] = cluster_at
        if check_with != "torch":
            self.config["check_with"] = check_with
        if mode == "cluster":
            self.config.update(cluster_fit=cluster_fit, cluster_meta=cluster_meta,
                               segment=segment, clusters=clusters)
        self.tiers = tl
        self.kvmode, self.repr, self.pad, self.zf = kv, repr, float(pad), bool(zero_filter)
        self.softmax, self.exp_w, self.exp_f = softmax, int(exp_w), int(exp_f)
        self.n_first = tl[0][1]
        self.key_levels, self.centroid = key_levels, centroid
        self.rank, self.key_bits, self.value_bits = rank, int(key_bits), int(value_bits)
        self.mass_stats, self.probe_rows = bool(mass_stats), int(probe_rows)
        self.rank_stats = bool(rank_stats)
        self.rank_planes, self.rank_widen = int(rank_planes), int(rank_widen)
        self._prng = np.random.default_rng(seed + 7)  # the probe's rows (not check_rows')
        self.probe_every, self.prefill = int(probe_every), prefill
        self.sparse_tail = int(sparse_tail)
        self.dense_kernel = dense_kernel
        self.calib, self.calib_record = calib, calib_record
        self._calib: dict[str, torch.Tensor] | None = None  # loaded on the first call
        self._rec: dict[str, torch.Tensor] = {}
        self._ncall = 0
        self.exact = bool(exact)
        self.budget, self.cluster_at = int(budget), cluster_at
        self.check_with = check_with
        self._boundary: int | None = None  # cluster_at="prefill": the first decode position
        #: key+value bytes of the point in quarter-page units (a 2-bit page is 1, an 8-bit 4)
        self.units = sum(b // 2 * n for b, n in tl)
        self._cur: dict[str, Any] = {}
        #: ``softmax="frame"``: called with every frame (``units.spa_frame.Frame``) of every
        #: call when set (``tmi_studies.frames.collect_frames`` sets it); not config
        self.frame_hook: Any = None
        self.frame_model: str | None = None
        self.frame_kv_heads: Any = None  # a container of KV heads to hand over (None: all)
        #: ``capture``: operator-frame captures of chosen layers, heads and rows, one file
        #: per layer and call (``frames.CaptureWriter``); not part of ``config``
        self._capture: Any = None
        if capture is not None:
            from .frames import CaptureWriter

            self._capture = CaptureWriter(capture)
        #: ``engine``: every frame computed by the fused-frame engine through the operator
        #: runtime and the model continued with its integers (``units.spa_engine``); not
        #: part of ``config`` (the numbers are the policy's, or the call raises)
        self.engine_spec = dict(engine) if engine is not None else None
        self._engine: Any = None
        self._engine_key: str | None = None
        #: frames this policy (its layer) handed to the engine in this run: the document's
        #: engine count must be the sum over the run's layers (``engine_frames_sent``)
        self._engine_sent = 0
        if engine is not None:
            from .units import spa_engine

            # the table is checked here (a spec's validation builds the policy); the engine
            # is taken when the policy is injected (``prepare``) and given back at
            # ``restore``, so a policy that is only validated holds no engine and the
            # engine's counts are one run's
            spa_engine.FrameEngine(dict(engine))

    # ------------------------------------------------------------------ per call
    def attention(self, module, query, key, value, attention_mask, *, scaling, dropout=0.0,
                  **kw):
        if self.engine_spec is not None and self._engine_key is None:
            raise RuntimeError("scaled_page_attention with engine=: called before prepare "
                               "(or after restore); its frames would not reach the engine")
        if self._engine is not None:  # engine batch "forward": a new forward may begin
            self._engine.begin_call(self.layer)
        try:
            out = self._attention(module, query, key, value, attention_mask,
                                  scaling=scaling, dropout=dropout, **kw)
        finally:
            if self._capture is not None:
                self._capture.flush(dict(self.config))
        if self._engine is not None:  # engine batch "forward": the forward may be complete
            self._engine.end_call(self.layer)
        return out

    def _attention(self, module, query, key, value, attention_mask, *, scaling, dropout=0.0,
                   **kw):
        groups = query.shape[1] // key.shape[1]
        self._ncall += 1
        if self.calib_record:
            self._record_scales(key[0], value[0])
        lq = query.shape[2]
        if self.exact:  # the eager reference on every call, decode rows included
            tail = 0
        elif self.prefill == "dense" and lq > 1:
            tail = min(self.sparse_tail, lq)
        else:
            tail = lq
        kvl = key.shape[2]
        if lq > 1 or self._boundary is None or self._boundary > kvl - 1:
            self._boundary = kvl - tail if lq > 1 else kvl - 1
        if tail == 0:
            return self._dense(module, query, key, value, attention_mask, scaling, dropout,
                               key.shape[2] - lq)
        if tail < lq:  # sparse_tail: the first rows dense, the last ``tail`` rows sparse
            head = lq - tail
            m = None if attention_mask is None else attention_mask[:, :, :head]
            out_h, _ = self._dense(module, query[:, :, :head], key, value, m, scaling,
                                   dropout, key.shape[2] - lq)
            m = None if attention_mask is None else attention_mask[:, :, head:]
            out_t, _ = self._sparse(module, query[:, :, head:], key, value, m, scaling,
                                    dropout, groups, **kw)
            return torch.cat([out_h, out_t], dim=1), None
        return self._sparse(module, query, key, value, attention_mask, scaling, dropout,
                            groups, **kw)

    def _sparse(self, module, query, key, value, attention_mask, scaling, dropout, groups,
                **kw):
        """Every row of ``query`` (the last rows of the cache) read sparsely."""
        self._cur = self._stored(key[0], value[0], groups)
        self._cur["rows_total"] = int(query.shape[2])  # the call's sparse rows (capture)
        try:
            return super().attention(module, query, key, value, attention_mask,
                                     scaling=scaling, dropout=dropout, **kw)
        finally:
            self._cur = {}

    def _dense(self, module, query, key, value, attention_mask, scaling, dropout, first=None):
        """``prefill="dense"``: the eager reference row chunk by row chunk (exact).
        ``dense_kernel="sdpa"``: the same attention through torch's fused
        ``scaled_dot_product_attention`` (one call; causal from position ``first``, the
        position of the first query row): the same math with other rounding, much faster
        on long prompts; every spec of a sweep then shares it."""
        self._add("dense_prefill_rows", float(query.shape[2]))
        if self.dense_kernel == "sdpa":
            return self._sdpa(module, query, key, value, attention_mask, scaling, first), None
        outs = []
        for lo in range(0, query.shape[2], self.q_chunk):
            hi = min(lo + self.q_chunk, query.shape[2])
            m = None if attention_mask is None else attention_mask[:, :, lo:hi]
            outs.append(eager_attention(module, query[:, :, lo:hi], key, value, m,
                                        scaling=scaling, dropout=dropout)[0])
        return torch.cat(outs, dim=1), None

    @staticmethod
    def _sdpa(module, query, key, value, attention_mask, scaling, first):
        """Fused attention, output ``(batch, q_len, heads, dim)`` as ``eager_attention``'s.
        Rows that start at position 0 use the kernel's causal mask; others the given one."""
        groups = query.shape[1] // key.shape[1]
        k, v = repeat_kv(key, groups), repeat_kv(value, groups)
        if first == 0:
            o = nn.functional.scaled_dot_product_attention(query, k, v, is_causal=True,
                                                           scale=scaling)
        else:
            o = nn.functional.scaled_dot_product_attention(query, k, v,
                                                           attn_mask=attention_mask,
                                                           scale=scaling)
        return o.transpose(1, 2).contiguous()

    def _record_scales(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """``calib_record``: running per-channel key absmax and largest per-token value
        scale per KV head over every call (written by ``restore``)."""
        ka = k.float().abs().amax(1)  # (KVH, D)
        va = (v.float().abs().amax(2) / sp.QMAX).amax(1)  # (KVH,)
        for nm, t in (("k_absmax", ka), ("sv_max", va)):
            self._rec[nm] = t if nm not in self._rec else torch.maximum(self._rec[nm], t)

    def prepare(self, module: nn.Module) -> None:
        super().prepare(module)
        if self.engine_spec is not None and self._engine_key is None:
            from .units import spa_engine

            self._engine_key, self._engine = spa_engine.acquire(dict(self.engine_spec))
            self._engine_stats = None
            self._engine_sent = 0
            self._engine.register(self.layer)  # batch "forward": the layers a forward reaches

    def restore(self, module: nn.Module) -> None:
        super().restore(module)
        if self._engine_key is not None:
            from .units import spa_engine

            key, self._engine_key = self._engine_key, None
            try:
                self._engine.flush()  # batch "forward": the last forward's kept frames
            finally:  # a failed last call still gives the engine back (no claim is left)
                try:
                    self._engine.unregister(self.layer)
                    if not self._engine.layers:  # the last injected layer: the card memory
                        self._engine.close()  # goes back now
                    self._engine_stats = self._engine.totals()
                    self._engine_identity = dict(self._engine.identity)
                finally:  # even when closing the session raises
                    spa_engine.release(key)
        if self.calib_record and self._rec:
            from pathlib import Path

            d = Path(self.calib_record)
            d.mkdir(parents=True, exist_ok=True)
            torch.save({k: t.cpu() for k, t in self._rec.items()}, d / f"layer{self.layer}.pt")

    def _static_scales(self, device) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not self.calib:
            return None
        if self._calib is None:
            from pathlib import Path

            f = Path(self.calib) / f"layer{self.layer}.pt"
            if not f.is_file():
                raise FileNotFoundError(f"calib: {f} missing (run calib_record first)")
            self._calib = torch.load(f, map_location="cpu")
        ka = self._calib["k_absmax"].to(device)
        sk = (ka / sp.QMAX).clamp_min(1e-8)[:, None, :]  # (KVH, 1, D)
        sigma = (self._calib["sv_max"].to(device) / SVMAX).clamp_min(1e-12)[:, None, None]
        return sk, sigma

    def _levels(self, which: str) -> tuple[int, ...]:
        if self.probe_rows:  # the probe reads every page at every precision
            return tuple(sorted(sp.BITS, reverse=True))
        tiered = self.kvmode == "kv" or self.kvmode == which
        lv = {8, *(b for b, n in self.tiers if n)} if tiered else {8}
        fixed = self.key_bits if which == "k" else self.value_bits
        if fixed:
            lv = {8, fixed}
        return tuple(sorted(lv, reverse=True))

    def _opbits(self, b: int) -> tuple[int, int]:
        """Key and value bits of a selected page of tier ``b``."""
        kb = self.key_bits or (b if self.kvmode in ("kv", "k") else 8)
        vb = self.value_bits or (b if self.kvmode in ("kv", "v") else 8)
        return kb, vb

    # ------------------------------------------------------------------ clustered pages
    def _blocks(self, key: torch.Tensor, steps: list | None = None):
        """The parent's blocks; ``cluster_at="prefill"``: only the segments complete before
        the boundary are clustered, every later position is in no page (the tail).
        Records the K-means steps of the segments clustered."""
        steps = [] if self.mode == "cluster" else None
        if self.mode == "cluster" and self.cluster_at == "prefill":
            s = key.shape[1]
            c = min(sp.cluster_boundary(int(self._boundary or 0), self.segment), s)
            b = _extend_blocks(super()._blocks(key[:, :c], steps), s, self.blk)
        else:
            b = super()._blocks(key, steps)
        if steps:
            st = torch.cat([t.flatten() for t in steps]).double()
            if st.numel():
                self._mean("cluster_steps", st)
                self._max("cluster_steps_max", st.max())
                self._mean("cluster_capped", (st >= max(1, self.iters)).double())
        return b

    def _dense_start(self, pos: torch.Tensor, usize: int) -> torch.Tensor:
        """First position of the always-read range of each row ``(L,)``: the current unit
        (page or segment), or with ``cluster_at="prefill"`` the clustering boundary."""
        d = (pos // usize) * usize
        if self.cluster_at == "prefill":
            d = d.clamp_max(sp.cluster_boundary(int(self._boundary or 0), self.segment))
        return d

    def _always(self, pos: torch.Tensor, usize: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Always-read pages of each row ``(L,)``: the newest pages (``units.scaled_page.
        tail_pages``) and the sink page (once it is complete and not inside the tail)."""
        ds = self._dense_start(pos, usize)
        n_dense = (-(-(pos + 1 - ds) // self.blk)).double()
        if not self.sink_block:
            return n_dense, torch.zeros_like(n_dense)
        if self.cluster_at == "prefill":
            return n_dense, (ds >= self.blk).double()
        return n_dense, (pos >= usize).double()

    def _fit_budget(self, r, pos, blocks, groups) -> dict[str, Any]:
        """``budget``: per fetch row the tier counts within the total bytes of the Quest
        8-bit read of ``budget`` pages at that row (``units.scaled_page.quest_fetch_bytes``,
        ``budget_tiers``), the selection cut to them."""
        dim, blk = self._dim, self.blk
        page8 = float(sp.page_bytes(blk, dim, 8))
        full = pos // blk
        skq = ((full >= 1) if self.sink_block else torch.zeros_like(full, dtype=torch.bool)
               ).double()
        ncq = full.double() - skq
        n = float(self.budget)
        bq = torch.where(ncq > n, 2 * dim * ncq + (n + 1 + skq) * page8,
                         (ncq + 1 + skq) * page8)
        n_dense, n_sink = self._always(pos, blocks.usize)
        room = bq - (n_dense + n_sink) * page8  # (L,)
        lv = 2 * dim if self.key_levels == "page" else 0
        costs = [float(sp.page_bytes(blk, dim, b) + lv) for b, _ in self.tiers]
        meta = 2 * dim if self.mode == "page" else dim
        nc = r["n_cand"].double()
        if nc.dim() == 1:
            nc = nc[None].expand(r["x"], -1)

        def fit(avail: torch.Tensor) -> torch.Tensor:
            out, left = [], avail
            for (_, cnt), cst in zip(self.tiers, costs, strict=True):
                k = torch.floor(left / cst).clamp(0, cnt)
                k = torch.where(left > 0, k, torch.zeros_like(k))
                out.append(k)
                left = left - k * cst
            return torch.stack(out, -1)

        free = fit(room[None].expand_as(nc))
        unr = nc <= free[..., 0]
        avail = room[None] - meta * nc
        counts = torch.where(unr[..., None], free, fit(avail))
        self._mean("budget_over_rows", ((avail < 0) & ~unr).double())
        self._add("sp_budget_bytes", bq[None].expand_as(nc).sum())
        out = self._reselect(r, r["score"], blocks, groups, counts.sum(-1))
        out["counts"] = counts
        return out

    def _tiers_of(self, r: dict[str, Any], last: bool = False) -> list:
        """The tiers of a chunk: ``(bits, count)`` with the row's counts under ``budget``
        (``(X, L)``, with ``last`` ``(X, L, 1)``)."""
        if "counts" not in r:
            return list(self.tiers)
        c = r["counts"]
        return [(b, c[..., i:i + 1] if last else c[..., i])
                for i, (b, _) in enumerate(self.tiers)]

    def _stored(self, k: torch.Tensor, v: torch.Tensor, groups: int) -> dict[str, Any]:
        """What the cache holds, as the unit reads it back at every precision used."""
        vi, sv = fake_quant(v.float(), dim=2, qmax=sp.QMAX)  # per token (KVH, S, 1)
        static = self._static_scales(k.device)
        if static is None:  # calibrated on the evaluated window itself (phase 1)
            ki, sk = fake_quant(k.float(), dim=1, qmax=sp.QMAX)  # (KVH, S, D), (KVH, 1, D)
            sigma = sv.amax(1, keepdim=True) / SVMAX  # per KV head: the 16-bit scale's unit
        else:  # static scales from held-out data: out-of-range keys clamp
            sk, sigma = static
            kr = torch.round(k.float() / sk)
            self._mean("k_clip_frac", (kr.abs() > sp.QMAX).double())
            ki = kr.clamp_(-sp.QMAX, sp.QMAX)
        sv16 = torch.round(sv / sigma).clamp_(1, SVMAX)
        args = (self.repr, self.pad, self.zf)
        kb = {b: sp.truncate_torch(ki, b, *args) for b in self._levels("k")}
        vb = {b: sp.truncate_torch(vi, b, *args) for b in self._levels("v")}
        if self.key_levels == "code":  # page levels: the keys are read once the pages exist
            self._key_err(kb, ki)
        for b in vb:
            if b < 8:
                self._mean(f"val_err_b{b}", vb[b] - vi)
                self._mean(f"val_err2_b{b}", (vb[b] - vi) ** 2)
        cur = {"ki": ki, "sk": sk, "kb": kb, "vb": vb, "sv16": sv16, "sigma": sigma}
        if self.mode == "page":
            cur["meta_int"] = page_blocks(ki, self.blk).meta  # (KVH, nbk, 2, D) exact ints
            if self.softmax == "fixed_ref":  # running min/max of the newest page (decode)
                s, d = ki.shape[1], ki.shape[2]
                nb = -(-s // self.blk)
                kp = nn.functional.pad(ki, (0, 0, 0, nb * self.blk - s))
                kp = kp.view(ki.shape[0], nb, self.blk, d)
                cur["run_max"] = kp.cummax(2).values.reshape(ki.shape[0], -1, d)[:, :s]
                cur["run_min"] = kp.cummin(2).values.reshape(ki.shape[0], -1, d)[:, :s]
        return cur

    def _key_err(self, kb: dict[int, torch.Tensor], ki: torch.Tensor) -> None:
        for b in kb:
            if b < 8:
                self._mean(f"key_err_b{b}", kb[b] - ki)
                self._mean(f"key_err2_b{b}", (kb[b] - ki) ** 2)

    def _page_levels(self, blocks) -> None:
        """``key_levels="page"``: the keys below 8 bits as read from page-local codes. A
        page's min/max are those of the int8 keys it holds (its Quest metadata in page
        mode); tokens of no page (the open segment) are only ever read at 8 bits."""
        c = self._cur
        ki = c["ki"]
        lo_t, hi_t = self._token_levels(blocks)
        for b in list(c["kb"]):
            if b < 8:
                c["kb"][b] = sp.truncate_levels_torch(ki, b, lo_t, hi_t, self.pad)
        self._key_err(c["kb"], ki)
        c["levels_done"] = True

    def _token_levels(self, blocks) -> tuple[torch.Tensor, torch.Tensor]:
        """Per token the per-channel min and max of the int8 keys of its page ``(KVH, S,
        D)``; a token of no page holds its own key as both (cached per call)."""
        c = self._cur
        if "lv_t" in c:
            return c["lv_t"]
        ki = c["ki"]
        kvh, _, d = ki.shape
        nb = blocks.nbk
        none = blocks.blk_of >= nb
        idx = blocks.blk_of.clamp_max(nb)[..., None].expand(-1, -1, d)
        lo = torch.full((kvh, nb + 1, d), math.inf, device=ki.device).scatter_reduce(
            1, idx, ki, "amin")
        hi = torch.full((kvh, nb + 1, d), -math.inf, device=ki.device).scatter_reduce(
            1, idx, ki, "amax")
        c["lv_t"] = (torch.where(none[..., None], ki, lo.gather(1, idx)),
                     torch.where(none[..., None], ki, hi.gather(1, idx)))
        return c["lv_t"]

    # ------------------------------------------------------------------ one chunk
    def _float_chunk(self, module, q, key, value, allowed, scaling, dropout, first, groups,
                     blocks):
        c = self._cur
        if self.key_levels == "page" and "levels_done" not in c:
            self._page_levels(blocks)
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
        # the query as the operator holds it: key scales folded in, int8 per vector/frame
        skh = repeat_kv(c["sk"][None], groups)[0]  # (H, 1, D)
        qh, sq = self._fq_query(q[0].float() * skh, groups, sp.QMAX)
        qi = torch.round(qh / sq)  # (H, L, D) int8 values
        qsel = qi * sq / skh
        kreal = c["ki"] * c["sk"]
        meta = None
        if self.mode == "page":
            mi = c["meta_int"]
            meta = mi * c["sk"][:, None]  # the real values of the integer min/max
        else:
            meta = blocks.meta
        qrank = qsel
        if self.mode == "cluster" and self.centroid == "int8":
            # the int8 centroids as the unit stores them (one scale per KV head in the key
            # integer domain, units.scaled_page.centroid_int8), ranked by the exact integer
            # score of the int8 query frame (centroid_score)
            meta, _ = fake_quant(meta / c["sk"], dim=(1, 2), qmax=sp.QMAX)
            qrank = qi
            c["cent_int"] = meta
        c["blocks"] = blocks
        r = self._select(qrank, kreal, pos, blocks, groups, meta, p_dense)
        if self.cluster_at == "prefill":  # the unclustered tail after the boundary
            ds = self._dense_start(pos, blocks.usize)
            dense = (j[None] >= ds[:, None]) & (j[None] <= pos[:, None])
            if self.sink_block:
                dense |= (j[None] < self.blk) & (ds[:, None] >= self.blk)
            r["dense"] = dense
        if self.budget:
            r = self._fit_budget(r, pos, blocks, groups)
        # exact integer scores per precision (the token's own are picked further down)
        s_lv = {b: qi @ repeat_kv(kk[None], groups)[0].transpose(1, 2)
                for b, kk in c["kb"].items()}
        lscale = sq * scaling  # (H, L, 1) real logit per integer score
        if self.rank == "planes":
            r = self._plane_select(r, qi, lscale, causal, groups, blocks, s_lv[8])
        pm = None
        if self.rank != "meta" or self.mass_stats or self.probe_rows or self.rank_stats:
            pm = self._page_mass(p_dense, blocks, groups, r)
        r_meta = r
        if self.rank in ("oracle", "oracle_tier"):
            r = self._oracle(r, pm, blocks, groups)
        x, shared = r["x"], r["shared"]
        # tiers: rank of every candidate block, bits of its tier, per token
        score, cand = r["score"], r["cand"]
        nbk = score.shape[-1]
        order = score.sort(dim=-1, descending=True, stable=True).indices
        rank = torch.empty_like(order).scatter_(
            -1, order, torch.arange(nbk, device=dev).expand_as(order).contiguous())
        bblk = sp.tier_of_rank_torch(rank, self._tiers_of(r, last=True)) * cand  # (X, L, nbk)
        bbits = nn.functional.pad(bblk, (0, 1))
        bo = blocks.blk_of if x == blocks.blk_of.shape[0] else repeat_kv(
            blocks.blk_of[None, :, :, None], groups)[0, :, :, 0]
        tb = bbits.gather(-1, bo[:, None, :].expand(x, lq, s))
        tb = torch.where(r["sel"], tb, torch.zeros_like(tb))
        tb = torch.where(r["dense"][None], torch.full_like(tb, 8), tb)
        tbh = tb[:, None].expand(-1, groups, -1, -1).reshape(h, lq, s) if shared else tb
        att = (tbh > 0) & causal[None]
        tbh = torch.where(att, tbh, torch.zeros_like(tbh)).to(torch.int8)  # 1 byte per slot
        eight = (att * 8).to(torch.int8)
        kbits = tbh if self.kvmode in ("kv", "k") else eight
        vbits = tbh if self.kvmode in ("kv", "v") else eight
        if self.key_bits or self.value_bits:  # every selected page at the fixed precision
            selh = (r["sel"][:, None].expand(-1, groups, -1, -1).reshape(h, lq, s) if shared
                    else r["sel"])
            seltok = selh & ~r["dense"][None] & att
            if self.key_bits:
                kbits = torch.where(seltok, torch.full_like(kbits, self.key_bits), kbits)
            if self.value_bits:
                vbits = torch.where(seltok, torch.full_like(vbits, self.value_bits), vbits)
        s_int = torch.zeros(h, lq, s, device=dev)
        for b, sb in s_lv.items():
            s_int = torch.where(kbits == b, sb, s_int)
        if self.rank_stats and self.rank == "meta":
            self._rank_stats(r_meta, pm, qi, lscale, causal, groups, blocks, s_lv[8], qsel)
        logits = (s_int * lscale).masked_fill(~att, -math.inf)
        p = torch.softmax(logits, -1)
        p8 = torch.softmax((s_lv[8] * lscale).masked_fill(~att, -math.inf), -1)
        if self.softmax == "float":
            out = torch.zeros(h, lq, q.shape[-1], device=dev)
            for b, vv in c["vb"].items():
                vr = repeat_kv((vv * c["sv16"] * c["sigma"])[None], groups)[0]
                out += (p * (vbits == b)) @ vr
        else:
            out = self._integer_softmax(qi, sq, scaling, s_int, att, vbits, groups, r, pos,
                                        blocks, tbh)
        self._tier_stats(r, pos, tbh, att, p, p8, p_dense, s_int, s_lv, lscale, kbits,
                         blocks, x, shared, groups, lq)
        if self.mass_stats:
            self._mass_stats(pm, r, bblk)
            self._out_err(out, p, p8, p_dense, value, vbits, r, groups)
        if self.probe_rows and self.units < 4 * nbk and self._ncall % self.probe_every == 0:
            self._probe(r, pm, bblk, s_lv, lscale, groups, pos, blocks)
        # the parent's statistics (mass, rows, 8-bit block bytes, kept as full8_*)
        row_of = (blocks.row_of if self.mode == "cluster"
                  else torch.arange(s, device=dev)[None].expand(key.shape[1], s))
        if not shared:
            row_of = repeat_kv(row_of[None, :, :, None], groups)[0, :, :, 0]
        n_cand = r["n_cand"]
        self._account(r["sel"], n_cand.float(), r["n_sel_blocks"], att, causal, p_dense, pos,
                      row_of, shared, groups,
                      b_row=r["counts"].sum(-1) if "counts" in r else None,
                      dstart=self._dense_start(pos, blocks.usize)
                      if self.cluster_at == "prefill" else None)
        return out[None].to(q.dtype)

    # ------------------------------------------------------------------ integer softmax
    def _kappa(self, sq: torch.Tensor, scaling: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Per query ``(kappa_q, kf)`` as float64 tensors (``units.scaled_page.kappa_fixed``)."""
        kap = sq.double() * scaling / math.log(2.0)
        _, e = torch.frexp(kap)
        kf = (16 - e).double()
        kq = torch.floor(kap * torch.exp2(kf) + 0.5)
        big = kq >= 65536
        kq = torch.where(big, torch.floor(kq / 2), kq)
        kf = torch.where(big, kf - 1, kf)
        return kq, kf

    def _hi(self, mx: torch.Tensor) -> torch.Tensor:
        """Per-channel maximum of a page's keys as read at any of the key precisions in use
        (truncation with padding is monotone, so the bound of the read keys is the
        truncated bound; the unit applies the same to the metadata it reads)."""
        if self.key_levels == "page":  # page-local levels lie in [min, max] of the page
            return mx
        args = (self.repr, self.pad, self.zf)
        return torch.stack([sp.truncate_torch(mx, b, *args) for b in self._levels("k")]
                           ).amax(0)

    def _lo(self, mn: torch.Tensor) -> torch.Tensor:
        if self.key_levels == "page":
            return mn
        args = (self.repr, self.pad, self.zf)
        return torch.stack([sp.truncate_torch(mn, b, *args) for b in self._levels("k")]
                           ).amin(0)

    def _integer_softmax(self, qi, sq, scaling, s_int, att, vbits, groups, r, pos, blocks,
                         tbh):
        c = self._cur
        h, lq, s = s_int.shape
        kq, kf = self._kappa(sq, scaling)  # (H, L, 1)
        y = sp.logit2_torch(s_int, kq, kf)
        neg = torch.full_like(y, -math.inf)
        ymax = torch.where(att, y, neg).amax(-1, keepdim=True)
        m_two = -torch.floor(-ymax / float(1 << sp.FY))
        if self.softmax == "fixed_ref":
            mi = c["meta_int"]  # (KVH, nbk, 2, D)
            mn = repeat_kv(self._lo(mi[:, :, 0])[None], groups)[0]
            mx = repeat_kv(self._hi(mi[:, :, 1])[None], groups)[0]
            bound = qi.clamp_min(0) @ mx.transpose(1, 2) + qi.clamp_max(0) @ mn.transpose(1, 2)
            # pages attended per query: any attended token in it (newest page: running bound)
            nb = bound.shape[-1]
            bo = repeat_kv(blocks.blk_of[None, :, :, None], groups)[0, :, :, 0]  # (H, S)
            hit = torch.zeros(h, lq, nb + 1, device=s_int.device)
            hit.scatter_add_(-1, bo[:, None, :].expand(h, lq, s), att.float())
            newest = (pos // self.blk)[None, :, None]  # (1, L, 1)
            barange = torch.arange(nb, device=s_int.device)[None, None]
            use = (hit[..., :nb] > 0) & (barange != newest)
            bsel = torch.where(use, bound, torch.full_like(bound, -math.inf)).amax(-1,
                                                                                keepdim=True)
            rmx = repeat_kv(self._hi(c["run_max"])[None], groups)[0][:, pos]  # (H, L, D)
            rmn = repeat_kv(self._lo(c["run_min"])[None], groups)[0][:, pos]
            bnew = (qi.clamp_min(0) * rmx + qi.clamp_max(0) * rmn).sum(-1, keepdim=True)
            bmax = torch.maximum(bsel, bnew)
            yb = sp.logit2_torch(bmax, kq, kf)
            m = -torch.floor(-yb / float(1 << sp.FY))
            self._mean("ref_slack_log2", (m - m_two).double())
            self._max("ref_slack_log2_max", (m - m_two).max())
        else:
            m = m_two
        viol = (att & (y > m * float(1 << sp.FY))).sum()
        if int(viol):
            raise RuntimeError(f"scaled_page_attention layer {self.layer}: the reference is "
                               f"below {int(viol)} attended logits ({self.softmax})")
        self._add("ref_violations", viol.double())
        sv16 = repeat_kv(c["sv16"][None], groups)[0].transpose(1, 2).double()  # (H, 1, S)
        if self.softmax in ("online", "frame"):
            e, acc, den = self._online(y, att, sv16, vbits, groups, blocks,
                                       frame=self.softmax == "frame")
            if self._engine is not None:  # the engine's integers from here on
                acc, den = self._engine_call(qi, kq, kf, acc, den, r, pos, groups)
        else:
            e = sp.exp2_neg_torch(torch.where(att, y, m * float(1 << sp.FY)), m,
                                  self.exp_w, self.exp_f)
            e = torch.where(att, e, torch.zeros_like(e))
            acc = torch.zeros(h, lq, c["ki"].shape[-1], dtype=torch.float64,
                              device=s_int.device)
            w8 = e * sv16
            for b, vv in c["vb"].items():
                acc += (w8 * (vbits == b)) @ repeat_kv(vv[None].double(), groups)[0]
            den = e.sum(-1, keepdim=True)
        self._mean("exp_zero_frac", (e == 0).double(), att.double())
        self._add("den_zero_rows", (den == 0).double().sum())
        sig = repeat_kv(c["sigma"][None], groups)[0].double()  # (H, 1, 1)
        out = torch.where(den > 0, acc / den.clamp_min(1) * sig, torch.zeros_like(acc))
        if self.softmax == "frame":
            self._frames(qi, sq, scaling, kq, kf, acc, den, r, pos, groups)
        elif self.check_rows:
            self._check_integer(y, m, e, acc, den, att, vbits, s_int, groups, kq, kf, blocks,
                                tbh)
        return out.float()

    def _online(self, y, att, sv16, vbits, groups, blocks, frame: bool = False):
        """The online form in the unit's entry order (``units.scaled_page.attend``,
        ``form="online"``): an entry is a page (the open segment of packed clusters is one
        entry, last; with ``frame`` the unclustered tail is cut into pages of ``block``
        tokens from the boundary, one entry each, as ``units.spa_frame.attend_frame``
        reads it); its reference is the running maximum of the entries' ceilings, and the
        running sums are shifted right (floor) by every increase. Exact in float64."""
        c = self._cur
        h, lq, s = y.shape
        dev = y.device
        nb = blocks.nbk
        ent = blocks.blk_of
        if frame:  # the tail (no block) in pages of ``blk`` from the boundary
            c0 = sp.cluster_boundary(int(self._boundary or 0), self.segment)
            j = torch.arange(s, device=dev)[None].expand_as(ent)
            ent = torch.where(ent >= nb, nb + torch.div(j - c0, self.blk, rounding_mode="floor"),
                              ent)
        n_ent = int(ent.max()) + 1 if ent.numel() else nb + 1
        bo = repeat_kv(ent[None, :, :, None], groups)[0, :, :, 0]  # (H, S)
        boe = bo[:, None, :].expand(h, lq, s)
        neg = torch.full((h, lq, n_ent), -math.inf, dtype=y.dtype, device=dev)
        bmax = neg.scatter_reduce(-1, boe, torch.where(att, y, -math.inf), "amax")
        mrun = torch.cummax(-torch.floor(-bmax / float(1 << sp.FY)), -1).values
        mt = mrun.gather(-1, boe)  # each token's reference (its entry's running maximum)
        mt = torch.where(torch.isfinite(mt), mt, torch.zeros_like(mt))
        e = sp.exp2_neg_torch(torch.where(att, y, mt * float(1 << sp.FY)), mt, self.exp_w,
                              self.exp_f)
        e = torch.where(att, e, torch.zeros_like(e))
        # entries in order: tokens sorted by (entry, slot); every KV head has the same counts
        key = ent * (s + 1) + blocks.off_of
        perm = repeat_kv(key.argsort(-1)[None, :, :, None], groups)[0, :, :, 0]  # (H, S)
        cnt = torch.stack([torch.bincount(r, minlength=n_ent) for r in ent])
        if not bool((cnt == cnt[0]).all()):
            raise RuntimeError("online form: KV heads with different entry sizes")
        ends = torch.cumsum(cnt[0], 0).tolist()
        pe = perm[:, None, :].expand(h, lq, s)
        ep = e.gather(-1, pe)
        wp = ep * sv16.expand(h, lq, s).gather(-1, pe)
        vbp = vbits.gather(-1, pe)
        vals = {b: repeat_kv(vv[None].double(), groups)[0].gather(
            1, perm[..., None].expand(-1, -1, vv.shape[-1])) for b, vv in c["vb"].items()}
        acc = torch.zeros(h, lq, c["ki"].shape[-1], dtype=torch.float64, device=dev)
        den = torch.zeros(h, lq, 1, dtype=torch.float64, device=dev)
        prev = torch.full((h, lq, 1), -math.inf, dtype=torch.float64, device=dev)
        st = 0
        for j, en in enumerate(ends):
            if en == st:
                continue
            mj = mrun[..., j:j + 1]
            d = torch.where(torch.isfinite(prev) & torch.isfinite(mj), mj - prev,
                            torch.zeros_like(mj))
            # the unit's shift saturates at 63 (an int64 sign fill: a negative sum -> -1);
            # exp2 of an unclamped rise of 1024 or more is +inf, and floor(-x / inf) is 0
            sc = torch.exp2(d.clamp_max(63.0))
            acc = torch.floor(acc / sc)
            den = torch.floor(den / sc)
            for b, vv in vals.items():
                acc += (wp[..., st:en] * (vbp[..., st:en] == b)) @ vv[:, st:en]
            den += ep[..., st:en].sum(-1, keepdim=True)
            prev = torch.where(torch.isfinite(mj), mj, prev)
            st = en
        return e, acc, den

    def _image(self, g: int):
        """``softmax="frame"``: the resident image of KV head ``g`` of this call
        (``units.spa_frame.write_kv_image``; with an engine by default its torch twin
        ``units.spa_image_torch``), written once per call and head."""
        from .units import spa_frame as sf

        c = self._cur
        imgs = c.setdefault("images", {})
        if g in imgs:
            return imgs[g]
        b = c["blocks"]
        real = int((b.unit[g] < (1 << 40)).sum())
        prm = sf.FrameParams(t=self.blk, d=c["ki"].shape[-1], exp_w=self.exp_w,
                             exp_f=self.exp_f, pad=self.pad)
        sink = bool(self.sink_block and real and bool(b.sink[g, 0]))
        kw = dict(boundary=sp.cluster_boundary(int(self._boundary or 0), self.segment),
                  sink=sink, levels=self.key_levels == "page", repr=self.repr, params=prm)
        # the engine's writer (``engine={"image": ...}``): "torch" on the tensors' device
        # (units.spa_image_torch), "numpy" the reference, "both" (each image built twice
        # and required byte-identical); without an engine (images for frame_hook, capture
        # and check_with="image") the torch writer as well (the capture re-checks every
        # frame against attend_frame of its image)
        writer = (self.engine_spec or {}).get("image", "torch") if self._engine is not None \
            else "torch"
        t0 = time.perf_counter()
        if writer in ("torch", "both"):
            from .units.spa_image_torch import write_kv_image_torch

            imgs[g] = write_kv_image_torch(
                c["ki"][g], c["vb"][8][g], c["sv16"][g, :, 0], b.tokens[g, :real],
                c["cent_int"][g, :real], **kw)
        if writer in ("numpy", "both"):
            ref = sf.write_kv_image(
                c["ki"][g].long().cpu().numpy(), c["vb"][8][g].long().cpu().numpy(),
                c["sv16"][g, :, 0].long().cpu().numpy(), b.tokens[g, :real].long().cpu().numpy(),
                c["cent_int"][g, :real].long().cpu().numpy(), **kw)
            if writer == "both" and ref.data != imgs[g].data:
                raise RuntimeError(f"scaled_page_attention layer {self.layer} KV head {g}: "
                                   "the torch image differs from write_kv_image")
            imgs[g] = ref
        if writer not in ("torch", "numpy", "both"):
            raise ValueError(f"engine image {writer!r}: torch, numpy or both")
        if self._engine is not None:
            self._engine.wall["image"] = self._engine.wall.get("image", 0.0) + (
                time.perf_counter() - t0)
            if writer == "both":
                self._engine.stats["engine_images_compared"] = self._engine.stats.get(
                    "engine_images_compared", 0) + 1
        return imgs[g]

    def _engine_call(self, qi, kq, kf, acc, den, r, pos, groups):
        """``engine``: this chunk's frames (every KV head and row) through the engine in
        one runtime call (``units.spa_engine.FrameEngine.run``, which checks every frame);
        returns its ``acc`` and ``den`` in the policy's tensors' layout."""
        from .units import spa_engine

        t_in = time.perf_counter()
        img_in = self._engine.wall.get("image", 0.0)
        kvh, lq = acc.shape[0] // groups, acc.shape[1]
        qn = qi.long().cpu().numpy()
        kqn, kfn = kq[..., 0].long().cpu().numpy(), kf[..., 0].long().cpu().numpy()
        accn = acc.round().long().cpu().numpy()
        denn = den[..., 0].round().long().cpu().numpy()
        posn = pos.long().cpu().numpy()
        n_cand = r["n_cand"]
        if n_cand.dim() == 1:
            n_cand = n_cand[None].expand(kvh, -1)
        n_cand = n_cand.long().cpu().numpy()
        counts = r["counts"].long().cpu().numpy() if "counts" in r else None
        images, frames = {}, []
        fwd = self._engine.batch == "forward"
        for g in range(kvh):
            img = images[g] = self._image(g)
            hd = g * groups
            for ll in range(lq):
                if counts is not None:
                    tiers = [(b, b, int(n)) for (b, _), n in zip(self.tiers, counts[g, ll],
                                                                strict=True)]
                else:
                    tiers = [(b, b, n) for b, n in self.tiers]
                desc = img.descriptor(int(posn[ll]), tiers, int(kqn[hd, ll]),
                                      int(kfn[hd, ll]), groups)
                if desc.n_cand != int(n_cand[g, ll]):
                    raise RuntimeError(f"scaled_page_attention layer {self.layer}: the image "
                                       f"has {desc.n_cand} candidates, the selection "
                                       f"{int(n_cand[g, ll])}")
                frames.append(spa_engine.EngineFrame(
                    g, int(posn[ll]), desc, qn[hd:hd + groups, ll],
                    accn[hd:hd + groups, ll], denn[hd:hd + groups, ll],
                    key=(self.layer, self._ncall, g) if fwd else None, layer=self.layer))
        t_run = time.perf_counter()
        self._engine_sent += len(frames)
        if self._engine.batch == "forward":  # kept for the forward's one call, which
            # checks the engine against these integers; the model continues with them
            self._engine.defer(self.layer, self._ncall, images, frames, groups)
            self._engine.wall["frames"] += ((t_run - t_in)
                                            - (self._engine.wall["image"] - img_in))
            return acc, den
        accs, dens = self._engine.run(self.layer, self._ncall, images, frames, groups)
        t_back = time.perf_counter()
        out_a, out_d = np.empty_like(accn), np.empty_like(denn)
        k = 0
        for g in range(kvh):
            hd = g * groups
            for ll in range(lq):
                out_a[hd:hd + groups, ll], out_d[hd:hd + groups, ll] = accs[k], dens[k]
                k += 1
        dev = acc.device
        res = (torch.from_numpy(out_a).to(dev, torch.float64),
               torch.from_numpy(out_d)[..., None].to(dev, torch.float64))
        self._engine.wall["frames"] += ((t_run - t_in) - (self._engine.wall["image"] - img_in)
                                        + (time.perf_counter() - t_back))
        return res

    def _frames(self, qi, sq, scaling, kq, kf, acc, den, r, pos, groups) -> None:
        """``softmax="frame"``: frames of this chunk as ``units.spa_frame`` defines them
        (the KV head's image, the descriptor with this row's tier counts, the int8 frame
        queries) with the integers computed here as their expected output. Every frame goes
        to ``frame_hook`` when it is set; ``check_rows`` sampled frames are recomputed by
        ``attend_frame`` from the image alone and must agree bit for bit."""
        from .units import spa_frame as sf

        kvh = acc.shape[0] // groups
        lq = acc.shape[1]
        n_cand = r["n_cand"]
        if n_cand.dim() == 1:
            n_cand = n_cand[None].expand(kvh, -1)

        def frame(g: int, ll: int) -> sf.Frame:
            img = self._image(g)
            hd = g * groups
            if "counts" in r:
                cnt = r["counts"][g, ll].long().tolist()
                tiers = [(b, b, n) for (b, _), n in zip(self.tiers, cnt, strict=True)]
            else:
                tiers = [(b, b, n) for b, n in self.tiers]
            desc = img.descriptor(int(pos[ll]), tiers, int(kq[hd, ll, 0]), int(kf[hd, ll, 0]),
                                  groups)
            if desc.n_cand != int(n_cand[g, ll]):
                raise RuntimeError(f"scaled_page_attention layer {self.layer}: the image has "
                                   f"{desc.n_cand} candidates, the selection "
                                   f"{int(n_cand[g, ll])}")
            sl = slice(hd, hd + groups)
            return sf.Frame(
                model=self.frame_model, layer=self.layer, kv_head=g,
                heads=tuple(range(hd, hd + groups)), step=int(pos[ll]), call=self._ncall,
                desc=desc, q=qi[sl, ll].long().cpu().numpy(), image=img,
                acc=acc[sl, ll].round().long().cpu().numpy(),
                den=den[sl, ll, 0].round().long().cpu().numpy(),
                sigma=float(self._cur["sigma"][g].reshape(-1)[0]),
                scale=float(sq[hd, ll, 0]) * float(scaling))

        if self.frame_hook is not None:
            for g in range(kvh):
                if self.frame_kv_heads is not None and g not in self.frame_kv_heads:
                    continue
                for ll in range(lq):
                    self.frame_hook(frame(g, ll))
        cap = self._capture
        if cap is not None:
            rows = self._cur.setdefault("rows_seen", 0)
            n_rows = self._cur.get("rows_total", lq)
            for g in range(kvh):
                for ll in range(lq):
                    if cap.wants(self.layer, g, rows + ll, n_rows):
                        cap.add(frame(g, ll))
            self._cur["rows_seen"] = rows + lq
        picks = [(int(self._rng.integers(kvh)), int(self._rng.integers(lq)))
                 for _ in range(self.check_rows)]
        if self.check_with == "image":  # attend_frame from the KV image (the reference)
            oks = [frame(g, ll).agrees() for g, ll in picks]
            what = "units.spa_frame.attend_frame"
        else:  # the same integers from the policy's tensors (units.spa_golden_torch)
            oks = self._check_torch(picks, qi, kq, kf, acc, den, r, pos, groups, n_cand)
            what = "units.spa_golden_torch (attend_frame on plain tensors)"
        for (g, ll), ok in zip(picks, oks, strict=True):
            self._add("checked_frames", 1)
            self._add("check_mismatches", 0 if ok else 1)
            if not ok:
                raise RuntimeError(
                    f"scaled_page_attention layer {self.layer}: the policy's frame integers "
                    f"disagree with {what} on KV head {g}, row {int(pos[ll])}")

    def _golden_heads(self, heads: tuple[int, ...]):
        """KV heads ``heads`` of this call as one ``units.spa_golden_torch.FrameHeads``
        (the arguments ``_image`` gives the image writer; heads with as many pages)."""
        from .units import spa_frame as sf
        from .units.spa_golden_torch import FrameHeads

        c = self._cur
        b = c["blocks"]
        real = int((b.unit[heads[0]] < (1 << 40)).sum())
        hx = list(heads)
        prm = sf.FrameParams(t=self.blk, d=c["ki"].shape[-1], exp_w=self.exp_w,
                             exp_f=self.exp_f, pad=self.pad)
        return FrameHeads(
            c["ki"][hx], c["vb"][8][hx], c["sv16"][hx, :, 0], b.tokens[hx, :real],
            c["cent_int"][hx, :real],
            boundary=sp.cluster_boundary(int(self._boundary or 0), self.segment),
            sink=bool(self.sink_block and real and bool(b.sink[heads[0], 0])),
            levels=self.key_levels == "page", repr=self.repr, params=prm)

    def _check_torch(self, picks, qi, kq, kf, acc, den, r, pos, groups, n_cand) -> list[bool]:
        """``check_rows`` frames recomputed by the plain-tensor golden from the policy's
        int8 keys, values, scales, pages and centroids, on their device: one
        ``FrameHeads`` of the picked heads (a group per page count and sink), one batch."""
        b = self._cur["blocks"]
        real = {g: int((b.unit[g] < (1 << 40)).sum()) for g, _ in picks}
        groups_of: dict[tuple[int, bool], list[int]] = {}
        for g in sorted(real):
            groups_of.setdefault((real[g], bool(b.sink[g, 0])), []).append(g)
        ok: dict[tuple[int, int], bool] = {}
        for hs in groups_of.values():
            heads = self._golden_heads(tuple(hs))
            fr = [(g, ll) for g, ll in picks if g in hs]
            for g, ll in fr:
                if heads.n_pages - heads.page_first != int(n_cand[g, ll]):
                    raise RuntimeError(f"scaled_page_attention layer {self.layer}: the image "
                                       f"has {heads.n_pages - heads.page_first} candidates, "
                                       f"the selection {int(n_cand[g, ll])}")
            hd = [g * groups for g, _ in fr]
            lls = [ll for _, ll in fr]
            hl = list(zip(hd, lls, strict=True))
            q = torch.stack([qi[h:h + groups, ll] for h, ll in hl])
            if "counts" in r:
                counts = torch.stack([r["counts"][g, ll] for g, ll in fr])
                tiers = [(bb, bb, 0) for bb, _ in self.tiers]
            else:
                counts, tiers = None, [(bb, bb, n) for bb, n in self.tiers]
            o = heads.attend(q, head=[hs.index(g) for g, _ in fr],
                             pos=pos[lls], kappa_q=torch.stack([kq[h, ll, 0] for h, ll in hl]),
                             kf=torch.stack([kf[h, ll, 0] for h, ll in hl]),
                             tiers=tiers, counts=counts)
            for i, ((g, ll), h) in enumerate(zip(fr, hd, strict=True)):
                ok[(g, ll)] = bool(torch.equal(o.acc[i], acc[h:h + groups, ll].round().long())
                                   and torch.equal(o.den[i],
                                                   den[h:h + groups, ll, 0].round().long()))
        return [ok[p] for p in picks]

    def _check_integer(self, y, m, e, acc, den, att, vbits, s_int, groups, kq, kf, blocks,
                       tbh) -> None:
        """Sampled frames: the torch path against the NumPy golden (bit for bit), and the
        online form against two passes (relative difference of ``acc / den``)."""
        c = self._cur
        h, lq, _ = y.shape
        for _ in range(self.check_rows):
            hh, ll = int(self._rng.integers(h)), int(self._rng.integers(lq))
            idx = torch.nonzero(att[hh, ll]).flatten()
            if idx.numel() == 0:
                continue
            g = hh // groups
            blk = blocks.blk_of[g, idx]
            off = blocks.off_of[g, idx]
            o = torch.argsort(blk * 4096 + off)
            idx, blk = idx[o], blk[o]
            si = s_int[hh, ll, idx].long().cpu().numpy()
            svv = c["sv16"][g, idx, 0].long().cpu().numpy()
            vb = vbits[hh, ll, idx].cpu().numpy()
            vv = np.stack([c["vb"][int(b)][g, int(t)].long().cpu().numpy()
                           for b, t in zip(vb, idx.cpu().numpy(), strict=True)])
            kqq, kff = int(kq[hh, ll, 0]), int(kf[hh, ll, 0])
            ex = {"w": self.exp_w, "f": self.exp_f}
            a, d = sp.attend(si, svv, vv, kqq, kff, form="two_pass", **ex)
            ao, do = sp.attend(si, svv, vv, kqq, kff, form="online", block_of=blk.cpu().numpy(),
                               **ex)
            if self.softmax == "fixed_ref":
                aw, dw = sp.attend(si, svv, vv, kqq, kff, form="fixed_ref",
                                   ref=int(m[hh, ll, 0]), **ex)
            else:
                aw, dw = (ao, do) if self.softmax == "online" else (a, d)
            ok = (int(dw) == int(den[hh, ll, 0])
                  and np.array_equal(aw, acc[hh, ll].round().long().cpu().numpy()))
            self._add("checked_frames", 1)
            self._add("check_mismatches", 0 if ok else 1)
            if not ok:
                raise RuntimeError(
                    f"scaled_page_attention layer {self.layer}: the torch integer softmax "
                    f"disagrees with units.scaled_page.attend on head {hh}, row {ll} "
                    f"(den {int(den[hh, ll, 0])} against {int(dw)})")
            # the float softmax of the same integer scores (the same 16-bit kappa)
            z = si.astype(np.float64) * (kqq * 2.0 ** -kff)
            pz = np.exp2(z - z.max())
            fl = (pz * svv) @ vv / pz.sum()
            sc = max(np.abs(fl).max(), 1e-30)
            if d:
                self._max("two_pass_float_err_max",
                          torch.tensor(float(np.abs(a / d - fl).max() / sc)))
            if do:
                self._max("online_float_err_max",
                          torch.tensor(float(np.abs(ao / do - fl).max() / sc)))
            if d and do:
                ref = a / d
                rel = np.abs(ao / do - ref).max() / max(np.abs(ref).max(), 1e-30)
                self._max("online_rel_diff_max", torch.tensor(float(rel)))

    # ------------------------------------------------------------------ statistics
    def _tier_stats(self, r, pos, tbh, att, p, p8, p_dense, s_int, s_lv, lscale, kbits,
                    blocks, x, shared, groups, lq) -> None:
        dim, blk = self._dim, self.blk
        n_cand = r["n_cand"].double()
        if n_cand.dim() == 1:
            n_cand = n_cand[None].expand(x, -1)
        nd, ns = self._always(pos, blocks.usize)
        n_dense, n_sink = nd[None].expand_as(n_cand), ns[None].expand_as(n_cand)
        tiers = self._tiers_of(r)
        lo = torch.zeros_like(n_cand)
        k_tot = torch.zeros_like(n_cand)
        v_tot = torch.zeros_like(n_cand)
        req = torch.zeros_like(n_cand)
        nread = n_dense + n_sink
        cnt8 = n_dense + n_sink
        nsel = torch.zeros_like(n_cand)  # selected candidate pages read (page-local levels)
        # page-local levels, packed clusters: the page's min/max (2 D) lead its range
        lv_pre = 2 * dim if self.key_levels == "page" and self.mode == "cluster" else 0
        ranked = n_cand > tiers[0][1]
        planes = self.rank == "planes"
        pp = self.rank_planes if planes else 0
        for b, n in tiers:
            cnt = (torch.minimum(n_cand, lo + n) - lo).clamp_min(0)
            lo = lo + n
            nread = nread + cnt  # every page read carries its value scales
            nsel = nsel + cnt
            kb_, vb_ = self._opbits(b)
            if planes:  # keys and values apart; the ranking planes of ranked rows reused
                kpl = torch.where(ranked, torch.full_like(cnt, max(kb_ // 2 - pp, 0)),
                                  torch.full_like(cnt, kb_ // 2))
                kby = cnt * kpl * sp.plane_bytes(blk, dim)
                vby = cnt * sp.plane_bytes(blk, dim, vb_ // 2)
                self._add(f"sp_blocks_b{b}", cnt.sum())
                self._add(f"sp_k_bytes_b{b}", kby.sum())
                self._add(f"sp_v_bytes_b{b}", vby.sum())
                k_tot += kby
                v_tot += vby
                req += cnt * (torch.ceil(kpl * sp.plane_bytes(blk, dim) / BURST)
                              + math.ceil((sp.plane_bytes(blk, dim, vb_ // 2) + 2 * blk)
                                          / BURST))
                continue
            if kb_ == 8 and vb_ == 8:
                cnt8 = cnt8 + cnt
                if lv_pre:  # the same pages' ranges, longer by the min/max
                    req += cnt * (math.ceil((sp.page_bytes(blk, dim, 8) + lv_pre) / BURST)
                                  - math.ceil(sp.page_bytes(blk, dim, 8) / BURST))
                continue
            self._add(f"sp_blocks_b{b}", cnt.sum())
            self._add(f"sp_k_bytes_b{b}", (cnt * blk * dim * kb_ / 8).sum())
            self._add(f"sp_v_bytes_b{b}", (cnt * blk * dim * vb_ / 8).sum())
            k_tot += cnt * blk * dim * kb_ / 8
            v_tot += cnt * blk * dim * vb_ / 8
            if kb_ == vb_:  # one interleaved range (kv="kv"; or both fixed alike)
                req += cnt * math.ceil((sp.page_bytes(blk, dim, kb_) + lv_pre) / BURST)
            else:  # keys and values in separate regions (diagnostic): one range each
                req += cnt * (math.ceil((2 * blk + blk * dim * kb_ // 8 + lv_pre) / BURST)
                              + math.ceil(blk * dim * vb_ // 8 / BURST))
        self._add("sp_blocks_b8", cnt8.sum())
        self._add("sp_k_bytes_b8", (cnt8 * blk * dim).sum())
        self._add("sp_v_bytes_b8", (cnt8 * blk * dim).sum())
        k_tot += cnt8 * blk * dim
        v_tot += cnt8 * blk * dim
        req += cnt8 * math.ceil(sp.page_bytes(blk, dim, 8) / BURST)
        mw = 2 * dim if self.mode == "page" else dim
        meta_b = torch.where(ranked, n_cand * mw, torch.zeros_like(n_cand))
        plane_b = torch.zeros_like(n_cand)
        rounds = torch.where(ranked, 2.0, 1.0)  # metadata, then the read
        if planes:  # the ranking planes: of the bound's top widen B, or of every candidate
            w = (torch.minimum(n_cand, torch.full_like(n_cand, self.rank_widen * self.B))
                 if self.rank_widen else n_cand)
            plane_b = torch.where(ranked, w * sp.plane_bytes(blk, dim, pp),
                                  torch.zeros_like(n_cand))
            req += torch.where(ranked, w * math.ceil(sp.plane_bytes(blk, dim, pp) / BURST),
                               torch.zeros_like(n_cand))
            if not self.rank_widen and self.key_levels != "page":
                meta_b = torch.zeros_like(n_cand)  # no metadata pass: planes only
            else:
                rounds = torch.where(ranked, 3.0, 1.0) if self.rank_widen else rounds
        req += torch.ceil(meta_b / BURST)
        lv_b = torch.zeros_like(n_cand)
        if self.key_levels == "page":
            if self.mode == "cluster":
                lv_b = nsel * lv_pre
            else:  # the Quest entry of each page read, unless the metadata pass read it
                lv_b = torch.where(ranked, torch.zeros_like(nsel), nsel * 2 * dim)
                req += torch.where(ranked, torch.zeros_like(nsel),
                                   nsel * math.ceil(2 * dim / BURST))
        scale_b = nread * 2 * blk
        per_kv = 1 if shared else groups
        dense_ref = (-(-(pos + 1) // blk)).double() * (2 * blk * dim + 2 * blk)  # int8 + scales
        self._add("sp_fetches", float(x * lq))
        self._add("sp_kv_head_tokens", float(x * lq / per_kv))
        self._add("sp_k_bytes", k_tot.sum())
        self._add("sp_v_bytes", v_tot.sum())
        self._add("sp_meta_bytes", meta_b.sum())
        self._add("sp_scale_bytes", scale_b.sum())
        self._add("sp_level_bytes", lv_b.sum())
        self._add("sp_plane_bytes", plane_b.sum())
        fixed_kv = (n_dense + n_sink) * blk * dim  # the always-read pages' keys (and values)
        self._add("sp_tail_pages", n_dense.sum())
        self._add("sp_sink_pages", n_sink.sum())
        self._add("sp_sel_pages", nsel.sum())
        self._add("sp_sel_k_bytes", (k_tot - fixed_kv).sum())
        self._add("sp_sel_v_bytes", (v_tot - fixed_kv).sum())
        self._mean("request_rounds", rounds)
        self._add("sp_requests", req.sum())
        self._add("sp_dense_ref_bytes", dense_ref.sum() * x / per_kv)
        self._mean("ranked_rows", ranked.double())
        # attention mass by tier (the dense softmax of the float scores), and how far the
        # tiered keys move the weights against the same selection read at 8 bits
        for b in sp.BITS:
            self._mean(f"mass_b{b}", (p_dense * (tbh == b)).sum(-1))
        low = (tbh > 0) & (tbh < 8)
        rows = att.any(-1).double()
        self._mean("weight_tv_vs_8bit", 0.5 * (p - p8).abs().sum(-1), rows)
        self._mean("low_tier_weight_8bit", (p8 * low).sum(-1), rows)
        self._mean("low_tier_weight", (p * low).sum(-1), rows)
        for b, sb in s_lv.items():
            if b == 8:
                continue
            dl = torch.where(kbits == b, (sb - s_lv[8]) * lscale, 0.0)
            self._add(f"n_logit_b{b}", (kbits == b).sum(dtype=torch.float64))
            self._add(f"sum_logit_err_b{b}", dl.sum(dtype=torch.float64))
            self._add(f"sum_logit_err2_b{b}", (dl * dl).sum(dtype=torch.float64))

    # ------------------------------------------------------------------ tier analysis
    def _page_mass(self, p_dense, blocks, groups, r) -> torch.Tensor:
        """True attention mass of every candidate block per fetch row ``(X, L, nbk)``: the
        dense softmax of the float scores summed over the block's tokens, averaged over
        the frame's queries when frames are shared; 0 for blocks that are not candidates."""
        h, lq, s = p_dense.shape
        nb = blocks.nbk
        bo = repeat_kv(blocks.blk_of[None, :, :, None], groups)[0, :, :, 0]  # (H, S)
        pm = torch.zeros(h, lq, nb + 1, device=p_dense.device)
        pm.scatter_add_(-1, bo[:, None, :].expand(h, lq, s), p_dense.float())
        pm = pm[..., :nb]
        if r["shared"]:
            pm = pm.view(r["x"], groups, lq, nb).mean(1)
        return pm * r["cand"]

    def _oracle(self, r, pm, blocks, groups) -> dict[str, Any]:
        """``rank="oracle"``: select and tier by the true mass; ``"oracle_tier"``: the
        metadata's selection, ordered into the tiers by the true mass."""
        cand = r["cand"]
        nb = cand.shape[-1]
        dev = cand.device
        old = r["score"]

        def ranks(score):
            order = score.sort(dim=-1, descending=True, stable=True).indices
            return torch.empty_like(order).scatter_(
                -1, order, torch.arange(nb, device=dev).expand_as(order).contiguous())

        if self.rank == "oracle_tier":
            selb = cand & (ranks(old) < self.B)
            score = torch.where(selb, pm, torch.full_like(pm, -1.0)).masked_fill(~cand,
                                                                               -math.inf)
            return {**r, "score": score}
        return self._reselect(r, pm.masked_fill(~cand, -math.inf), blocks, groups)

    def _reselect(self, r, score, blocks, groups, b: torch.Tensor | None = None
                  ) -> dict[str, Any]:
        """The selection of the top ``B`` blocks by ``score`` (``-inf``: not a candidate
        of this selection; ``b`` ``(X, L)``: a count per row instead of ``B``) and the tier
        order by it."""
        cand, x = r["cand"], r["x"]
        lim = self.B if b is None else b[..., None]
        take = (cand & (self._ranks(score) < lim) & torch.isfinite(score)).long() * self.blk
        nsel = (take > 0).sum(-1).float()
        take = nn.functional.pad(take, (0, 1))
        bo = blocks.blk_of if x == blocks.blk_of.shape[0] else repeat_kv(
            blocks.blk_of[None, :, :, None], groups)[0, :, :, 0]
        oo = blocks.off_of if x == blocks.off_of.shape[0] else repeat_kv(
            blocks.off_of[None, :, :, None], groups)[0, :, :, 0]
        lq, s = cand.shape[1], bo.shape[-1]
        sel = take.gather(-1, bo[:, None, :].expand(x, lq, s)) > oo[:, None, :]
        return {**r, "sel": sel, "n_sel_blocks": nsel, "score": score}

    @staticmethod
    def _ranks(score: torch.Tensor) -> torch.Tensor:
        """Rank of every block per row (descending, ties to the lower index)."""
        order = score.sort(dim=-1, descending=True, stable=True).indices
        ar = torch.arange(score.shape[-1], device=score.device).expand_as(order).contiguous()
        return torch.empty_like(order).scatter_(-1, order, ar)

    def _plane_scores(self, r, qi, lscale, causal, groups, blocks, s8, which=None
                      ) -> dict[str, torch.Tensor]:
        """Approximate page mass from the top key planes of every candidate page
        (``units.scaled_page.approx_page_mass``): per query the softmax of the logits of
        the attended tokens, the candidate pages' tokens from their planes and the always
        read pages' exactly, summed per page, averaged over the frame. ``(X, L, nbk)``,
        ``-inf`` off the candidates."""
        c = self._cur
        ki = c["ki"]
        cand, x, shared = r["cand"], r["x"], r["shared"]
        h, lq, s = s8.shape
        nb = blocks.nbk
        bo = repeat_kv(blocks.blk_of[None, :, :, None], groups)[0, :, :, 0]  # (H, S)
        cx = cand if not shared else cand[:, None].expand(-1, groups, -1, -1).reshape(
            h, lq, nb)
        ctok = nn.functional.pad(cx, (0, 1)).gather(-1, bo[:, None, :].expand(h, lq, s))
        att = (ctok | r["dense"][None]) & causal[None]
        lo_t, hi_t = self._token_levels(blocks)
        out = {}
        for name, planes, lv in _RQ_PL:
            if which is not None and name not in which:
                continue
            if lv:
                kh = sp.truncate_levels_torch(ki, 2 * planes, lo_t, hi_t, self.pad)
            else:
                kh = sp.truncate_torch(ki, 2 * planes, self.repr, self.pad, self.zf)
            zp = qi @ repeat_kv(kh[None], groups)[0].transpose(1, 2)
            z = torch.where(ctok, zp, s8) * lscale
            p = torch.softmax(z.masked_fill(~att, -math.inf), -1)
            m = torch.zeros(h, lq, nb + 1, device=p.device)
            m.scatter_add_(-1, bo[:, None, :].expand(h, lq, s), p)
            m = m[..., :nb]
            if shared:
                m = m.view(x, groups, lq, nb).mean(1)
            out[name] = m.masked_fill(~cand, -math.inf)
        return out

    def _cheap_bounds(self, r, qsel, groups) -> dict[str, torch.Tensor]:
        """The Quest bound from cheaper metadata (``qb4``, ``qbc2``), scored as
        ``_select`` scores the full one (frame sums, ``-inf`` off the candidates)."""
        c = self._cur
        mi = c["meta_int"]  # (KVH, nbk, 2, D) int8 min/max
        mn, mx = mi[:, :, 0], mi[:, :, 1]
        step = float(1 << 4)
        nb = mn.shape[1]
        pairs = torch.arange(nb, device=mn.device) // 2
        odd = nb % 2
        mnc = nn.functional.pad(mn, (0, 0, 0, odd), value=math.inf).view(
            mn.shape[0], -1, 2, mn.shape[2]).amin(2)
        mxc = nn.functional.pad(mx, (0, 0, 0, odd), value=-math.inf).view(
            mx.shape[0], -1, 2, mx.shape[2]).amax(2)
        variants = {"qb4": (torch.floor(mn / step) * step, torch.ceil(mx / step) * step),
                    "qbc2": (mnc[:, pairs], mxc[:, pairs])}
        out = {}
        kvh = mn.shape[0]
        h, lq, _ = qsel.shape
        for k, (lo, hi) in variants.items():
            lo_h = repeat_kv((lo * c["sk"])[None], groups)[0]
            hi_h = repeat_kv((hi * c["sk"])[None], groups)[0]
            sc = qsel.clamp_min(0) @ hi_h.transpose(1, 2) + qsel.clamp_max(0) @ lo_h.transpose(
                1, 2)
            if r["shared"]:
                sc = sc.view(kvh, groups, lq, nb).sum(1)
            out[k] = sc.masked_fill(~r["cand"], -math.inf)
        return out

    def _rank_stats(self, r, pm, qi, lscale, causal, groups, blocks, s8, qsel) -> None:
        """``rank_stats``: how well the Quest bound and the plane scores rank the true page
        mass on rows with at least ``MIN_CAND`` candidates (``units.scaled_page.
        rank_quality``, ``two_stage``): Spearman, top-n overlap and captured mass, alone and
        as a second stage over the bound's top ``w n``."""
        cand = r["cand"]
        ncand = cand.sum(-1)
        rows = ncand >= self.MIN_CAND
        if not bool(rows.any()):
            return
        page = self.mode == "page"
        scores = ({"qb": r["score"], **self._cheap_bounds(r, qsel, groups),
                   **self._plane_scores(r, qi, lscale, causal, groups, blocks, s8)} if page
                  else {"cent": r["score"]})  # clustered pages: the centroid score
        tot = pm.sum(-1).clamp_min(1e-30)
        pn = pm / tot[..., None]
        rm = self._ranks(pm.masked_fill(~cand, -math.inf))
        c = cand.double()
        nn_ = ncand.double().clamp_min(1)[..., None]
        dm = rm.double() - (rm.double() * c).sum(-1, keepdim=True) / nn_
        self._mean("rq_ncand", ncand.double(), rows.double())
        ranks = {k: self._ranks(v) for k, v in scores.items()}
        for k, rs in ranks.items():
            ds = rs.double() - (rs.double() * c).sum(-1, keepdim=True) / nn_
            rho = (ds * dm * c).sum(-1) / ((ds * ds * c).sum(-1) * (dm * dm * c).sum(-1)
                                           ).sqrt().clamp_min(1e-30)
            self._mean_split(f"rq_sp_{k}", rho, rows, ncand)

        def put(key: str, sel: torch.Tensor, n: int, ok: torch.Tensor) -> None:
            cap = (pn * sel).sum(-1)
            ov = (sel & (rm < n) & cand).sum(-1).double() / n
            for m, v in (("cap", cap), ("ov", ov)):
                name = f"rq_{m}{n}_{key}"
                if m == "cap" and n == 16:
                    self._mean_split(name, v, ok, ncand)
                else:
                    self._mean(name, v, ok.double())

        for n in _CAPN:
            ok = rows & (ncand > n)
            orc = (pn * ((rm < n) & cand)).sum(-1)
            if n == 16:
                self._mean_split("rq_cap16_oracle", orc, ok, ncand)
            else:
                self._mean(f"rq_cap{n}_oracle", orc, ok.double())
            for k, rs in ranks.items():
                put(k, (rs < n) & cand, n, ok)
            for w in _RQ_W if page else ():
                first = (ranks["qb"] < w * n) & cand
                for v, _, _ in _RQ_PL:
                    r2 = self._ranks(scores[v].masked_fill(~first, -math.inf))
                    put(f"2s{w}_{v}", (r2 < n) & first, n, ok)

    def _plane_select(self, r, qi, lscale, causal, groups, blocks, s8) -> dict[str, Any]:
        """``rank="planes"``: the Quest bound's top ``rank_widen B`` candidates (every
        candidate when 0), ranked by the approximate page mass of their top
        ``rank_planes`` key planes (page-local codes with ``key_levels="page"``); the top
        ``B`` of those are read, tiered by that rank (``units.scaled_page.two_stage``)."""
        v = f"p{self.rank_planes}{'lv' if self.key_levels == 'page' else ''}"
        approx = self._plane_scores(r, qi, lscale, causal, groups, blocks, s8, (v,))[v]
        if self.rank_widen:
            first = (self._ranks(r["score"]) < self.rank_widen * self.B) & r["cand"]
            approx = approx.masked_fill(~first, -math.inf)
        return self._reselect(r, approx, blocks, groups)

    def _mean_split(self, key: str, values: torch.Tensor, mask: torch.Tensor,
                    ncand: torch.Tensor | None) -> None:
        """``key`` over ``mask``, its layer band, and (with ``ncand``) its candidate bucket."""
        mask = mask.double()
        self._mean(key, values, mask)
        for band, lo, hi in _BANDS:
            if lo <= self.layer < hi:
                self._mean(f"{key}_{band}", values, mask)
        if ncand is None:
            return
        for i, c in enumerate(_CBUCKETS):
            top = _CBUCKETS[i + 1] if i + 1 < len(_CBUCKETS) else 1 << 30
            self._mean(f"{key}_c{c}", values, mask * ((ncand >= c) & (ncand < top)))

    def _mass_stats(self, pm, r, bblk) -> None:
        """How concentrated the true mass is over the candidates, how well the rank sees
        it, and the mass gap between the point's first two tiers (module docstring)."""
        cand = r["cand"]
        nb = cand.shape[-1]
        ncand = cand.sum(-1)
        rows = ncand >= self.MIN_CAND
        tot = pm.sum(-1)
        pn = pm / tot.clamp_min(1e-30)[..., None]
        srt = pn.sort(dim=-1, descending=True).values  # non-candidates (0) last
        cs = srt.cumsum(-1)
        tiny = 1e-20
        lg = torch.log2(srt.clamp_min(tiny))

        def at(t: torch.Tensor, i: int) -> torch.Tensor:
            return t[..., min(i, nb - 1)]

        vals: dict[str, tuple[torch.Tensor, torch.Tensor]] = {"pm_cand_mass": (tot, rows)}
        for n in _TOPN:
            vals[f"pm_top{n}"] = (at(cs, n - 1), rows)
        eff = torch.exp(-(pn * torch.log(pn.clamp_min(1e-30))).sum(-1))
        vals["pm_eff_pages"] = (eff, rows)
        vals["pm_eff_frac"] = (eff / ncand.clamp_min(1), rows)
        for rr in _RATIO_R:
            vals[f"pm_l2r_0_{rr}"] = (lg[..., 0] - at(lg, rr), rows & (ncand > rr))
        order = r["score"].sort(dim=-1, descending=True, stable=True).indices
        csp = pn.gather(-1, order).cumsum(-1)
        for n in _CAPN:
            ok = rows & (ncand > n)
            vals[f"pm_cap_pred_{n}"] = (at(csp, n - 1), ok)
            vals[f"pm_cap_oracle_{n}"] = (at(cs, n - 1), ok)
        ar = torch.arange(nb, device=pm.device).expand_as(order).contiguous()
        rs = torch.empty_like(order).scatter_(-1, order, ar).double()
        om = pm.masked_fill(~cand, -math.inf).sort(dim=-1, descending=True, stable=True).indices
        rm = torch.empty_like(om).scatter_(-1, om, ar).double()
        c = cand.double()
        n = ncand.double().clamp_min(1)[..., None]
        ds, dm = rs - (rs * c).sum(-1, keepdim=True) / n, rm - (rm * c).sum(-1, keepdim=True) / n
        cov = (ds * dm * c).sum(-1)
        rho = cov / ((ds * ds * c).sum(-1) * (dm * dm * c).sum(-1)).sqrt().clamp_min(1e-30)
        vals["pm_spearman"] = (rho, rows)
        ov = ((rs < 8) & (rm < 8) & cand).sum(-1).double() / 8
        vals["pm_overlap_n8"] = (ov, rows & (ncand > 8))
        # the mass gap (log2 of mean mass per page) between the point's first two tiers
        live = [b for b, k in self.tiers if k]
        if len(live) >= 2:
            b1, b2 = live[0], live[1]
            n1, n2 = (bblk == b1).sum(-1), (bblk == b2).sum(-1)
            ok = rows & (n1 > 0) & (n2 > 0)
            m1 = (pm * (bblk == b1)).sum(-1) / n1.clamp_min(1)
            m2 = (pm * (bblk == b2)).sum(-1) / n2.clamp_min(1)
            vals["pm_tier_gap_pred"] = (torch.log2(m1.clamp_min(tiny))
                                        - torch.log2(m2.clamp_min(tiny)), ok)

            def split_gap(sorted_cs: torch.Tensor) -> torch.Tensor:
                i1 = (n1 - 1).clamp_min(0)[..., None]
                i2 = (n1 + n2 - 1).clamp(0, nb - 1)[..., None]
                c1 = sorted_cs.gather(-1, i1)[..., 0]
                c2 = sorted_cs.gather(-1, i2)[..., 0]
                g1 = c1 / n1.clamp_min(1)
                g2 = (c2 - c1) / n2.clamp_min(1)
                return torch.log2(g1.clamp_min(tiny)) - torch.log2(g2.clamp_min(tiny))

            vals["pm_tier_gap_oracle"] = (split_gap(cs), ok)
            ssel = torch.where(bblk > 0, pn, torch.zeros_like(pn)).sort(
                dim=-1, descending=True).values.cumsum(-1)
            vals["pm_tier_gap_sel_oracle"] = (split_gap(ssel), ok)
        for k, (v, m) in vals.items():
            self._mean_split(k, v, m, ncand)

    def _out_err(self, out, p, p8, p_dense, value, vbits, r, groups) -> None:
        """Frame output error against the dense float output, per query head row (rows
        with at least 32 candidates), normalised by the dense output's energy: total, the
        selection (the same pages at 8 bits), the precision (tiers against that), and the
        precision of the keys alone and of the values alone."""
        c = self._cur
        h, lq, _ = p.shape
        ncand = r["n_cand"]
        if ncand.dim() == 1:
            ncand = ncand[None].expand(r["x"], -1)
        if r["shared"]:
            ncand = ncand[:, None].expand(-1, groups, -1).reshape(h, lq)
        rows = ncand >= self.MIN_CAND
        vd = repeat_kv(value.float(), groups)[0]  # (H, S, D)
        od = p_dense.float() @ vd
        vr = {b: repeat_kv((vv * c["sv16"] * c["sigma"])[None], groups)[0]
              for b, vv in c["vb"].items()}
        o8 = p8 @ vr[8]
        ok = p @ vr[8]
        ov = sum((p8 * (vbits == b)) @ vv for b, vv in vr.items())
        den = (od * od).sum(-1).clamp_min(1e-30)

        def e(a, b_):
            return ((a.float() - b_) ** 2).sum(-1) / den

        for k, v in (("oe_total", e(out, od)),
                     ("oe_select", e(o8, od)), ("oe_precision", e(out, o8)),
                     ("oe_keys", e(ok, o8)), ("oe_values", e(ov, o8))):
            self._mean_split(k, v, rows, None)

    @staticmethod
    def _lagrange(E: torch.Tensor, units: int, bits: torch.Tensor) -> torch.Tensor:
        """Per page one of ``bits`` (0, 2, 4, 6, 8; cost ``bits / 2`` units) minimising the
        sum of ``E`` ``(n, 5)`` within ``units``: the Lagrangian solution on a log grid of
        multipliers, then the leftover units spent greedily on the best single upgrades."""
        cost = bits // 2
        lam = torch.logspace(-18, 2, 241, device=E.device, dtype=E.dtype)
        ch = (E[None] + lam[:, None, None] * cost[None, None].to(E.dtype)).argmin(-1)
        tot = cost[ch].sum(-1)
        err = E.gather(1, ch.T).sum(0)
        err = torch.where(tot <= units, err, torch.full_like(err, math.inf))
        pick = ch[int(err.argmin())].clone()
        left = units - int(cost[pick].sum())
        nb_ = len(bits)
        for _ in range(64):
            if left <= 0:
                break
            up = (pick + 1).clamp_max(nb_ - 1)
            gain = E.gather(1, pick[:, None])[:, 0] - E.gather(1, up[:, None])[:, 0]
            gain = torch.where(up > pick, gain, torch.full_like(gain, -math.inf))
            j = int(gain.argmax())
            if not math.isfinite(float(gain[j])) or float(gain[j]) <= 0:
                break
            pick[j] = up[j]
            left -= 1
        return bits[pick]

    def _reg(self, key: str, xv: torch.Tensor, yv: torch.Tensor) -> None:
        """Least-squares sums of ``y`` on ``x`` for one fit (per layer)."""
        reg = self.__dict__.setdefault("_regs", {})
        acc = reg.setdefault(key, torch.zeros(5, dtype=torch.float64, device=xv.device))
        x, y = xv.double(), yv.double()
        acc += torch.stack([x.sum(), y.sum(), (x * x).sum(), (x * y).sum(),
                            torch.tensor(float(x.numel()), dtype=torch.float64,
                                         device=x.device)])

    def _probe(self, r, pm, bblk, s_lv, lscale, groups, pos, blocks) -> None:
        cand = r["cand"]
        ncand = cand.sum(-1)
        elig = torch.nonzero(ncand > max(self.units // 4, 1))
        if not len(elig):
            return
        pick = self._prng.choice(len(elig), size=min(self.probe_rows, len(elig)),
                                 replace=False)
        for i in pick:
            xx, ll = (int(v) for v in elig[int(i)])
            self._probe_row(xx, ll, r, pm, bblk, s_lv, lscale, groups, pos, blocks)

    def _probe_row(self, xx, ll, r, pm, bblk, s_lv, lscale, groups, pos, blocks) -> None:
        """One fetch row re-attended under many allocations (module docstring)."""
        c = self._cur
        dev = pm.device
        shared = r["shared"]
        g = xx if shared else xx // groups
        heads = torch.arange(g * groups, (g + 1) * groups, device=dev) if shared else \
            torch.tensor([xx], device=dev)
        nb = blocks.nbk
        cb = r["cand"][xx, ll]
        cidx = torch.nonzero(cb).flatten()
        n = len(cidx)
        s = blocks.blk_of.shape[1]
        ar = torch.arange(s, device=dev)
        tblk = blocks.blk_of[g]
        in_cand = torch.zeros(nb + 1, dtype=torch.bool, device=dev)
        in_cand[cidx] = True
        dense = r["dense"][ll] & (ar <= pos[ll])
        uni = torch.nonzero((in_cand[tblk.clamp_max(nb)] | dense) & (ar <= pos[ll])).flatten()
        isd = dense[uni]
        jmap = torch.full((nb + 1,), 0, dtype=torch.long, device=dev)
        jmap[cidx] = torch.arange(n, device=dev)
        tj = jmap[tblk[uni].clamp_max(nb)]
        lsc = lscale[heads, ll]  # (Gh, 1)
        lg = {b: s_lv[b][heads, ll][:, uni] * lsc for b in sp.BITS}  # (Gh, nU)
        vals = {b: (c["vb"][b][g, uni] * c["sv16"][g, uni] * c["sigma"][g]) for b in sp.BITS}
        gh, nu, d = len(heads), len(uni), vals[8].shape[-1]

        def evaluate(kb: torch.Tensor, vb: torch.Tensor) -> torch.Tensor:  # (A, n) -> (Gh, A, D)
            outs = []
            step = max(1, (1 << 24) // max(gh * nu, 1))
            for a0 in range(0, kb.shape[0], step):
                kt = kb[a0:a0 + step][:, tj]
                vt = vb[a0:a0 + step][:, tj]
                kt[:, isd] = 8
                vt[:, isd] = 8
                lo = torch.full((gh, kt.shape[0], nu), -math.inf, device=dev)
                for b in sp.BITS:
                    lo = torch.where((kt == b)[None], lg[b][:, None, :], lo)
                pr = torch.softmax(lo, -1)
                o = torch.zeros(gh, kt.shape[0], d, device=dev)
                for b in sp.BITS:
                    o += (pr * (vt == b)[None]) @ vals[b]
                outs.append(o)
            return torch.cat(outs, 1)

        full8 = torch.full((1, n), 8, dtype=torch.long, device=dev)
        ref = evaluate(full8, full8)  # (Gh, 1, D)
        rden = (ref * ref).sum().clamp_min(1e-30)

        def err(o: torch.Tensor) -> torch.Tensor:  # (Gh, A, D) -> (A,)
            return ((o - ref) ** 2).sum((0, 2)) / rden

        m = pm[xx, ll, cidx].double()
        eye = torch.eye(n, dtype=torch.bool, device=dev)
        single: dict[tuple[str, int], torch.Tensor] = {}
        for op, bs in _POPS:
            for b in bs:
                kb = torch.where(eye & (op in ("kv", "k")), b, 8).long()
                vb = torch.where(eye & (op in ("kv", "v")), b, 8).long()
                single[(op, b)] = err(evaluate(kb, vb)).double()
        lm = torch.log2(m.clamp_min(1e-20))
        for (op, b), e in single.items():
            ok = (m > 1e-12) & (e > 0)
            self._reg(f"slope_{op}_b{b}", lm[ok], torch.log2(e[ok]))
            ratio = (e / (m * m).clamp_min(1e-30))[ok]
            if len(ratio):
                self._mean(f"pr_noise_{op}_b{b}", torch.log2(ratio.median()).reshape(1))
        # the menu at the point's key+value bytes
        u = self.units
        sc = r["score"][xx, ll, cidx]
        bits5 = torch.tensor((0, 2, 4, 6, 8), device=dev)

        def ranks_of(v: torch.Tensor) -> torch.Tensor:
            o = v.sort(descending=True, stable=True).indices
            return torch.empty_like(o).scatter_(0, o, torch.arange(n, device=dev))

        rp, ro = ranks_of(sc), ranks_of(m)
        n8 = u // 8
        menu_t = {"u8": ((8, u // 4),), "u6": ((6, u // 3),), "u4": ((4, u // 2),),
                  "u2": ((2, u),), "t84": ((8, n8), (4, (u - 4 * n8) // 2))}
        allocs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        own = bblk[xx, ll, cidx].long()
        ko, vo = own.clone(), own.clone()
        for b in sp.BITS:
            kb_, vb_ = self._opbits(b)
            ko = torch.where(own == b, kb_, ko)
            vo = torch.where(own == b, vb_, vo)
        allocs["own"] = (ko, vo)
        for name, tl in menu_t.items():
            for suf, rk in (("", rp), ("o", ro)):
                if name == "u2" and suf:
                    continue
                bt = sp.tier_of_rank_torch(rk, tl).long()
                allocs[name + suf] = (bt, bt)
        e_kv = torch.stack([single[("kv", b)] for b in (0, 2, 4, 6)]
                           + [torch.zeros(n, dtype=torch.float64, device=dev)], 1)  # (n, 5)
        noise = torch.stack([(e_kv[:, i] / (m * m).clamp_min(1e-30))[m > 1e-12].median()
                             if bool((m > 1e-12).any()) else e_kv.new_tensor(0.0)
                             for i in range(4)] + [e_kv.new_tensor(0.0)])
        bm = self._lagrange((m * m)[:, None] * noise[None], u, bits5)
        ba_ = self._lagrange(e_kv, u, bits5)
        allocs["mdl"] = (bm, bm)
        allocs["add"] = (ba_, ba_)
        names = list(allocs)
        kb = torch.stack([allocs[k][0] for k in names])
        vb = torch.stack([allocs[k][1] for k in names])
        errs = err(evaluate(kb, vb)).double()
        for k, e in zip(names, errs, strict=True):
            self._mean(f"pr_err_{k}", e.reshape(1))
        # the additive prediction of the point's own allocation (single-page errors summed)
        col = {0: 0, 2: 1, 4: 2, 6: 3, 8: 4}
        ek = torch.stack([single[("kv", 0)]] + [single[("k", b)] for b in (2, 4, 6)]
                         + [torch.zeros(n, dtype=torch.float64, device=dev)], 1)
        ev = torch.stack([torch.zeros(n, dtype=torch.float64, device=dev)]
                         + [single[("v", b)] for b in (2, 4, 6)]
                         + [torch.zeros(n, dtype=torch.float64, device=dev)], 1)
        ci_k = torch.tensor([col[int(b)] for b in ko.tolist()], device=dev)
        ci_v = torch.tensor([col[int(b)] for b in vo.tolist()], device=dev)
        same = ko == vo
        add_own = torch.where(same, e_kv.gather(1, ci_k[:, None])[:, 0],
                              ek.gather(1, ci_k[:, None])[:, 0]
                              + ev.gather(1, ci_v[:, None])[:, 0]).sum()
        self._mean("pr_err_own_additive", add_own.reshape(1))
        for nm, bsel in (("add", ba_), ("mdl", bm)):
            rd = bsel > 0
            if int(rd.sum()) >= 2:
                self._reg(f"{nm}_bits", lm[rd], bsel[rd].double())
            if nm == "add" and bool(rd.any()):
                self._mean("pr_add_bits_read", bsel[rd].double())
        self._add("pr_rows", 1.0)

    # ------------------------------------------------------------------ self-check
    @classmethod
    def dense_config(cls, config: dict[str, Any], tokens: int) -> dict[str, Any]:
        """Every candidate page in the first tier at 8 bits: the dense reference read (no
        fixed operand precision, no probe)."""
        drop = ("key_bits", "value_bits", "probe_rows", "probe_every", "calib_record")
        return {**{k: v for k, v in config.items() if k not in drop},
                "tiers": f"8:{int(tokens)}"}

    def traffic_invariants(self, stats: dict[str, Any], dense: bool) -> list[str]:
        """Keys + values + metadata + value scales + page levels = ``bytes_per_fetch``
        (= ``bytes_read``);
        the tiers' K+V bytes sum to keys + values; every page read pays ``2 T`` bytes of
        scales; every page read is at least one request and no request exceeds the
        512-byte burst; at the dense setting
        nothing is below 8 bits, no metadata, and the ratio against the GQA-shared dense
        reference is the fetch heads per KV head (1 with ``gqa="shared"``). The parent's
        8-bit accounting (``full8_*``) is checked by the parent's rules."""
        from torch_model_injector.selfcheck import close, mismatch

        st, out = stats, []
        if not st.get("sp_fetches"):
            return ["traffic stats missing: no fetch counted"]
        parts = sum(st.get(f"{k}_per_fetch", 0.0) for k in ("k_bytes", "v_bytes",
                                                            "meta_bytes", "scale_bytes",
                                                            "level_bytes", "plane_bytes"))
        if not close(parts, st.get("bytes_per_fetch")):
            out.append(mismatch("k + v + meta + scale + level + plane bytes per fetch", parts,
                                st.get("bytes_per_fetch")))
        if not close(st.get("bytes_read"), st.get("bytes_per_fetch")):
            out.append(mismatch("bytes_read", st.get("bytes_read"), st.get("bytes_per_fetch")))
        tiers = sum(st.get(f"kv_bytes_b{b}_per_fetch", 0.0) for b in sp.BITS)
        kv = st.get("k_bytes_per_fetch", 0.0) + st.get("v_bytes_per_fetch", 0.0)
        if not close(tiers, kv):
            out.append(mismatch("K+V bytes of the tiers", tiers, kv))
        pages = sum(st.get(f"blocks_b{b}_per_fetch", 0.0) for b in sp.BITS)
        if not close(st.get("scale_bytes_per_fetch"), pages * 2 * self.blk):
            out.append(mismatch("scale bytes per fetch", st.get("scale_bytes_per_fetch"),
                                pages * 2 * self.blk))
        req = st.get("requests_per_fetch")
        if req is not None and req + 1e-9 < pages:
            out.append(f"requests per fetch {req!r} below the pages read per fetch {pages!r} "
                       "(every page read is at least one request)")
        if st.get("bytes_per_request") is not None and st["bytes_per_request"] > BURST + 1e-9:
            out.append(f"bytes_per_request {st['bytes_per_request']!r} above the longest "
                       f"request ({BURST} bytes): requests priced for another layout")
        want = st["bytes_per_fetch"] * st["sp_fetches"] / st["sp_kv_head_tokens"]
        if not close(st.get("bytes_per_token_kv_head"), want):
            out.append(mismatch("bytes_per_token_kv_head", st.get("bytes_per_token_kv_head"),
                                want))
        if dense:
            g = st.get("fetch_heads_per_kv_head")
            low = sum(st.get(f"blocks_b{b}_per_fetch", 0.0) for b in sp.BITS if b < 8)
            # page-local key levels: a selected page needs its min/max even at 8 bits (its
            # stored code is page-local), so the dense read is the reference plus those
            lv = st.get("level_bytes_per_fetch", 0.0)
            tot = st.get("bytes_per_fetch") or 0.0
            if g is not None and lv and tot > lv:
                g = g * tot / (tot - lv)
            for name, got, want in (("ratio_vs_shared_dense", st.get("ratio_vs_shared_dense"),
                                     g),
                                    ("meta_bytes_per_fetch", st.get("meta_bytes_per_fetch"),
                                     0.0),
                                    ("pages below 8 bits per fetch", low, 0.0)):
                if not close(got, want):
                    out.append("dense setting: " + mismatch(name, got, want))
        # the parent's names: its renamed full8_* keys take precedence over this policy's
        parent = {**st, **{k.removeprefix("full8_"): v for k, v in st.items()
                           if k.startswith("full8_")}}
        out += [f"8-bit parent accounting: {p}"
                for p in super().traffic_invariants(parent, dense)]
        return out

    def stats(self) -> dict[str, Any]:
        out = super().stats()
        for k in _BYTE_KEYS:  # the parent's 8-bit block bytes, under another name
            if k in out:
                out["full8_" + k] = out.pop(k)
        g = {k: float(v) for k, v in self._g.items()}
        g.update({k: float(v) for k, v in self._s.items() if isinstance(v, (int, float))})
        out.update(self.config)
        for k in ("sp_fetches", "sp_kv_head_tokens"):  # the denominators of the totals
            if k in g:
                out[k] = g[k]
        n = g.get("sp_fetches")
        if n:
            for key in ("k_bytes", "v_bytes", "meta_bytes", "scale_bytes", "level_bytes",
                        "plane_bytes", "requests"):
                out[f"{key}_per_fetch"] = g.get(f"sp_{key}", 0.0) / n
            for key in ("tail_pages", "sink_pages", "sel_pages", "sel_k_bytes",
                        "sel_v_bytes", "budget_bytes"):
                if f"sp_{key}" in g:
                    out[f"{key}_per_fetch"] = g[f"sp_{key}"] / n
            for b in sp.BITS:
                out[f"blocks_b{b}_per_fetch"] = g.get(f"sp_blocks_b{b}", 0.0) / n
                kv = g.get(f"sp_k_bytes_b{b}", 0.0) + g.get(f"sp_v_bytes_b{b}", 0.0)
                out[f"kv_bytes_b{b}_per_fetch"] = kv / n
            tot = sum(g.get(f"sp_{k}", 0.0) for k in ("k_bytes", "v_bytes", "meta_bytes",
                                                      "scale_bytes", "level_bytes",
                                                      "plane_bytes"))
            out["bytes_per_fetch"] = tot / n
            kvt = g.get("sp_kv_head_tokens") or 1.0
            out["bytes_per_token_kv_head"] = tot / kvt
            out["dense_ref_bytes_per_token_kv_head"] = g.get("sp_dense_ref_bytes", 0.0) / kvt
            if g.get("sp_dense_ref_bytes"):
                out["ratio_vs_shared_dense"] = tot / g["sp_dense_ref_bytes"]
            if g.get("sp_requests"):
                out["bytes_per_request"] = tot / g["sp_requests"]
                # the request mix of one fetch in the record vocabulary (request_pricing)
                out["requests"] = g["sp_requests"] / n
                out["beats_per_request"] = tot / g["sp_requests"] / 32
            out["bytes_read"] = tot / n  # per fetch, the request mix's bytes
        for b in (6, 4, 2):
            nb = g.get(f"n_logit_b{b}")
            if nb:
                mean = g[f"sum_logit_err_b{b}"] / nb
                out[f"logit_err_mean_b{b}"] = mean
                out[f"logit_err_rms_b{b}"] = math.sqrt(max(g[f"sum_logit_err2_b{b}"] / nb, 0))
        if self._engine is not None and getattr(self, "_engine_stats", None) is None:
            self._engine.flush()  # batch "forward": the kept frames are counted when sent
        eng = getattr(self, "_engine_stats", None) or (
            self._engine.totals() if self._engine is not None else None)
        if eng:  # the run's engine (shared by every layer): its totals, not this layer's
            out.update(eng)
            out["engine_backend"] = (self.engine_spec or {}).get("backend", "fastsim")
            out["engine_run_id"] = self._engine.run_id  # the engine object of this run
            out["engine_frames_sent"] = self._engine_sent  # this layer's frames
            ident = getattr(self, "_engine_identity", None) or (
                self._engine.identity if self._engine is not None else None)
            if ident:  # what ran, as the engine read it when its session opened
                out["engine_identity"] = dict(ident)
        if "check_mismatches" in g:
            out["check_mismatches"] = int(g["check_mismatches"])
            out["checked_frames"] = int(g.get("checked_frames", 0))
        for k in ("den_zero_rows", "ref_violations", "pr_rows"):
            if k in g:
                out[k] = int(g[k])
        for key, acc in getattr(self, "_regs", {}).items():  # per-layer least-squares slopes
            sx, sy, sxx, sxy, nn_ = (float(v) for v in acc)
            dn = nn_ * sxx - sx * sx
            if nn_ >= 3 and dn > 0:
                name = {"add_bits": "pr_add_bits_slope", "mdl_bits": "pr_mdl_bits_slope"}.get(
                    key, f"pr_{key}")
                out[name] = (nn_ * sxy - sx * sy) / dn
        return out


__all__ = ["ScaledPageAttention"]
