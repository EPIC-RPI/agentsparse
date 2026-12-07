"""Golden functions of precision-scaled, packed-page sparse attention (NumPy reference and
the torch fast paths the policy ``scaled_page_attention`` runs).

The design (of the precision-scaled paged-attention study, stated here in full): keys int8
with one scale per channel per KV head, values int8 with one scale per token (the A1 quantization of
``units.block_attention``); every int8 element is **fragmented at write time** into four
2-bit slices, most significant first (BitWeaver, ICS '25, section 4.1, which splits FP16
into 4, 4 and 8 bits; here 2, 2, 2, 2 bits so a page reads at 2, 4, 6 or 8 bits); a query
ranks the candidate pages and the rank sets how many slices of a page are read; truncated
low bits are **padded with an adjustment value** and values whose retained bits say "near
zero" can be zeroed (BitWeaver section 6, adjustment term and subnormal filter, here on
integers); attention over the fetched pages in integer arithmetic with a base-2 exponent
from a small table, in one pass (online reference) or two.

Integer conventions (all exact; the torch paths agree bit for bit with the NumPy ones):

- ``truncate(x, bits, repr, pad, zero_filter)``: ``x`` int8 in ``[-127, 127]``, ``k = 8 -
  bits`` low bits dropped. ``repr="twos"`` (two's complement): ``hi = x >> k`` (floor),
  result ``hi * 2**k + p``; the filter zeroes ``hi in (0, -1)`` (``|x|`` under ``2**k``).
  ``repr="signmag"`` (sign and 7-bit magnitude): ``m = |x| >> k``, result ``sign(x) * (m *
  2**k + p)``, zero kept positive; the filter zeroes ``m == 0``. ``p = pad_value(bits,
  pad) = floor(pad * (2**k - 1))`` for a fraction ``pad`` in ``[0, 1]`` (0.5 gives 0x7F at
  ``k = 8``, the paper's value). ``bits = 8`` is the identity. Results stay in ``[-128,
  127]``, so a dot product of 128 of them with an int8 query is exact in float32.
- **Page-local key levels** (``level_code``, ``level_value``; the policy's
  ``key_levels="page"``): instead of the int8 key, a key is stored as an unsigned byte
  relative to its page's per-channel min and max (the Quest metadata), so the high slices
  are a page-local ``bits``-bit code; read back as ``lo + round((hi - lo) L / 255)``. The
  read then needs the page's min/max (``2 D`` int8 bytes) besides its slices.
- A **page** of ``T`` tokens of one KV head is stored as ``[sv: T x uint16][slice 0] ..
  [slice 3]``; slice ``j`` holds bits ``7-2j, 6-2j`` of every key then every value (token
  major, channel order, four 2-bit lanes per byte, lane ``e % 4`` at bits ``2 (e % 4)``),
  ``G = T D / 2`` bytes. Reading ``bits / 2`` slices (one contiguous range from the page
  start) gives the page at ``bits``.
- **Tier rule**: ``tiers`` = ``((8, n8), (6, n6), (4, n4), (2, n2))`` in that order (any
  subset); the candidate of rank ``r`` (0 = best block score, ties to the lower block
  index) is read at the bits of the first tier whose cumulative count exceeds ``r``; ranks
  beyond the sum are not read. The sink and newest pages are read at 8 bits.
- **Exponent**: per query the host sends ``kappa_q`` (uint16, ``kappa = kappa_q *
  2**-kf`` = score scale x 1/sqrt(d) x log2(e)). ``y = floor(s * kappa_q / 2**(kf - 8))``
  (8 fractional bits, base 2). With an integer reference ``M``: ``u = 256 M - y >= 0``,
  ``n = u >> 8``, ``i = (u >> (8 - F)) & (2**F - 1)``, ``e = LUT[i] >> n`` with ``LUT[i] =
  round(2**W * 2**(-i / 2**F))`` (``W + 1``-bit entries). ``acc_c = sum_t e_t sv_t v_tc``,
  ``den = sum_t e_t``; the host multiplies ``acc / den`` by the value-scale unit.
  ``two_pass``: ``M = ceil(max_t y_t / 256)``; ``fixed_ref``: ``M`` from the best Quest
  bound of the attended pages (known before any key arrives; page mode only);
  ``online``: entries in order, ``M`` the running ceiling, ``acc`` and ``den`` shifted
  right (floor) by the increase whenever it grows.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from .spa_core import (  # noqa: F401  (the torch-free primitives, re-exported)
    BITS,
    FORMS,
    FY,
    QMAX,
    REPRS,
    _byte,
    _unbyte,
    attend,
    centroid_score,
    cluster_boundary,
    exp2_neg,
    exp_lut,
    fragment,
    kappa_fixed,
    level_code,
    level_value,
    logit2,
    pad_value,
    page_bytes,
    rank_blocks,
    reconstruct,
    ref_ceil,
    tail_pages,
    tier_of_rank,
    truncate,
)


# --------------------------------------------------------------------------- truncation
def truncate_torch(x: torch.Tensor, bits: int, repr: str = "twos",  # noqa: A002
                   pad: float = 0.5, zero_filter: bool = False) -> torch.Tensor:
    """``truncate`` on a float tensor of int8 values (returns floats of the same values)."""
    if bits == 8:
        return x.clone()
    k = 8 - bits
    p = float(pad_value(bits, pad))
    s = float(1 << k)
    if repr == "twos":
        hi = torch.floor(x / s)
        out = hi * s + p
        if zero_filter:
            out = torch.where((hi == 0) | (hi == -1), torch.zeros_like(out), out)
        return out
    m = torch.floor(x.abs() / s)
    out = torch.where(x < 0, -1.0, 1.0) * (m * s + p)
    if zero_filter:
        out = torch.where(m == 0, torch.zeros_like(out), out)
    return out


# --------------------------------------------------------------------------- page levels
def truncate_levels(x: Any, bits: int, lo: Any, hi: Any, pad: float = 0.5) -> np.ndarray:
    """The value a key reads back as at ``bits`` with page-local levels."""
    return level_value(level_code(x, lo, hi), bits, lo, hi, pad)


def truncate_levels_torch(x: torch.Tensor, bits: int, lo: torch.Tensor, hi: torch.Tensor,
                          pad: float = 0.5) -> torch.Tensor:
    """``truncate_levels`` on float tensors of int8 values (``lo``, ``hi`` broadcast)."""
    if bits == 8:
        return x.clone()
    r = hi - lo
    c = torch.where(r > 0, torch.floor(((x - lo) * 510 + r) / torch.clamp_min(2 * r, 1)),
                    torch.zeros_like(x))
    k = 8 - bits
    lv = torch.floor(c / float(1 << k)) * float(1 << k) + float(pad_value(bits, pad))
    return lo + torch.floor((r * lv * 2 + 255) / 510)


# --------------------------------------------------------------------------- storage
def write_page(keys: Any, values: Any, sv: Any, repr: str = "twos") -> bytes:  # noqa: A002
    """The bytes of one page: ``keys``, ``values`` ``(T, D)`` int8, ``sv`` ``(T,)`` uint16
    per-token value scales. ``[sv little-endian][slice 0: keys, values] .. [slice 3]``."""
    k = np.asarray(keys, dtype=np.int64)
    v = np.asarray(values, dtype=np.int64)
    s = np.asarray(sv, dtype=np.int64)
    if k.shape != v.shape or k.ndim != 2 or s.shape != (k.shape[0],):
        raise ValueError("keys and values (T, D), sv (T,)")
    if (k.shape[0] * k.shape[1]) % 4:
        raise ValueError("T * D must be a multiple of 4 (whole bytes per slice)")
    out = bytearray()
    for t in s:
        out += int(t).to_bytes(2, "little")
    fk, fv = fragment(k, repr), fragment(v, repr)
    for j in range(4):
        lanes = np.concatenate([fk[j].reshape(-1), fv[j].reshape(-1)])
        packed = lanes.reshape(-1, 4) << (2 * np.arange(4))
        out += bytes(packed.sum(1).astype(np.uint8).tolist())
    return bytes(out)


def read_page(data: bytes, t: int, d: int, bits: int, repr: str = "twos",  # noqa: A002
              pad: float = 0.5, zero_filter: bool = False
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read ``page_bytes(t, d, bits)`` bytes of a page (more are ignored): ``(keys,
    values, sv)`` as the unit reconstructs them."""
    need = page_bytes(t, d, bits)
    if len(data) < need:
        raise ValueError(f"a page at {bits} bits needs {need} bytes")
    buf = np.frombuffer(data[:need], dtype=np.uint8).astype(np.int64)
    sv = buf[0:2 * t:2] | (buf[1:2 * t:2] << 8)
    g = t * d // 2
    sl = np.zeros((4, 2 * t * d), dtype=np.int64)
    for j in range(bits // 2):
        raw = buf[2 * t + j * g: 2 * t + (j + 1) * g]
        sl[j] = ((raw[:, None] >> (2 * np.arange(4))) & 3).reshape(-1)
    rec = reconstruct(sl, bits, repr, pad, zero_filter)
    return rec[:t * d].reshape(t, d), rec[t * d:].reshape(t, d), sv


# --------------------------------------------------------------------------- tiers
def parse_tiers(spec: str | Sequence[Sequence[int]]) -> tuple[tuple[int, int], ...]:
    """``"8:4,4:8"`` (or pairs) -> ``((8, 4), (4, 8))``: bits in decreasing order, counts
    >= 0, at least one block in all."""
    if isinstance(spec, str):
        pairs = [tuple(int(v) for v in part.split(":")) for part in spec.split(",") if part]
    else:
        pairs = [tuple(int(v) for v in p) for p in spec]
    if not pairs or any(len(p) != 2 for p in pairs):
        raise ValueError("tiers: 'bits:count,...', for example '8:4,4:8'")
    bits = [p[0] for p in pairs]
    if any(b not in BITS for b in bits) or bits != sorted(set(bits), reverse=True):
        raise ValueError(f"tier bits from {BITS}, each once, in decreasing order")
    if any(p[1] < 0 for p in pairs) or sum(p[1] for p in pairs) < 1:
        raise ValueError("tier counts are >= 0 and select at least one block")
    return tuple((p[0], p[1]) for p in pairs)  # type: ignore[misc]


def tier_of_rank_torch(rank: torch.Tensor, tiers: Sequence[tuple[int, int]]) -> torch.Tensor:
    out = torch.zeros_like(rank)
    lo = 0
    for bits, n in tiers:
        out = torch.where((rank >= lo) & (rank < lo + n), torch.full_like(rank, bits), out)
        lo += n
    return out


# --------------------------------------------------------------------------- exponent
def exp2_neg_torch(y: torch.Tensor, m: torch.Tensor, w: int = 16, f: int = 6
                   ) -> torch.Tensor:
    """``exp2_neg`` on float64 tensors holding integers (``m`` broadcast over ``y``)."""
    u = m * float(1 << FY) - y
    if bool((u < 0).any()):
        raise ValueError("the reference must not be below any logit")
    n = torch.floor(u / float(1 << FY))
    i = torch.remainder(torch.floor(u / float(1 << (FY - f))), float(1 << f)).long()
    lut = torch.as_tensor(exp_lut(w, f), dtype=torch.float64, device=y.device)
    e = torch.floor(lut[i.clamp(0, (1 << f) - 1)] / torch.exp2(n.clamp(0, 62)))
    return torch.where(n > w + 1, torch.zeros_like(e), e)


def logit2_torch(s: torch.Tensor, kappa_q: torch.Tensor, kf: torch.Tensor) -> torch.Tensor:
    """``logit2`` on float64 (exact: ``|s kappa_q|`` < 2**38)."""
    return torch.floor(s.double() * kappa_q / torch.exp2(kf - FY))


# --------------------------------------------------------------------------- plane ranking
# Bit planes as the selector (an alternative to the study's design, measured beside it):
# the top one or two 2-bit planes of the keys of many pages give approximate scores; the
# remaining planes and the values are read only for the pages that score high, so pages end
# at different precisions by their measured approximate contribution.
def plane_bytes(t: int, d: int, planes: int = 1) -> int:
    """Bytes of ``planes`` 2-bit key planes of a page of ``t`` tokens and ``d`` channels
    (one plane: ``t d / 4``; 512 bytes at T = 16, D = 128, twice the page's min/max)."""
    return planes * t * d // 4


def plane_keys(x: Any, planes: int, repr: str = "twos", pad: float = 0.5,  # noqa: A002
               lo: Any = None, hi: Any = None, zero_filter: bool = False) -> np.ndarray:
    """Keys as read from their first ``planes`` 2-bit planes (``bits = 2 planes``): the
    truncated int8 code (``truncate``) or, with the page's per-channel ``lo``/``hi``, the
    page-local code (``truncate_levels``)."""
    if planes not in (1, 2, 3, 4):
        raise ValueError("planes: 1 to 4")
    if (lo is None) != (hi is None):
        raise ValueError("page levels need both lo and hi")
    if lo is None:
        return truncate(x, 2 * planes, repr, pad, zero_filter)
    return truncate_levels(x, 2 * planes, lo, hi, pad)


def approx_page_mass(z: Any, page_of: Any, npages: int) -> np.ndarray:
    """Approximate attention mass per page of one fetch row: ``z`` ``(G, S)`` real logits of
    the frame's ``G`` queries over the ``S`` tokens the row attends (candidate pages' tokens
    from their planes, the always-read pages' exactly), ``page_of`` ``(S,)`` the candidate
    page of each token (``-1``: none). Each query's softmax over the ``S`` tokens, summed
    per page, averaged over the queries: ``(npages,)``."""
    za = np.atleast_2d(np.asarray(z, dtype=np.float64))
    po = np.asarray(page_of, dtype=np.int64)
    p = np.exp(za - za.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    out = np.zeros(npages)
    for j in range(npages):
        out[j] = p[:, po == j].sum(1).mean()
    return out


def rank_quality(score: Any, mass: Any, n: int) -> dict[str, float]:
    """How well ``score`` ranks pages of true ``mass`` (one row, candidates only): the
    Spearman correlation of the ranks (``rank_blocks``: descending, ties to the lower
    index), the overlap of the top ``n`` of both, the share of the mass the top ``n`` of
    ``score`` capture, and the share the top ``n`` of ``mass`` itself capture."""
    sc, m = np.asarray(score, dtype=np.float64), np.asarray(mass, dtype=np.float64)
    allc = np.ones(len(m), dtype=bool)
    rs, rm = rank_blocks(sc, allc).astype(np.float64), rank_blocks(m, allc).astype(np.float64)
    ds, dm = rs - rs.mean(), rm - rm.mean()
    den = math.sqrt(float((ds * ds).sum() * (dm * dm).sum()))
    tot = max(float(m.sum()), 1e-30)
    return {"spearman": float((ds * dm).sum()) / max(den, 1e-30),
            "overlap": float(((rs < n) & (rm < n)).sum()) / n,
            "captured": float(m[rs < n].sum()) / tot,
            "oracle": float(m[rm < n].sum()) / tot}


def two_stage(bound: Any, approx: Any, n: int, widen: int) -> np.ndarray:
    """Pages selected in two rounds: the top ``widen n`` by the Quest ``bound`` (round one:
    the metadata), then the top ``n`` of those by ``approx`` (round two: their planes).
    Returns the selected page indices in ``approx`` order."""
    b, a = np.asarray(bound, dtype=np.float64), np.asarray(approx, dtype=np.float64)
    allc = np.ones(len(b), dtype=bool)
    first = rank_blocks(b, allc) < widen * n
    ra = rank_blocks(np.where(first, a, -np.inf), allc)
    sel = np.nonzero((ra < n) & first)[0]
    return sel[np.argsort(ra[sel], kind="stable")]


def rank_bytes(ncand: float, n: int, planes: int, widen: int, t: int, d: int,
               levels: bool) -> float:
    """Bytes one fetch row reads to rank its candidates. ``planes = 0``: the Quest
    metadata (``2 d`` per page). ``widen = 0``: ``planes`` key planes of every candidate,
    plus its min/max with page-local ``levels``. Otherwise the metadata of every
    candidate, then the planes of the top ``widen n`` (their min/max came with the
    metadata). Planes of pages the read then selects are reused, not read again."""
    meta = 2 * d * ncand
    if planes == 0:
        return meta
    if widen == 0:
        return plane_bytes(t, d, planes) * ncand + (meta if levels else 0.0)
    return meta + plane_bytes(t, d, planes) * min(widen * n, ncand)


def plane_read_bytes(kb: int, vb: int, planes: int, t: int, d: int) -> int:
    """Bytes of the read of a selected page at key bits ``kb`` and value bits ``vb`` whose
    first ``planes`` key planes were fetched for ranking (reused, not read again): the
    remaining key planes, the value planes and the value scales (keys and values in
    separate regions, each slice-major)."""
    return (plane_bytes(t, d, max(kb // 2 - planes, 0)) + plane_bytes(t, d, vb // 2)
            + 2 * t)


def plane_fetch_bytes(ncand: int, reads: Sequence[tuple[int, int]], planes: int,
                      widen_pages: int, t: int, d: int, levels: bool) -> int:
    """Bytes of one fetch row selected by planes (``rank="planes"``), the always-read pages
    left out: the ranking signal (``rank_bytes`` with ``widen_pages`` pages ranked by their
    planes, 0 = every candidate without metadata) and every selected page's
    ``plane_read_bytes``. ``reads``: (key bits, value bits) of each selected page."""
    if widen_pages:
        rank = 2 * d * ncand + plane_bytes(t, d, planes) * min(widen_pages, ncand)
    else:
        rank = plane_bytes(t, d, planes) * ncand + (2 * d * ncand if levels else 0)
    return rank + sum(plane_read_bytes(kb, vb, planes, t, d) for kb, vb in reads)


# --------------------------------------------------------------------------- clustered pages
# Clustered pages scored by their centroids (STARC, ASPLOS '26, section 5 and Algorithm 1;
# the study's main design): every complete 64-token segment of a KV head
# is clustered (cosine K-means of its keys), its tokens laid out by cluster and cut into
# 16-token pages; each page carries one int8 centroid, scored against the int8 query frame.
def centroid_int8(cent: Any, sk: Any) -> tuple[np.ndarray, float]:
    """The int8 centroids of one KV head as the unit stores them: ``cent`` ``(P, D)`` the
    float centroids (means of the pages' normalised keys), ``sk`` ``(D,)`` the per-channel
    key scales. The centroids are taken into the key integer domain (``cent / sk``) and
    quantised with one symmetric scale for the head (``absmax / 127``, 1 for all zeros;
    round half to even, the injector's rule). Returns ``(codes, scale)``: ``cent`` is about
    ``codes * scale * sk``."""
    x = np.asarray(cent, dtype=np.float64) / np.asarray(sk, dtype=np.float64)
    amax = float(np.abs(x).max()) if x.size else 0.0
    scale = amax / QMAX if amax > 0 else 1.0
    return np.clip(np.round(x / scale), -QMAX, QMAX).astype(np.int64), scale


def quest_fetch_bytes(pos: int, n: int, t: int = 16, d: int = 128, sink: bool = True) -> int:
    """Total bytes of the Quest read of ``n`` pages at 8 bits for the decode row at ``pos``
    (``scaled_page_attention`` with ``mode="page"``, as it counts them): the candidates are
    the pages before the one holding ``pos`` (the sink page 0 excluded with ``sink``);
    with more candidates than ``n`` the metadata pass reads ``2 d`` bytes of min/max per
    candidate and ``n`` pages are read, otherwise every candidate is read and no metadata;
    the newest page and (once complete) the sink page are always read. Every page read at
    8 bits is ``page_bytes(t, d, 8)``."""
    full = pos // t
    sk = 1 if sink and full >= 1 else 0
    ncand = full - sk
    page = page_bytes(t, d, 8)
    if ncand > n:
        return 2 * d * ncand + (n + 1 + sk) * page
    return (ncand + 1 + sk) * page


def fit_tiers(avail: float, tiers: Sequence[tuple[int, int]], costs: Sequence[float]
              ) -> tuple[int, ...]:
    """Page counts per tier within ``avail`` bytes: tiers in order, each takes as many pages
    as fit (at most its count), at ``costs[i]`` bytes per page read."""
    out, left = [], float(avail)
    for (_, n), c in zip(tiers, costs, strict=True):
        k = max(0, min(int(n), int(left // c))) if left > 0 else 0
        out.append(k)
        left -= k * c
    return tuple(out)


def budget_tiers(budget: float, ncand: int, fixed: float, meta: float,
                 tiers: Sequence[tuple[int, int]], costs: Sequence[float]
                 ) -> tuple[tuple[int, ...], bool]:
    """The tier counts of one fetch row under a total byte ``budget`` (``budget`` option):
    ``fixed`` bytes of the always-read pages, ``meta`` bytes of ranking metadata per
    candidate. If every candidate fits in the first tier without a metadata pass, no
    ranking (``ranked`` False); otherwise the metadata of every candidate is paid first.
    Returns ``(counts, ranked)``; counts of 0 when the budget cannot even pay the
    metadata."""
    free = fit_tiers(budget - fixed, tiers, costs)
    if ncand <= free[0]:
        return free, False
    return fit_tiers(budget - fixed - meta * ncand, tiers, costs), True


def kmeans_macs(tokens: int, k: int = 4, d: int = 128, iters: int = 16) -> dict[str, int]:
    """Multiply-accumulates of STARC's clustering of ``tokens`` keys of one KV head
    (cosine K-means, ``k`` clusters, ``iters`` Lloyd iterations; ``block_topk.cosine_kmeans``):
    normalisation ``tokens d`` (plus one square root and divide per key), per iteration the
    similarity to every centroid ``tokens k d`` and the centroid means ``tokens d``
    additions. ``iters`` is the cap; the run stops when no label changes."""
    norm = tokens * d
    per = tokens * k * d + tokens * d
    return {"normalise": norm, "per_iteration": per, "total": norm + iters * per}


__all__ = ["BITS", "FORMS", "REPRS", "attend", "exp2_neg", "exp2_neg_torch", "exp_lut",
           "budget_tiers", "centroid_int8", "centroid_score", "cluster_boundary",
           "fit_tiers", "kmeans_macs", "quest_fetch_bytes", "tail_pages",
           "fragment", "kappa_fixed", "level_code", "level_value", "logit2", "logit2_torch",
           "page_bytes", "pad_value", "parse_tiers", "rank_blocks", "read_page",
           "approx_page_mass", "plane_bytes", "plane_fetch_bytes", "plane_keys",
           "plane_read_bytes", "rank_bytes", "rank_quality",
           "two_stage",
           "reconstruct", "ref_ceil", "tier_of_rank", "tier_of_rank_torch", "truncate",
           "truncate_levels", "truncate_levels_torch", "truncate_torch", "write_page"]
