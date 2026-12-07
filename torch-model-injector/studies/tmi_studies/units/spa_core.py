"""The torch-free integer primitives of precision-scaled page attention (NumPy only).

``units.scaled_page`` re-exports every name here beside its torch fast paths; this module
exists so the fused-frame golden (``units.spa_frame``) runs without torch. The conventions
are stated in ``units.scaled_page``'s docstring.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

BITS = (8, 6, 4, 2)  #: the precisions a page can be read at (slices of 2 bits)
REPRS = ("twos", "signmag")
FORMS = ("two_pass", "fixed_ref", "online")
FY = 8  #: fractional bits of the base-2 logit y
QMAX = 127


def pad_value(bits: int, pad: float) -> int:
    """The adjustment value written into the ``8 - bits`` truncated low bits."""
    k = 8 - int(bits)
    if not 0.0 <= pad <= 1.0:
        raise ValueError("pad is a fraction of the truncated range, in [0, 1]")
    return int(math.floor(pad * ((1 << k) - 1)))



def truncate(x: Any, bits: int, repr: str = "twos", pad: float = 0.5,  # noqa: A002
             zero_filter: bool = False) -> np.ndarray:
    """The value an int8 element reads back as at ``bits`` (module docstring)."""
    if bits not in BITS:
        raise ValueError(f"bits must be one of {BITS}")
    if repr not in REPRS:
        raise ValueError(f"repr must be one of {REPRS}")
    a = np.asarray(x, dtype=np.int64)
    if a.size and (a.min() < -QMAX or a.max() > QMAX):
        raise ValueError("elements are symmetric int8 in [-127, 127]")
    if bits == 8:
        return a.copy()
    k = 8 - bits
    p = pad_value(bits, pad)
    if repr == "twos":
        hi = a >> k
        out = hi * (1 << k) + p
        if zero_filter:
            out = np.where((hi == 0) | (hi == -1), 0, out)
        return out
    m = np.abs(a) >> k
    out = np.where(a < 0, -1, 1) * (m * (1 << k) + p)
    if zero_filter:
        out = np.where(m == 0, 0, out)
    return out



def level_code(x: Any, lo: Any, hi: Any) -> np.ndarray:
    """Write-time page-local key code (option ``key_levels="page"``): an int8 key ``x`` of a
    channel whose page minimum and maximum are ``lo <= x <= hi`` (the page's Quest
    metadata) is stored as the unsigned byte ``c = round_half_up((x - lo) 255 / r)``, ``r =
    hi - lo`` (``c = 0`` when ``r = 0``). Its four 2-bit slices are written most significant
    first as any stored byte; the first ``bits / 2`` slices are a page-local ``bits``-bit
    code of the key."""
    a, l_, h = (np.asarray(v, dtype=np.int64) for v in (x, lo, hi))
    r = h - l_
    if (a < l_).any() or (a > h).any() or (np.abs(a) > QMAX).any():
        raise ValueError("lo <= x <= hi, symmetric int8")
    return np.where(r > 0, ((a - l_) * 510 + r) // np.maximum(2 * r, 1), 0)



def level_value(code: Any, bits: int, lo: Any, hi: Any, pad: float = 0.5) -> np.ndarray:
    """Read-time reconstruction of a page-local code from its first ``bits / 2`` slices:
    ``L = (c >> k) 2**k + p`` (``k = 8 - bits``, ``p = pad_value(bits, pad)``), mapped back
    to the int8 domain as ``lo + round_half_up(r L / 255)``. At 8 bits this returns the
    original key exactly (``r <= 254``, so the step ``r / 255`` is below one); every result
    lies in ``[lo, hi]``, so the page's min/max still bound the read keys."""
    if bits not in BITS:
        raise ValueError(f"bits must be one of {BITS}")
    c, l_, h = (np.asarray(v, dtype=np.int64) for v in (code, lo, hi))
    k = 8 - bits
    lv = ((c >> k) << k) + (pad_value(bits, pad) if k else 0)
    return l_ + ((h - l_) * lv * 2 + 255) // 510



def _byte(x: np.ndarray, repr: str) -> np.ndarray:  # noqa: A002
    if repr == "twos":
        return x.astype(np.int64) & 0xFF
    return ((x < 0).astype(np.int64) << 7) | np.abs(x).astype(np.int64)



def _unbyte(b: np.ndarray, repr: str) -> np.ndarray:  # noqa: A002
    if repr == "twos":
        return np.where(b >= 128, b - 256, b)
    return np.where(b >= 128, -(b & 0x7F), b & 0x7F)



def fragment(x: Any, repr: str = "twos") -> np.ndarray:  # noqa: A002
    """Write-time fragmentation: int8 elements -> four 2-bit slices ``(4, *x.shape)``,
    slice 0 = the two most significant bits of the stored byte."""
    b = _byte(np.asarray(x, dtype=np.int64), repr)
    return np.stack([(b >> (6 - 2 * j)) & 3 for j in range(4)])



def reconstruct(slices: np.ndarray, bits: int, repr: str = "twos",  # noqa: A002
                pad: float = 0.5, zero_filter: bool = False) -> np.ndarray:
    """Read-time reconstruction from the first ``bits / 2`` slices (the others are not
    read): the retained bits, the adjustment value in the low bits, the zero filter."""
    n = bits // 2
    k = 8 - bits
    hi_byte = np.zeros(slices.shape[1:], dtype=np.int64)
    for j in range(n):
        hi_byte |= slices[j].astype(np.int64) << (6 - 2 * j)
    if bits == 8:
        return _unbyte(hi_byte, repr)
    p = pad_value(bits, pad)
    if repr == "twos":
        val = _unbyte(hi_byte, repr)  # = hi * 2**k
        out = val + p
        if zero_filter:
            out = np.where((val == 0) | (val == -(1 << k)), 0, out)
        return out
    sign = hi_byte >> 7
    m = hi_byte & 0x7F  # = (|x| >> k) << k
    out = np.where(sign == 1, -1, 1) * (m + p)
    if zero_filter:
        out = np.where(m == 0, 0, out)
    return out



def page_bytes(t: int, d: int, bits: int) -> int:
    """Bytes read for one page at ``bits``: the scales and ``bits / 2`` slices."""
    return 2 * t + (bits // 2) * (t * d // 2)



def tier_of_rank(rank: Any, tiers: Sequence[tuple[int, int]]) -> np.ndarray:
    """Bits each rank is read at (0 = not read)."""
    r = np.asarray(rank, dtype=np.int64)
    out = np.zeros_like(r)
    lo = 0
    for bits, n in tiers:
        out = np.where((r >= lo) & (r < lo + n), bits, out)
        lo += n
    return out



def rank_blocks(score: Any, cand: Any) -> np.ndarray:
    """Rank of every block among the candidates (descending score, ties to the lower
    index); non-candidates rank after every candidate."""
    s = np.where(np.asarray(cand, dtype=bool), np.asarray(score, dtype=np.float64), -np.inf)
    order = np.argsort(-s, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank



def exp_lut(w: int = 16, f: int = 6) -> np.ndarray:
    """``LUT[i] = round(2**w * 2**(-i / 2**f))``, ``i < 2**f`` (entry 0 is ``2**w``)."""
    i = np.arange(1 << f, dtype=np.float64)
    return np.floor((2.0 ** w) * np.exp2(-i / (1 << f)) + 0.5).astype(np.int64)



def kappa_fixed(kappa: float, bits: int = 16) -> tuple[int, int]:
    """``kappa`` (> 0) as ``(kappa_q, kf)`` with ``kappa_q`` in ``[2**(bits-1), 2**bits)``."""
    if not kappa > 0:
        raise ValueError("kappa must be positive")
    m, e = math.frexp(kappa)  # kappa = m 2**e, m in [0.5, 1)
    kf = bits - e
    q = int(math.floor(kappa * 2.0 ** kf + 0.5))
    if q >= 1 << bits:
        q, kf = q >> 1, kf - 1
    return q, kf



def logit2(s: Any, kappa_q: int, kf: int) -> np.ndarray:
    """``y = floor(s kappa_q / 2**(kf - 8))``: base-2 logits with 8 fractional bits."""
    a = np.asarray(s, dtype=np.int64) * int(kappa_q)
    sh = kf - FY
    return a >> sh if sh >= 0 else a << (-sh)



def ref_ceil(y_max: int) -> int:
    """The integer reference ``ceil(y_max / 256)``."""
    return -((-int(y_max)) >> FY)



def exp2_neg(y: Any, m: int, w: int = 16, f: int = 6) -> np.ndarray:
    """``2**(y/256 - m)`` from the table, ``y <= 256 m`` (``e = LUT[i] >> n``)."""
    u = (int(m) << FY) - np.asarray(y, dtype=np.int64)
    if u.size and u.min() < 0:
        raise ValueError("the reference must not be below any logit")
    n = u >> FY
    i = (u >> (FY - f)) & ((1 << f) - 1)
    lut = exp_lut(w, f)
    return np.where(n > w + 1, 0, lut[i] >> np.minimum(n, 63))



def attend(s: Any, sv: Any, v: Any, kappa_q: int, kf: int, *, form: str = "two_pass",
           ref: int | None = None, block_of: Any = None, w: int = 16, f: int = 6
           ) -> tuple[np.ndarray, int]:
    """Integer softmax-weighted sum of one query: ``s`` ``(N,)`` exact token scores in
    processing order, ``sv`` ``(N,)`` uint16 value scales, ``v`` ``(N, D)`` reconstructed
    values. Returns ``(acc (D,), den)``. ``fixed_ref`` needs ``ref`` (the integer
    reference from the metadata bound); ``online`` updates the reference at the end of
    each block (``block_of`` ``(N,)``: the entry each token belongs to, non-decreasing)."""
    if form not in FORMS:
        raise ValueError(f"form must be one of {FORMS}")
    y = logit2(s, kappa_q, kf)
    sva = np.asarray(sv, dtype=np.int64)
    va = np.asarray(v, dtype=np.int64)
    if form in ("two_pass", "fixed_ref"):
        m = ref_ceil(int(y.max())) if form == "two_pass" else int(ref)  # type: ignore[arg-type]
        e = exp2_neg(y, m, w, f)
        return (e * sva) @ va, int(e.sum())
    blk = np.zeros(len(y), dtype=np.int64) if block_of is None else np.asarray(block_of)
    acc = np.zeros(va.shape[1], dtype=np.int64)
    den = 0
    m = None
    for b in np.unique(blk):  # entries in processing order (sorted ids)
        idx = np.nonzero(blk == b)[0]
        mb = ref_ceil(int(y[idx].max()))
        if m is None:
            m = mb
        elif mb > m:
            acc >>= (mb - m)  # floor shift of the running sums (int64: arithmetic)
            den >>= (mb - m)
            m = mb
        e = exp2_neg(y[idx], m, w, f)
        acc += (e * sva[idx]) @ va[idx]
        den += int(e.sum())
    return acc, den



def centroid_score(q: Any, codes: Any) -> np.ndarray:
    """Exact integer score of every page of one frame: ``q`` ``(G, D)`` the int8 queries of
    the frame (key scales folded in, one scale for the frame), ``codes`` ``(P, D)`` the int8
    centroids; ``sum_g q_g . mu_p`` (= ``(sum_g q_g) . mu_p``, the sum is linear). The rank
    is ``rank_blocks`` of it (ties to the lower page index)."""
    qq = np.atleast_2d(np.asarray(q, dtype=np.int64))
    return np.asarray(codes, dtype=np.int64) @ qq.sum(0)



def cluster_boundary(prefill_end: int, segment: int = 64) -> int:
    """First position of the unclustered tail when the cache is clustered once, at prefill
    (``cluster_at="prefill"``): the complete segments before ``prefill_end`` (the first
    position a decode step appends) are clustered; every later token stays unclustered and
    is read at 8 bits."""
    if prefill_end < 0 or segment < 1:
        raise ValueError("prefill_end >= 0, segment >= 1")
    return segment * (prefill_end // segment)



def tail_pages(pos: int, start: int, t: int = 16) -> int:
    """Pages of ``t`` slots the always-read tail ``start .. pos`` occupies (a partial page
    is read whole)."""
    return -(-(pos + 1 - start) // t) if pos >= start else 0


__all__ = [
    "BITS", "FORMS", "FY", "QMAX", "REPRS", "pad_value", "truncate", "level_code",
    "level_value", "fragment", "reconstruct", "page_bytes", "tier_of_rank", "rank_blocks",
    "exp_lut", "kappa_fixed", "logit2", "ref_ceil", "exp2_neg", "attend", "centroid_score",
    "cluster_boundary", "tail_pages"]
