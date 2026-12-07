"""The fused frame of the clustered, precision-scaled page-attention engine, bit-exact
(NumPy only: no torch). This docstring is the specification of the frame and of the KV
image (``attend_frame``, ``write_kv_image``); the engine's simulated and card frames are
judged against this module.

A **frame** is one decode step of one KV head with its ``G`` query heads, which share one
selection. The engine reads one *descriptor* and the ``G`` int8 queries, reads the KV
head's resident *image* by the fetches recorded in the trace, and returns ``acc`` and
``den`` per query. Every rule below is the one ``scaled_page_attention`` measured
(``softmax="frame"``, clustered packed pages, int8 centroids, the prefill boundary); the
policy computes the same integers on the GPU and checks sampled frames against this module.

**Formats** (all little-endian, two's complement unless stated):

=================  ====================================================================
word               format
=================  ====================================================================
descriptor         64 bytes (two 256-bit beats), ``DESC_FIELDS`` below
query              ``G x D`` int8 (key scales folded in, one scale per frame), padded
                   to a whole beat
centroid           ``D`` int8 per page (``CENT``), one scale per KV head (host side)
page header        ``HDR``: ``sv`` ``T x u16`` (per-token value scale), then with key
                   levels ``lo`` ``D x i8`` and ``hi`` ``D x i8`` (per-channel min and
                   max of the page's int8 keys); ``2 T + 2 D`` bytes (288), stride a
                   whole beat
key plane          ``KEY``: plane ``j`` of a page holds bits ``7-2j, 6-2j`` of every
                   stored key code, token-major, channel ``e`` of a token at bits
                   ``2 (e % 4)`` of byte ``e // 4``: ``T D / 4`` bytes (512); four
                   planes per page, MSB plane first (``T D`` bytes, 2048, per page)
value plane        ``VAL``: the same for the value bytes
raw page           ``POS`` (the sink and the unclustered tail): ``sv`` ``T x u16``,
                   keys ``T x D`` int8, values ``T x D`` int8 (``2 T + 2 T D`` bytes,
                   4128), read whole at 8 bits
output             per query ``acc`` ``D x int64`` then ``den`` int64, padded with zero
                   words to a whole beat (``33`` beats at ``D = 128``)
=================  ====================================================================

**Stored codes.** A key of a clustered page is stored, with key levels, as the unsigned
page-local code ``c = round_half_up((x - lo) 255 / r)`` (``r = hi - lo``, 0 when ``r = 0``;
``spa_core.level_code``) and read at ``kb`` bits as ``L = (c >> k) << k | p(kb)``
(``k = 8 - kb``), ``k' = lo + floor((2 r L + 255) / 510)``; at 8 bits this is the int8 key
exactly. Without levels the stored byte is the int8 key itself (``repr``). Values are
stored as the int8 byte in ``repr`` (``"signmag"``: sign bit 7 and a 7-bit magnitude, the
study's; ``"twos"``) and read at ``vb`` bits as ``sign (m << k | p)`` (``spa_core.
reconstruct``). The pad is ``p(b) = floor(pad (2^(8-b) - 1))`` with ``pad = 0.5`` (1, 7
and 31 at 6, 4 and 2 bits; ``pad_value``). The int8 keys and values themselves are symmetric,
``[-127, 127]``.

**One frame** (``attend_frame``):

1. *R1, rank.* Candidate pages are ``page_first .. page_first + n_cand - 1``. If
   ``n_cand`` exceeds the first tier's count, the candidates' centroids are read (one
   range) and scored exactly, ``score_p = (sum_g q_g) . mu_p`` (25 bits at ``G = 4``); the
   rank is descending score, ties to the lower page index. Otherwise nothing is read and
   every candidate takes the first tier (its bits).
2. *Tiers.* The descriptor's tier table ``((kb, vb, n), ...)`` (at most 4 entries, in
   order) gives ranks ``0 .. n_0 - 1`` the first entry's key and value bits, the next
   ``n_1`` the second, ...; ranks past the sum are not read. The per-frame counts are the
   host's (a total-byte budget sets them per frame); uniform 4 bits is ``((4, 4, n),)``.
   ``flags.dense``: every candidate at 8 bits, no R1.
3. *R2, the entries in order:* the sink page (``flags.sink``: ``POS`` page 0, 8 bits);
   the selected pages in ascending page index, each ``HDR`` (32 B of scales, 288 with
   levels), key planes ``0 .. kb/2 - 1`` (one range), value planes ``0 .. vb/2 - 1``
   (one range); the tail, ``n_tail`` tokens from ``tail_base``, in raw pages of ``T``
   (a partial page is read whole; tokens past ``n_tail`` are ignored). Each page is one
   entry of the online softmax; the order is part of the bit-exact definition.
4. *Scores.* ``s_gt = q_g . k'_t`` exact (22 bits at ``D = 128``); ``y = floor(s kappa_q /
   2^(kf - 8))`` (``kf`` signed: a left shift when ``kf < 8``), base-2 logits with 8
   fractional bits (``logit2``).
5. *Online base-2 softmax per page* (``spa_core.attend``, ``form="online"``): per query,
   ``mb = ceil(max_t y / 256)``; at the first entry ``m = mb``; later, if ``mb > m``, then
   ``acc >>= mb - m``, ``den >>= mb - m`` (arithmetic, floor) and ``m = mb``. Then per
   token ``u = 256 m - y``, ``e = LUT[(u >> 2) & 63] >> (u >> 8)``, 0 when ``u >> 8 > 17``,
   ``LUT[i] = round(2^16 2^(-i/64))`` (64 entries of 17 bits; ``exp_w = 16``, ``exp_f =
   6``); ``acc_g[c] += e sv_t v'_tc``, ``den_g += e`` (int64; ``e sv v`` is 41 bits).
6. *Out:* ``acc`` ``(G, D)``, ``den`` ``(G,)``; the host forms ``o = acc / den x sigma``
   (``sigma`` the value-scale unit of the KV head).

The fetch trace (``Fetch``: address, bytes, purpose, page) is the only way the function
touches the image, so the bytes and the request count of a frame (``requests``: cut at
512-byte bursts and 4 KiB boundaries) come from the function the hardware is compared with.
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .spa_core import (
    BITS,
    QMAX,
    REPRS,
    _byte,
    centroid_score,
    exp2_neg,
    level_code,
    level_value,
    logit2,
    rank_blocks,
    reconstruct,
    ref_ceil,
)

BEAT = 32  #: bytes of one 256-bit beat
BURST = 512  #: the longest request (16 beats)
BOUNDARY = 4096  #: AXI requests do not cross a 4 KiB boundary
REGION_ALIGN = 4096  #: every region of an image starts on a 4 KiB boundary
MAX_TIERS = 4
DESC_BYTES = 64
#: descriptor fields: (name, struct code, byte offset); reserved bytes are zero
DESC_FIELDS = (("cent_base", "I", 0), ("hdr_base", "I", 4), ("key_base", "I", 8),
               ("val_base", "I", 12), ("sink_base", "I", 16), ("tail_base", "I", 20),
               ("page_first", "H", 24), ("n_cand", "H", 26), ("n_tail", "H", 28),
               ("kappa_q", "H", 30), ("kf", "b", 32), ("g", "B", 33), ("flags", "B", 34),
               ("n_tiers", "B", 35))
TIER_OFFSET = 36  #: tier ``i`` at ``36 + 4 i``: kb u8, vb u8, n u16
F_DENSE, F_SINK, F_LEVELS, F_SIGNMAG = 1, 2, 4, 8  #: flag bits


def _up(n: int, a: int) -> int:
    return -(-int(n) // a) * a


# --------------------------------------------------------------------------- parameters
@dataclass(frozen=True)
class FrameParams:
    """What the bitstream fixes: page tokens ``t``, channels ``d``, the exponent table
    (``exp_w`` value bits, ``exp_f`` index bits) and the pad fraction."""

    t: int = 16
    d: int = 128
    exp_w: int = 16
    exp_f: int = 6
    pad: float = 0.5

    def __post_init__(self) -> None:
        if self.t < 1 or self.d < 4 or (self.t * self.d) % 4:
            raise ValueError("t >= 1, d >= 4, t d a multiple of 4 (whole bytes per plane)")

    @property
    def plane(self) -> int:
        """Bytes of one 2-bit plane of a page (512 at T = 16, D = 128)."""
        return self.t * self.d // 4

    @property
    def page_planes(self) -> int:
        """Bytes of the four planes of one page and operand (``KEY``/``VAL`` stride)."""
        return 4 * self.plane

    def hdr_bytes(self, levels: bool) -> int:
        """Bytes of a header read: scales, and the levels with key levels (288)."""
        return 2 * self.t + (2 * self.d if levels else 0)

    @property
    def hdr_stride(self) -> int:
        return _up(self.hdr_bytes(True), BEAT)

    @property
    def raw_page(self) -> int:
        """Bytes of a raw (``POS``) page: scales, int8 keys, int8 values (4128)."""
        return 2 * self.t + 2 * self.t * self.d

    @property
    def raw_stride(self) -> int:
        return _up(self.raw_page, BEAT)

    def out_bytes(self) -> int:
        """Bytes of one query's output words (33 beats at D = 128)."""
        return _up(8 * (self.d + 1), BEAT)


# --------------------------------------------------------------------------- descriptor
@dataclass
class FrameDesc:
    """One frame's descriptor (``DESC_FIELDS``). ``tiers``: ``((kb, vb, n), ...)``."""

    cent_base: int
    hdr_base: int
    key_base: int
    val_base: int
    sink_base: int
    tail_base: int
    page_first: int
    n_cand: int
    n_tail: int
    kappa_q: int
    kf: int
    g: int
    tiers: tuple[tuple[int, int, int], ...]
    dense: bool = False
    sink: bool = True
    levels: bool = True
    repr: str = "signmag"  # noqa: A003

    @property
    def flags(self) -> int:
        return ((F_DENSE if self.dense else 0) | (F_SINK if self.sink else 0)
                | (F_LEVELS if self.levels else 0)
                | (F_SIGNMAG if self.repr == "signmag" else 0))

    def check(self) -> None:
        if not 1 <= len(self.tiers) <= MAX_TIERS:
            raise ValueError(f"1 to {MAX_TIERS} tiers")
        for kb, vb, n in self.tiers:
            if kb not in BITS or vb not in BITS or not 0 <= n < 1 << 16:
                raise ValueError(f"tier ({kb}, {vb}, {n}): bits from {BITS}, n u16")
        if self.repr not in REPRS:
            raise ValueError(f"repr one of {REPRS}")
        for nm in ("page_first", "n_cand", "n_tail", "kappa_q"):
            if not 0 <= getattr(self, nm) < 1 << 16:
                raise ValueError(f"{nm} is u16")
        if not -128 <= self.kf < 128 or not 1 <= self.g < 256:
            raise ValueError("kf is i8, g in 1..255")


def pack_frame(desc: FrameDesc, q: Any) -> bytes:
    """The input words of one frame: the 64-byte descriptor, then ``G x D`` int8 queries
    padded to a whole beat."""
    desc.check()
    qa = np.asarray(q, dtype=np.int64)
    if qa.ndim != 2 or qa.shape[0] != desc.g or np.abs(qa).max(initial=0) > QMAX:
        raise ValueError("q is (G, D) symmetric int8")
    buf = bytearray(DESC_BYTES)
    vals = {**{nm: getattr(desc, nm) for nm, _, _ in DESC_FIELDS
               if nm not in ("flags", "n_tiers")},
            "flags": desc.flags, "n_tiers": len(desc.tiers)}
    for nm, code, off in DESC_FIELDS:
        struct.pack_into("<" + code, buf, off, int(vals[nm]))
    for i, (kb, vb, n) in enumerate(desc.tiers):
        struct.pack_into("<BBH", buf, TIER_OFFSET + 4 * i, kb, vb, n)
    qb = (qa & 0xFF).astype(np.uint8).tobytes()
    return bytes(buf) + qb + bytes(_up(len(qb), BEAT) - len(qb))


def parse_frame(data: bytes, d: int) -> tuple[FrameDesc, np.ndarray]:
    """Inverse of ``pack_frame`` (``d`` channels, a bitstream parameter)."""
    v = {nm: struct.unpack_from("<" + code, data, off)[0] for nm, code, off in DESC_FIELDS}
    tiers = tuple(struct.unpack_from("<BBH", data, TIER_OFFSET + 4 * i)
                  for i in range(v["n_tiers"]))
    fl = v.pop("flags")
    v.pop("n_tiers")
    desc = FrameDesc(**v, tiers=tiers, dense=bool(fl & F_DENSE), sink=bool(fl & F_SINK),
                     levels=bool(fl & F_LEVELS),
                     repr="signmag" if fl & F_SIGNMAG else "twos")
    g = desc.g
    raw = np.frombuffer(data[DESC_BYTES:DESC_BYTES + g * d], dtype=np.int8)
    return desc, raw.astype(np.int64).reshape(g, d)


def out_words(acc: Any, den: Any, params: FrameParams) -> bytes:
    """The output words of one frame: per query ``acc`` (D int64) and ``den`` (int64),
    padded with zero words to a whole beat."""
    a = np.asarray(acc, dtype=np.int64)
    dn = np.asarray(den, dtype=np.int64).reshape(-1)
    if a.shape != (len(dn), params.d):
        raise ValueError("acc (G, D), den (G,)")
    pad = params.out_bytes() - 8 * (params.d + 1)
    return b"".join(np.concatenate([a[i], dn[i:i + 1]]).astype("<i8").tobytes()
                    + bytes(pad) for i in range(len(dn)))


def parse_out(data: bytes, g: int, params: FrameParams) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of ``out_words``: ``(acc (G, D), den (G,))``."""
    n = params.out_bytes() // 8
    w = np.frombuffer(data[:g * n * 8], dtype="<i8").reshape(g, n)
    return w[:, :params.d].astype(np.int64), w[:, params.d].astype(np.int64)


# --------------------------------------------------------------------------- the image
@dataclass
class KVImage:
    """The resident image of one KV head (``write_kv_image``): ``data`` the bytes,
    ``regions`` ``{name: (base, length, stride)}`` for ``CENT``, ``HDR``, ``KEY``,
    ``VAL``, ``POS``; host-side index: ``pages`` ``(P, T)`` the token of every slot of the
    clustered pages, ``pos_first`` the first token of every raw page (the sink page first
    when ``sink``), ``boundary`` the first tail token, ``tokens`` the cache length."""

    data: bytes
    regions: dict[str, tuple[int, int, int]]
    pages: np.ndarray
    pos_first: list[int]
    boundary: int
    tokens: int
    sink: bool
    levels: bool
    repr: str  # noqa: A003
    params: FrameParams

    @property
    def n_pages(self) -> int:
        return int(self.pages.shape[0])

    @property
    def page_first(self) -> int:
        """The first candidate page (page 0 is the sink when there is one)."""
        return 1 if self.sink else 0

    def base(self, region: str) -> int:
        return self.regions[region][0]

    @property
    def tail_base(self) -> int:
        return self.base("POS") + (self.params.raw_stride if self.sink else 0)

    def descriptor(self, pos: int, tiers: Sequence[Sequence[int]], kappa_q: int, kf: int,
                   g: int, dense: bool = False) -> FrameDesc:
        """The descriptor of the frame of the decode row at ``pos`` (every clustered page
        but the sink a candidate; the tail from the boundary to ``pos``)."""
        if not self.boundary <= pos < self.tokens:
            raise ValueError(f"row {pos} outside the tail {self.boundary}..{self.tokens - 1}")
        return FrameDesc(cent_base=self.base("CENT"), hdr_base=self.base("HDR"),
                         key_base=self.base("KEY"), val_base=self.base("VAL"),
                         sink_base=self.base("POS"), tail_base=self.tail_base,
                         page_first=self.page_first, n_cand=self.n_pages - self.page_first,
                         n_tail=pos + 1 - self.boundary, kappa_q=int(kappa_q), kf=int(kf),
                         g=int(g), tiers=tuple(tuple(int(v) for v in t) for t in tiers),
                         dense=dense, sink=self.sink, levels=self.levels, repr=self.repr)


def _planes(codes: np.ndarray) -> list[bytes]:
    """Four 2-bit planes of ``(T, D)`` stored bytes, MSB plane first (module docstring)."""
    out = []
    for j in range(4):
        lanes = ((codes >> (6 - 2 * j)) & 3).reshape(-1, 4)
        out.append((lanes << (2 * np.arange(4))).sum(1).astype(np.uint8).tobytes())
    return out


def _i8(x: np.ndarray) -> bytes:
    return (np.asarray(x, dtype=np.int64) & 0xFF).astype(np.uint8).tobytes()


def _u16(x: np.ndarray) -> bytes:
    return np.asarray(x, dtype="<u2").tobytes()


def write_kv_image(keys: Any, values: Any, sv16: Any, pages: Any, cent: Any, *,
                   boundary: int, sink: bool = True, levels: bool = True,
                   repr: str = "signmag",  # noqa: A002
                   params: FrameParams | None = None) -> KVImage:
    """The byte-exact resident image of one KV head.

    ``keys``, ``values`` ``(S, D)`` symmetric int8 (keys in the static per-channel
    domain, values per token), ``sv16`` ``(S,)`` the per-token value scales (1 .. 65535),
    ``pages`` ``(P, T)`` the token in every slot of the clustered pages (packed: no
    padding), ``cent`` ``(P, D)`` their int8 centroids, ``boundary`` the first token of the
    unclustered tail (every token before it is in a page), ``sink``: page 0 is the sink
    page (tokens ``0 .. T-1``, never a candidate, also stored raw as ``POS`` page 0).

    Layout: ``CENT`` (page ``p`` at ``p D``), ``HDR`` (``p x hdr_stride``: scales, then
    ``lo``/``hi`` with levels), ``KEY`` and ``VAL`` (``p T D``: four planes), ``POS``
    (raw pages at ``raw_stride``: the sink page, then the tail from ``boundary`` to
    ``S - 1``); every region on a 4 KiB boundary, in that order."""
    prm = params or FrameParams()
    t, d = prm.t, prm.d
    k = np.asarray(keys, dtype=np.int64)
    v = np.asarray(values, dtype=np.int64)
    sv = np.asarray(sv16, dtype=np.int64)
    pg = np.asarray(pages, dtype=np.int64).reshape(-1, t)
    ce = np.asarray(cent, dtype=np.int64).reshape(-1, d)
    s = k.shape[0]
    if k.shape != (s, d) or v.shape != (s, d) or sv.shape != (s,):
        raise ValueError(f"keys, values ({s}, {d}); sv16 ({s},)")
    if max(np.abs(k).max(initial=0), np.abs(v).max(initial=0), np.abs(ce).max(initial=0)) > QMAX:
        raise ValueError("keys, values and centroids are symmetric int8")
    if sv.size and (sv.min() < 1 or sv.max() > 65535):
        raise ValueError("sv16 in 1 .. 65535")
    if repr not in REPRS:
        raise ValueError(f"repr one of {REPRS}")
    p = pg.shape[0]
    if ce.shape[0] != p or sorted(pg.reshape(-1).tolist()) != list(range(boundary)):
        raise ValueError("the pages hold every token before the boundary once; one "
                         "centroid per page")
    if sink and (p == 0 or not np.array_equal(pg[0], np.arange(t))):
        raise ValueError("the sink page is page 0, tokens 0 .. T-1 in order")
    if not 0 <= boundary <= s:
        raise ValueError("0 <= boundary <= S")
    cent_b = ce.reshape(-1)
    hdr, kreg, vreg = bytearray(), bytearray(), bytearray()
    for i in range(p):
        tok = pg[i]
        kk, vv = k[tok], v[tok]
        h = _u16(sv[tok])
        if levels:
            lo, hi = kk.min(0), kk.max(0)
            codes = level_code(kk, lo, hi)
            h += _i8(lo) + _i8(hi)
        else:
            codes = _byte(kk, repr)
        hdr += h + bytes(prm.hdr_stride - len(h))
        kreg += b"".join(_planes(codes))
        vreg += b"".join(_planes(_byte(vv, repr)))
    pos_first = ([0] if sink else []) + list(range(boundary, s, t))
    raw = bytearray()
    for f in pos_first:
        tok = np.arange(f, min(f + t, s))
        n = len(tok)
        kk = np.zeros((t, d), dtype=np.int64)
        vv = np.zeros((t, d), dtype=np.int64)
        ss = np.zeros(t, dtype=np.int64)
        kk[:n], vv[:n], ss[:n] = k[tok], v[tok], sv[tok]
        page = _u16(ss) + _i8(kk) + _i8(vv)
        raw += page + bytes(prm.raw_stride - len(page))
    data = bytearray()
    regions: dict[str, tuple[int, int, int]] = {}
    for name, blob, stride in (("CENT", _i8(cent_b), d), ("HDR", bytes(hdr), prm.hdr_stride),
                               ("KEY", bytes(kreg), prm.page_planes),
                               ("VAL", bytes(vreg), prm.page_planes),
                               ("POS", bytes(raw), prm.raw_stride)):
        base = _up(len(data), REGION_ALIGN)
        data += bytes(base - len(data)) + blob
        regions[name] = (base, len(blob), stride)
    return KVImage(bytes(data), regions, pg, pos_first, int(boundary), s, bool(sink),
                   bool(levels), repr, prm)


def _unplanes(raw: bytes, n_planes: int, t: int, d: int) -> np.ndarray:
    """The high byte of every stored code from its first ``n_planes`` planes (low bits 0)."""
    b = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
    pl = t * d // 4
    out = np.zeros(t * d, dtype=np.int64)
    for j in range(n_planes):
        lanes = ((b[j * pl:(j + 1) * pl, None] >> (2 * np.arange(4))) & 3).reshape(-1)
        out |= lanes << (6 - 2 * j)
    return out.reshape(t, d)


def _raw_page(raw: bytes, t: int, d: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sv = np.frombuffer(raw[:2 * t], dtype="<u2").astype(np.int64)
    kk = np.frombuffer(raw[2 * t:2 * t + t * d], dtype=np.int8).astype(np.int64).reshape(t, d)
    vv = np.frombuffer(raw[2 * t + t * d:2 * t + 2 * t * d], dtype=np.int8).astype(
        np.int64).reshape(t, d)
    return kk, vv, sv


def read_kv_image(img: KVImage) -> dict[str, np.ndarray]:
    """Inverse of ``write_kv_image``: per token the int8 keys and values and the value
    scales (``keys``, ``values``, ``sv16``), the centroids (``cent``) and, with levels, the
    pages' ``lo`` and ``hi``. Clustered tokens are read from their pages at 8 bits."""
    prm, t, d = img.params, img.params.t, img.params.d
    data = img.data
    s = img.tokens
    keys = np.zeros((s, d), dtype=np.int64)
    vals = np.zeros((s, d), dtype=np.int64)
    sv = np.zeros(s, dtype=np.int64)
    seen = np.zeros(s, dtype=bool)
    cb = img.base("CENT")
    cent = np.frombuffer(data[cb:cb + img.n_pages * d], dtype=np.int8).astype(
        np.int64).reshape(-1, d)
    los, his = [], []
    for p in range(img.n_pages):
        h0 = img.base("HDR") + p * prm.hdr_stride
        hb = data[h0:h0 + prm.hdr_bytes(img.levels)]
        ss = np.frombuffer(hb[:2 * t], dtype="<u2").astype(np.int64)
        k0 = img.base("KEY") + p * prm.page_planes
        v0 = img.base("VAL") + p * prm.page_planes
        kc = _unplanes(data[k0:k0 + prm.page_planes], 4, t, d)
        vc = _unplanes(data[v0:v0 + prm.page_planes], 4, t, d)
        if img.levels:
            lo = np.frombuffer(hb[2 * t:2 * t + d], dtype=np.int8).astype(np.int64)
            hi = np.frombuffer(hb[2 * t + d:2 * t + 2 * d], dtype=np.int8).astype(np.int64)
            kk = level_value(kc, 8, lo, hi, prm.pad)
            los.append(lo)
            his.append(hi)
        else:
            kk = reconstruct(_split(kc), 8, img.repr)
        vv = reconstruct(_split(vc), 8, img.repr)
        tok = img.pages[p]
        keys[tok], vals[tok], sv[tok] = kk, vv, ss
        seen[tok] = True
    for i, f in enumerate(img.pos_first):
        if img.sink and i == 0:
            continue  # the sink's raw copy (its page holds it already)
        r0 = img.base("POS") + i * prm.raw_stride
        kk, vv, ss = _raw_page(data[r0:r0 + prm.raw_page], t, d)
        n = min(t, s - f)
        keys[f:f + n], vals[f:f + n], sv[f:f + n] = kk[:n], vv[:n], ss[:n]
        seen[f:f + n] = True
    if not seen.all():
        raise ValueError("the image does not cover every token")
    out = {"keys": keys, "values": vals, "sv16": sv, "cent": cent}
    if img.levels:
        out["lo"] = np.stack(los) if los else np.zeros((0, d), dtype=np.int64)
        out["hi"] = np.stack(his) if his else np.zeros((0, d), dtype=np.int64)
    return out


def _split(byte: np.ndarray) -> np.ndarray:
    """A stored byte as its four 2-bit slices ``(4, ...)`` (``reconstruct``'s input)."""
    return np.stack([(byte >> (6 - 2 * j)) & 3 for j in range(4)])


# --------------------------------------------------------------------------- the frame
@dataclass
class Fetch:
    """One fetch of a frame: ``addr`` and ``nbytes`` in the image, ``purpose`` (``cent``,
    ``sink``, ``hdr``, ``key``, ``val``, ``tail``), ``page`` (clustered page index, or the
    raw page for ``sink``/``tail``) and the bits read (8 for raw pages; 0 for ``cent``)."""

    addr: int
    nbytes: int
    purpose: str
    page: int
    bits: int = 0


@dataclass
class FrameResult:
    """``acc`` ``(G, D)`` int64, ``den`` ``(G,)`` int64, the fetch trace, the selected
    pages with their key and value bits (ascending), and whether R1 ran."""

    acc: np.ndarray
    den: np.ndarray
    trace: list[Fetch]
    selected: list[tuple[int, int, int]]
    ranked: bool
    scores: np.ndarray | None = field(default=None, repr=False)

    @property
    def bytes_read(self) -> int:
        return sum(f.nbytes for f in self.trace)

    def bytes_by(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for f in self.trace:
            out[f.purpose] = out.get(f.purpose, 0) + f.nbytes
        return out


def requests(trace: Sequence[Fetch], burst: int = BURST, boundary: int = BOUNDARY
             ) -> list[tuple[int, int, str]]:
    """The port requests of a trace: every fetch cut at ``boundary`` and at ``burst``
    bytes, in trace order: ``(addr, nbytes, purpose)``."""
    out = []
    for f in trace:
        a, end = f.addr, f.addr + f.nbytes
        while a < end:
            n = min(end - a, burst, boundary - a % boundary)
            out.append((a, n, f.purpose))
            a += n
    return out


def tier_bits(rank: Any, tiers: Sequence[Sequence[int]]) -> tuple[np.ndarray, np.ndarray]:
    """Key and value bits of every rank under ``((kb, vb, n), ...)`` (0: not read)."""
    r = np.asarray(rank, dtype=np.int64)
    kb, vb = np.zeros_like(r), np.zeros_like(r)
    lo = 0
    for k_, v_, n in tiers:
        m = (r >= lo) & (r < lo + n)
        kb, vb = np.where(m, k_, kb), np.where(m, v_, vb)
        lo += n
    return kb, vb


def token_score(q: Any, k: Any) -> np.ndarray:
    """``s_gt = q_g . k_t``, exact: ``q`` ``(G, D)``, ``k`` ``(N, D)`` -> ``(G, N)``."""
    return np.asarray(q, dtype=np.int64) @ np.asarray(k, dtype=np.int64).T


class _Reader:
    def __init__(self, data: bytes) -> None:
        self.data, self.trace = data, []

    def get(self, addr: int, n: int, purpose: str, page: int, bits: int = 0) -> bytes:
        if addr < 0 or addr + n > len(self.data):
            raise ValueError(f"fetch {purpose} {addr}+{n} outside the image ({len(self.data)} B)")
        self.trace.append(Fetch(int(addr), int(n), purpose, int(page), int(bits)))
        return self.data[addr:addr + n]


def attend_frame(desc: FrameDesc, q: Any, image: bytes | KVImage,
                 params: FrameParams | None = None) -> FrameResult:
    """One frame as the engine computes it (module docstring): ``q`` ``(G, D)`` int8,
    ``image`` the KV head's resident bytes (or a ``KVImage``). Only the descriptor, the
    queries and the fetched bytes are used."""
    desc.check()
    if isinstance(image, KVImage):
        prm = params or image.params
        data = image.data
    else:
        prm, data = params or FrameParams(), bytes(image)
    t, d = prm.t, prm.d
    qa = np.asarray(q, dtype=np.int64)
    if qa.shape != (desc.g, d) or np.abs(qa).max(initial=0) > QMAX:
        raise ValueError(f"q is ({desc.g}, {d}) symmetric int8")
    rd = _Reader(data)
    tiers = ((8, 8, desc.n_cand),) if desc.dense else desc.tiers
    nc = desc.n_cand
    ranked = (not desc.dense) and nc > tiers[0][2]
    scores = None
    if ranked:  # R1: the candidates' centroids, one range
        raw = rd.get(desc.cent_base + desc.page_first * d, nc * d, "cent", desc.page_first)
        codes = np.frombuffer(raw, dtype=np.int8).astype(np.int64).reshape(nc, d)
        scores = centroid_score(qa, codes)
        rank = rank_blocks(scores, np.ones(nc, dtype=bool))
    else:
        rank = np.arange(nc)
    kbits, vbits = tier_bits(rank, tiers)
    entries: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # (keys, values, sv)
    if desc.sink:
        kk, vv, ss = _raw_page(rd.get(desc.sink_base, prm.raw_page, "sink", 0, 8), t, d)
        entries.append((kk, vv, ss))
    selected = []
    hb = prm.hdr_bytes(desc.levels)
    for i in np.nonzero(kbits)[0]:  # ascending page index
        p = desc.page_first + int(i)
        kb, vb = int(kbits[i]), int(vbits[i])
        selected.append((p, kb, vb))
        h = rd.get(desc.hdr_base + p * prm.hdr_stride, hb, "hdr", p)
        ss = np.frombuffer(h[:2 * t], dtype="<u2").astype(np.int64)
        kc = _unplanes(rd.get(desc.key_base + p * prm.page_planes, kb // 2 * prm.plane, "key",
                              p, kb), kb // 2, t, d)
        vc = _unplanes(rd.get(desc.val_base + p * prm.page_planes, vb // 2 * prm.plane, "val",
                              p, vb), vb // 2, t, d)
        if desc.levels:
            lo = np.frombuffer(h[2 * t:2 * t + d], dtype=np.int8).astype(np.int64)
            hi = np.frombuffer(h[2 * t + d:2 * t + 2 * d], dtype=np.int8).astype(np.int64)
            kk = level_value(kc, kb, lo, hi, prm.pad)
        else:
            kk = reconstruct(_split(kc), kb, desc.repr, prm.pad)
        vv = reconstruct(_split(vc), vb, desc.repr, prm.pad)
        entries.append((kk, vv, ss))
    first = 1 if desc.sink else 0
    for j in range(-(-desc.n_tail // t)):
        n = min(t, desc.n_tail - j * t)
        kk, vv, ss = _raw_page(rd.get(desc.tail_base + j * prm.raw_stride, prm.raw_page,
                                      "tail", first + j, 8), t, d)
        entries.append((kk[:n], vv[:n], ss[:n]))
    g = desc.g
    acc = np.zeros((g, d), dtype=np.int64)
    den = np.zeros(g, dtype=np.int64)
    m = np.zeros(g, dtype=np.int64)
    started = False
    for kk, vv, ss in entries:
        y = logit2(token_score(qa, kk), desc.kappa_q, desc.kf)  # (G, n)
        mb = np.array([ref_ceil(int(r.max())) for r in y], dtype=np.int64)
        if not started:
            m, started = mb, True
        else:
            up = np.maximum(mb - m, 0)
            acc >>= up[:, None]
            den >>= up
            m = np.maximum(m, mb)
        for gi in range(g):
            e = exp2_neg(y[gi], int(m[gi]), prm.exp_w, prm.exp_f)
            acc[gi] += (e * ss) @ vv
            den[gi] += int(e.sum())
    return FrameResult(acc, den, rd.trace, selected, ranked, scores)


# --------------------------------------------------------------------------- export
@dataclass
class Frame:
    """Everything a capture needs of one frame from a model run: identity (``model``,
    ``layer``, ``kv_head``, ``heads`` the query heads, ``step`` the decode row's position,
    ``call`` the policy's call number), the descriptor and the int8 queries, the image
    it reads (shared by the frames of one call and KV head) and the expected output the
    policy computed (``acc``, ``den``), with ``sigma`` (the host's value-scale unit) and
    ``scale`` (the frame's query scale times the softmax scaling) for the host's divide."""

    model: str | None
    layer: int
    kv_head: int
    heads: tuple[int, ...]
    step: int
    call: int
    desc: FrameDesc
    q: np.ndarray
    image: KVImage
    acc: np.ndarray
    den: np.ndarray
    sigma: float = 1.0
    scale: float = 1.0

    def stream_words(self) -> bytes:
        return pack_frame(self.desc, self.q)

    def expected_words(self) -> bytes:
        return out_words(self.acc, self.den, self.image.params)

    def run(self) -> FrameResult:
        """``attend_frame`` from the image alone."""
        return attend_frame(self.desc, self.q, self.image)

    def agrees(self) -> bool:
        r = self.run()
        return bool(np.array_equal(r.acc, self.acc) and np.array_equal(r.den, self.den))


__all__ = ["BEAT", "BURST", "DESC_BYTES", "DESC_FIELDS", "Fetch", "Frame", "FrameDesc",
           "FrameParams", "FrameResult", "KVImage", "attend_frame", "out_words", "pack_frame",
           "parse_frame", "parse_out", "read_kv_image", "requests", "tier_bits", "token_score",
           "write_kv_image"]
