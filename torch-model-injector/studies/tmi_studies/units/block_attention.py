"""Golden model of block-sparse attention over a resident KV cache, as two operator calls.

Integer definition shared with the hardware study of block-sparse attention, which named
its format revisions A1 to A4: **A1** the base format (one query of one query head,
``G = 1``, ``D = 64``, int8 keys with a static per-channel scale, block metadata, the two
calls below), **A2** ``G`` queries per frame (the query heads of one KV head share one
selection), **A3** the slot-major score layout ``score[e][s][g]`` for ``G > 1``, **A4** the
sink block (block 0 always attended, ``n_sink``). One call uses the cache of one (layer,
KV head).

**Storage.** Keys and values are int8, token-major, ``D`` channels per token (a build
parameter: 64 for TinyLlama and Llama-3.2-1B, the A1 format; 128 for Llama-3.2-3B and
larger). The cache is a sequence of ``n_blk`` **blocks of BLK = 16 slots**: block ``b`` is
storage rows ``16 b .. 16 b + 15`` (``16 D`` bytes of keys at ``base + b * 16 D``: 1 KiB at
D = 64, 2 KiB at D = 128), so ``n_tok = 16 n_blk``.
A block is a page of 16 consecutive tokens (``MODE = 0``, page-wise, after Quest) or 16
slots of one cluster (``MODE = 1``, cluster-wise, after STARC; the host balances or splits
and pads clusters, and padding slots are masked on the host). Every block has metadata,
int8 in the key integer domain: page ``[min_0..min_{D-1}, max_0..max_{D-1}]`` (``2 D``
bytes, the exact per-channel minimum and maximum of the block's integer keys), cluster the
centroid (``D`` bytes).

**Call 1, ``select_and_score(q, meta, keys)``.** The frame carries ``n_sink``, ``n_cand``
and ``n_dense``: blocks ``[0, n_sink)`` are always attended (the attention sink: block 0,
the first 16 tokens; A4, ``n_sink <= SINK_MAX = 1`` and ``n_sink <= n_cand``), blocks
``[n_sink, n_cand)`` are candidates, blocks ``[n_cand, n_cand + n_dense)`` are always
attended (the newest tokens). Per frame:

1. block scores of the candidates, exact, summed over the frame's ``G`` queries: page
   ``sum_g sum_c max(q_gc max_c, q_gc min_c)`` (Quest's upper bound on ``q . k`` over the
   block), cluster ``sum_g q_g . centroid``;
2. the ``min(B, n_cand - n_sink)`` best candidates, score descending, **ties to the lower
   block index**; ``B >= n_cand`` selects every candidate (the dense baseline);
3. entries, ``E = SINK_MAX + B + DENSE_MAX``: the first ``SINK_MAX`` are the sink blocks
   (filler when ``n_sink = 0``: then the format is A1's with one leading filler entry),
   then the selected blocks in ascending order, the dense blocks, filler;
4. ``q_g . k`` for every query and all 16 slots of every selected and dense entry (future
   and padding slots included: the host masks them).

**Call 2, ``weighted_gather(x, values)``.** The frame carries the entry list of call 1 and
one int16 weight per slot and query; the output is
``acc[g, c] = sum_e sum_s w[e, s, g] * v[16 idx_e + s, c]``, exact (int64). Entries marked
unused must carry zero weights. Values never leave memory.

**Frames** (256-bit beats; arrays are their little-endian bytes):

- call 1 in, int8 ``(frames, 32 + D G)``: beat 0 = descriptor ``n_cand`` (uint16, bytes
  0-1), ``n_dense`` (uint16, bytes 2-3), ``n_sink`` (uint16, bytes 4-5, bits [47:32]),
  bytes 6-31 zero; then ``D / 32`` beats per query (two at D = 64, four at D = 128; query
  ``g``, channel ``c`` at byte ``32 + D g + c``), each in -127..127.
- call 1 out, int32 ``(frames, 8 ceil(E/16) + 16 E G)``: ``ceil(E/16)`` index beats (16
  uint16 entries per beat, ``0xFFFF`` = unused; entry ``2w`` in the low half of word ``w``),
  then ``E * 16 * G`` int32 token scores, **slot-major** (A3): entry, then slot, then
  query (``score[e][s][g]``: the G scores of one token are adjacent); zero for filler
  entries.
- call 2 in, int16 ``(frames, 16 ceil(E/16) + 16 E G)``: the same index beats (``0xFFFF``
  reads as -1 in int16), then ``E * 16 * G`` int16 weights in the same order
  (``w[e][s][g]``).
- call 2 out, int64 ``(frames, D G)`` (query-major).

``cfg_user = B[15:0] | MODE << 16``. Operands: call 1 entry 1 = metadata, entry 2 = keys;
call 2 entry 1 = values. ``DENSE_MAX`` (a build parameter) is 1 for pages and 4 for
clusters (one 64-token segment) by default; ``SINK_MAX`` is 1 (``SINK_MAX = 0`` is the A1
to A3 format exactly, kept for the captures made before A4).

**Integer ranges.** ``|q . k| <= D * 127**2`` (D = 64: 1,032,256, 21 bits signed; D = 128:
2,064,512, 22 bits); the page bound and the centroid score of one query are of the same
size, ``G`` times that summed over a frame (D = 64, G = 8: 8,258,048, 24 bits; D = 128,
G = 3: 6,193,536, 24 bits). ``|acc| <= 16 E * 32767 * 127`` whatever D (E = 17: 1.13e9,
under 2**31; int64 lanes as A1 states).

``<function>_torch`` are the fast paths (same arguments, torch tensors on any device,
float64 matmuls that are exact here); ``select_and_score_torch(..., detail=True)`` also
returns the block scores and the selection masks for statistics. The NumPy functions are
the reference; the tests check that the two agree bit for bit.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch

MODE_PAGE = 0
MODE_CLUSTER = 1
MODES = {"page": MODE_PAGE, "cluster": MODE_CLUSTER}
BLK = 16  #: slots per block (fixed: A1 item 3)
D = 64  #: default channels per head (TinyLlama, Llama 3.2 1B); a parameter (``D``)
D_ALLOWED = (32, 64, 96, 128, 256)  #: whole 256-bit beats of int8 per query
QMAX = 127  #: q, keys, values, metadata are int8 (-128 unused)
WMAX = (1 << 15) - 1  #: int16 symmetric attention weights
UNUSED = 0xFFFF  #: index of an unused entry
TIE = "low_index"
Q_W = 96  #: call-1 input frame of one query (G = 1), int8 entries (3 beats)
DENSE_MAX = {MODE_PAGE: 1, MODE_CLUSTER: 4}


# --------------------------------------------------------------------------- parameters
def _entries(B: int, MODE: int, DENSE_MAX_: int | None,  # noqa: N803
             SINK_MAX: int = 1) -> tuple[int, int]:  # noqa: N803
    if MODE not in (MODE_PAGE, MODE_CLUSTER):
        raise ValueError(f"MODE={MODE}: 0 (page) or 1 (cluster)")
    dm = DENSE_MAX[MODE] if DENSE_MAX_ is None else DENSE_MAX_
    if not 1 <= B < UNUSED or dm < 0 or SINK_MAX not in (0, 1):
        raise ValueError(f"B={B} DENSE_MAX={dm} SINK_MAX={SINK_MAX}: out of range")
    return SINK_MAX + B + dm, dm


def _g(G: int) -> int:  # noqa: N803
    if not 1 <= G <= 64:
        raise ValueError(f"G={G}: 1..64 queries per frame")
    return G


def _d(D: int) -> int:  # noqa: N803
    if D not in D_ALLOWED:
        raise ValueError(f"D={D}: channels per head must be one of {D_ALLOWED} "
                         "(a query is whole 256-bit beats of int8)")
    return D


def select_and_score_params(B: int = 16, MODE: int = MODE_PAGE,  # noqa: N803
                            DENSE_MAX: int | None = None, G: int = 1,
                            SINK_MAX: int = 1, D: int = D) -> dict[str, int]:  # noqa: N803
    """Every parameter of call 1 with the derived ones (``E``, ``IDX_W``, ``MW``,
    ``Q_W``, ``OUT_W``, ``CFG_USER``): the names its operand signature uses."""
    e, dm = _entries(B, MODE, DENSE_MAX, SINK_MAX)
    idx_beats = -(-e // 16)
    D = _d(D)  # noqa: N806
    return {"B": B, "MODE": MODE, "DENSE_MAX": dm, "G": _g(G), "SINK_MAX": SINK_MAX, "E": e,
            "D": D, "BLK": BLK,
            "MW": 2 * D if MODE == MODE_PAGE else D, "Q_W": 32 + D * G,
            "IDX_W": 8 * idx_beats, "OUT_W": 8 * idx_beats + BLK * e * G,
            "CFG_USER": B | MODE << 16}


def weighted_gather_params(B: int = 16, MODE: int = MODE_PAGE,  # noqa: N803
                           DENSE_MAX: int | None = None, G: int = 1,
                           SINK_MAX: int = 1, D: int = D) -> dict[str, int]:  # noqa: N803
    """Every parameter of call 2 with the derived ones (``E``, ``IDX_W``, ``X_W``,
    ``OUT_W``, ``CFG_USER``)."""
    e, dm = _entries(B, MODE, DENSE_MAX, SINK_MAX)
    idx_beats = -(-e // 16)
    D = _d(D)  # noqa: N806
    return {"B": B, "MODE": MODE, "DENSE_MAX": dm, "G": _g(G), "SINK_MAX": SINK_MAX, "E": e,
            "D": D, "BLK": BLK,
            "IDX_W": 16 * idx_beats, "X_W": 16 * idx_beats + BLK * e * G, "OUT_W": D * G,
            "CFG_USER": B | MODE << 16}


def _signature(unit: str, golden: str, stream: dict[str, Any], residents: list[dict[str, Any]],
               out: dict[str, Any]) -> dict[str, Any]:
    ops = [{"role": "stream", "opnd": 0, "layout": "row", **stream}]
    ops += [{"role": "resident", "opnd": k + 1, "layout": "row", **r}
            for k, r in enumerate(residents)]
    return {"unit": unit, "golden": golden, "operands": ops,
            "out": {"role": "out", "layout": "row", **out}, "tie": TIE,
            "cfg_user": "B[15:0] | MODE << 16"}


#: Operand signatures in the operator runtime's form (``agentsparse.harness.operator.units``).
#: Upper-case shape symbols are parameters (``*_params`` derives them); ``n_blk`` is free,
#: bound by the resident tensors of the call (the cache length); keys and values have
#: ``16*n_blk`` rows, so the runtime checks the relation.
SELECT_AND_SCORE_SIGNATURE = _signature(
    "attn_select_score", "tmi_studies.units.block_attention:select_and_score",
    {"name": "q", "dtype": "int8", "shape": ["frames", "Q_W"]},
    [{"name": "meta", "dtype": "int8", "shape": ["n_blk", "MW"]},
     {"name": "keys", "dtype": "int8", "shape": ["16*n_blk", "D"]}],
    {"name": "scores", "dtype": "int32", "shape": ["frames", "OUT_W"]})
WEIGHTED_GATHER_SIGNATURE = _signature(
    "attn_gather", "tmi_studies.units.block_attention:weighted_gather",
    {"name": "x", "dtype": "int16", "shape": ["frames", "X_W"]},
    [{"name": "values", "dtype": "int8", "shape": ["16*n_blk", "D"]}],
    {"name": "acc", "dtype": "int64", "shape": ["frames", "OUT_W"]})


def _operand_list(sig: dict[str, Any]) -> list[dict[str, Any]]:
    return [dict(o) for o in sig["operands"]] + [dict(sig["out"])]


#: The same signatures as the flat operand lists the loopback runtime reads.
select_and_score_operands = _operand_list(SELECT_AND_SCORE_SIGNATURE)
weighted_gather_operands = _operand_list(WEIGHTED_GATHER_SIGNATURE)


# --------------------------------------------------------------------------- frames
def pack_queries(q: Any, n_cand: Any, n_dense: Any, n_sink: Any = 0) -> np.ndarray:
    """Call-1 frames, int8 ``(F, 32 + D G)``, from integer queries ``(F, D)`` (G = 1) or
    ``(F, G, D)`` and the per-frame ``n_cand``, ``n_dense``, ``n_sink``."""
    q = np.asarray(q)
    f = q.shape[0]
    q = q.reshape(f, -1)
    x = np.zeros((f, 32 + q.shape[1]), dtype=np.int8)
    desc = np.zeros((f, 16), dtype=np.uint16)
    desc[:, 0], desc[:, 1], desc[:, 2] = n_cand, n_dense, n_sink
    x[:, :32] = desc.view(np.int8)
    x[:, 32:] = q
    return x


def descriptor(x: np.ndarray, sink: bool = False) -> tuple[np.ndarray, ...]:
    """``(n_cand, n_dense)`` of call-1 frames (int64); ``(n_cand, n_dense, n_sink)`` with
    ``sink``."""
    d = np.ascontiguousarray(np.asarray(x)[:, :32]).astype(np.int8).view(np.uint16)
    if (d[:, 3:] != 0).any():
        raise ValueError("descriptor bytes 6..31 must be zero")
    out = d[:, 0].astype(np.int64), d[:, 1].astype(np.int64)
    return (*out, d[:, 2].astype(np.int64)) if sink else out


def _index_beats(entries: np.ndarray) -> np.ndarray:
    """Entries ``(F, E)`` (-1 unused) -> uint16 ``(F, 16 ceil(E/16))``."""
    f, e = entries.shape
    w = 16 * -(-e // 16)
    idx = np.full((f, w), UNUSED, dtype=np.uint16)
    idx[:, :e] = np.where(entries < 0, UNUSED, entries)
    return idx


def split_scores(out: Any, B: int = 16, MODE: int = MODE_PAGE,  # noqa: N803
                 DENSE_MAX: int | None = None, G: int = 1,
                 SINK_MAX: int = 1, D: int = D) -> tuple[np.ndarray, np.ndarray]:  # noqa: N803
    """Call-1 output -> (entries ``(F, E)`` int64, -1 unused; scores ``(F, E, 16)`` for
    G = 1, ``(F, E, 16, G)`` for G > 1: the stream order)."""
    p = select_and_score_params(B, MODE, DENSE_MAX, G, SINK_MAX, D)
    out = np.ascontiguousarray(np.asarray(out).astype(np.int32))
    f = out.shape[0]
    idx = out[:, :p["IDX_W"]].copy().view(np.uint16)[:, :p["E"]].astype(np.int64)
    sc = out[:, p["IDX_W"]:].astype(np.int64).reshape(f, p["E"], BLK, G)
    return np.where(idx == UNUSED, -1, idx), (sc[..., 0] if G == 1 else sc)


def pack_weights(entries: Any, w: Any) -> np.ndarray:
    """Call-2 frames, int16 ``(F, X_W)``, from entries ``(F, E)`` (-1 unused) and
    weights ``(F, E, 16)`` (G = 1) or ``(F, E, 16, G)`` (slot-major, A3)."""
    entries, w = np.asarray(entries), np.asarray(w)
    f = entries.shape[0]
    idx = _index_beats(entries).view(np.int16)
    return np.concatenate([idx, w.reshape(f, -1).astype(np.int16)], 1)


# --------------------------------------------------------------------------- checks
def _int(a: Any, what: str) -> np.ndarray:
    a = np.asarray(a)
    if not np.issubdtype(a.dtype, np.integer):
        raise TypeError(f"{what} must be an integer array, got {a.dtype}")
    return a.astype(np.int64)


def _in_range(a: np.ndarray, lo: int, hi: int, what: str) -> None:
    if a.size and (a.min() < lo or a.max() > hi):
        raise ValueError(f"{what} outside {lo}..{hi} (min {a.min()}, max {a.max()})")


def _cache(meta: np.ndarray | None, keys: np.ndarray, mw: int | None, d: int) -> int:
    n_tok = keys.shape[0]
    if keys.ndim != 2 or keys.shape[1] != d or n_tok % BLK:
        raise ValueError(f"keys/values {keys.shape}: expected (16 n_blk, D={d})")
    n_blk = n_tok // BLK
    if meta is not None and meta.shape != (n_blk, mw):
        raise ValueError(f"meta {meta.shape}, expected {(n_blk, mw)} for {n_blk} blocks")
    return n_blk


def _check_desc(n_cand: np.ndarray, n_dense: np.ndarray, n_blk: int, dm: int,
                n_sink: np.ndarray, sm: int) -> None:
    bad = (n_dense > dm) | (n_cand + n_dense > n_blk) | (n_sink > sm) | (n_sink > n_cand)
    if bad.any():
        i = int(np.nonzero(bad)[0][0])
        raise ValueError(f"frame {i}: n_sink={n_sink[i]} n_cand={n_cand[i]} n_dense={n_dense[i]} "
                         f"needs n_sink <= min(SINK_MAX={sm}, n_cand), n_dense <= DENSE_MAX={dm} "
                         f"and n_cand + n_dense <= n_blk={n_blk}")


# --------------------------------------------------------------------------- NumPy golden
def block_scores(q: np.ndarray, meta: np.ndarray, mode: int) -> np.ndarray:
    """Exact block scores of one query ``q`` ``(D,)`` against ``meta`` ``(n, MW)``."""
    if mode == MODE_PAGE:
        d = q.shape[-1]
        mn, mx = meta[:, :d], meta[:, d:]
        return np.maximum(q * mx, q * mn).sum(1)
    return meta @ q


def select(score: np.ndarray, n_cand: int, b: int, n_sink: int = 0) -> np.ndarray:
    """The best ``b`` of blocks ``[n_sink, n_cand)``, score descending, lower index first on
    ties; returned in ascending order."""
    idx = np.arange(n_sink, n_cand)
    order = idx[np.lexsort((idx, -score[n_sink:n_cand]))]
    return np.sort(order[:b])


def select_and_score(q: Any, meta: Any, keys: Any, *, B: int = 16,  # noqa: N803
                     MODE: int = MODE_PAGE, DENSE_MAX: int | None = None,
                     G: int = 1, SINK_MAX: int = 1, D: int = D) -> np.ndarray:  # noqa: N803
    """Call 1 (the reference; module docstring). int64 ``(frames, OUT_W)`` holding the
    int32 words of the output beats."""
    p = select_and_score_params(B, MODE, DENSE_MAX, G, SINK_MAX, D)
    x = np.asarray(q)
    if x.ndim != 2 or x.shape[1] != p["Q_W"]:
        raise ValueError(f"q frames {x.shape}, expected (frames, {p['Q_W']})")
    meta, keys = _int(meta, "meta"), _int(keys, "keys")
    n_blk = _cache(meta, keys, p["MW"], D)
    n_cand, n_dense, n_sink = descriptor(x, sink=True)
    _check_desc(n_cand, n_dense, n_blk, p["DENSE_MAX"], n_sink, SINK_MAX)
    qv = _int(x[:, 32:], "q").reshape(x.shape[0], G, D)
    for a, what in ((qv, "q"), (meta, "meta"), (keys, "keys")):
        _in_range(a, -QMAX, QMAX, what)
    e = p["E"]
    entries = np.full((x.shape[0], e), -1, dtype=np.int64)
    scores = np.zeros((x.shape[0], e, BLK, G), dtype=np.int64)
    kb = keys.reshape(n_blk, BLK, D)
    for f in range(x.shape[0]):
        nc, nd, ns = int(n_cand[f]), int(n_dense[f]), int(n_sink[f])
        score = sum(block_scores(qv[f, g], meta, MODE) for g in range(G))
        sel = select(score, nc, B, ns) if nc > ns else np.zeros(0, np.int64)
        entries[f, :ns] = np.arange(ns)  # the sink entries are positional (filler if absent)
        ent = np.concatenate([sel, np.arange(nc, nc + nd)])
        entries[f, SINK_MAX:SINK_MAX + len(ent)] = ent
        live = entries[f] >= 0
        scores[f, live] = np.einsum("esd,gd->esg", kb[entries[f, live]], qv[f])
    idx = _index_beats(entries).view(np.int32).astype(np.int64)
    return np.concatenate([idx, scores.reshape(x.shape[0], -1)], 1)


def weighted_gather(x: Any, values: Any, *, B: int = 16, MODE: int = MODE_PAGE,  # noqa: N803
                    DENSE_MAX: int | None = None, G: int = 1,
                    SINK_MAX: int = 1, D: int = D) -> np.ndarray:  # noqa: N803
    """Call 2 (the reference; module docstring). int64 ``(frames, D G)``."""
    p = weighted_gather_params(B, MODE, DENSE_MAX, G, SINK_MAX, D)
    x = np.asarray(x)
    if x.ndim != 2 or x.shape[1] != p["X_W"]:
        raise ValueError(f"x frames {x.shape}, expected (frames, {p['X_W']})")
    values = _int(values, "values")
    n_blk = _cache(None, values, None, D)
    _in_range(values, -QMAX, QMAX, "values")
    e = p["E"]
    idx = np.ascontiguousarray(x[:, :p["IDX_W"]].astype(np.int16)).view(np.uint16)
    idx = idx[:, :e].astype(np.int64)
    w = _int(x[:, p["IDX_W"]:], "weights").reshape(-1, e, BLK, G)
    _in_range(w, -WMAX, WMAX, "weights")
    unused = idx == UNUSED
    if (w[unused] != 0).any():
        raise ValueError("an unused entry carries a non-zero weight")
    if (idx[~unused] >= n_blk).any():
        raise ValueError(f"an entry indexes a block beyond n_blk={n_blk}")
    vb = values.reshape(n_blk, BLK, D)
    out = np.zeros((x.shape[0], G, D), dtype=np.int64)
    for f in range(x.shape[0]):
        live = ~unused[f]
        out[f] = np.einsum("esg,esd->gd", w[f, live], vb[idx[f, live]])
    return out.reshape(x.shape[0], G * D)


# --------------------------------------------------------------------------- torch fast paths
def _desc_t(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b = (x[:, :6].long() & 0xFF)
    return b[:, 0] | b[:, 1] << 8, b[:, 2] | b[:, 3] << 8, b[:, 4] | b[:, 5] << 8


def select_and_score_torch(q: torch.Tensor, meta: torch.Tensor, keys: torch.Tensor, *,  # noqa: N803
                           B: int = 16, MODE: int = MODE_PAGE, DENSE_MAX: int | None = None,
                           G: int = 1, SINK_MAX: int = 1, D: int = D,  # noqa: N803
                           detail: bool = False) -> Any:
    """Call 1 on torch tensors (the fast path; same result as ``select_and_score``, which
    alone validates its inputs). With ``detail``: ``(out, {"score", "cand", "selected",
    "entries", "n_cand", "n_dense"})``."""
    import torch  # torch only on the fast paths: the NumPy golden needs none

    p = select_and_score_params(B, MODE, DENSE_MAX, G, SINK_MAX, D)
    dev = q.device
    f = q.shape[0]
    n_blk = keys.shape[0] // BLK
    n_cand, n_dense, n_sink = _desc_t(q)
    qv = q[:, 32:].double().reshape(f, G, D)
    m = meta.double()
    if MODE == MODE_PAGE:
        score = qv.clamp_min(0) @ m[:, D:].T + qv.clamp_max(0) @ m[:, :D].T
    else:
        score = qv @ m.T
    score = score.sum(1).round().long()  # (F, n_blk), summed over the G queries
    idx = torch.arange(n_blk, device=dev)
    cand = (idx[None] < n_cand[:, None]) & (idx[None] >= n_sink[:, None])
    big = (int(score.abs().max()) + 1 if score.numel() else 1) * n_blk * 4
    key = torch.where(cand, -score * n_blk + idx[None], torch.full_like(score, big))
    rank = torch.empty_like(key)
    rank.scatter_(1, key.sort(1).indices, idx[None].expand(f, -1).contiguous())
    selected = cand & (rank < B)
    e = p["E"]
    er = e - SINK_MAX  # the entries after the positional sink entries
    dense = (idx[None] >= n_cand[:, None]) & (idx[None] < (n_cand + n_dense)[:, None])
    take = selected | dense
    k2 = torch.where(take, idx[None], idx[None] + n_blk).sort(1).values[:, :er]
    if k2.shape[1] < er:
        k2 = torch.cat([k2, torch.full((f, er - k2.shape[1]), 2 * n_blk, device=dev)], 1)
    sink = torch.arange(SINK_MAX, device=dev)[None].expand(f, -1)
    sink = torch.where(sink < n_sink[:, None], sink, torch.full_like(sink, 2 * n_blk))
    k2 = torch.cat([sink, k2], 1)
    live = k2 < n_blk
    entries = torch.where(live, k2, torch.full_like(k2, -1))
    kb = keys.double().reshape(n_blk, BLK, D)
    ks = kb[entries.clamp_min(0)]  # (F, E, 16, D)
    sc = torch.einsum("fesd,fgd->fesg", ks, qv).round().long()
    sc = torch.where(live[:, :, None, None], sc, torch.zeros_like(sc))
    iw = 16 * -(-e // 16)
    ix = torch.full((f, iw), UNUSED, dtype=torch.long, device=dev)
    ix[:, :e] = torch.where(live, entries, torch.full_like(entries, UNUSED))
    words = ix[:, 0::2] | ix[:, 1::2] << 16
    words = torch.where(words >= 1 << 31, words - (1 << 32), words)
    out = torch.cat([words, sc.reshape(f, -1)], 1)
    if detail:
        return out, {"score": score, "cand": cand, "selected": selected, "entries": entries,
                     "n_cand": n_cand, "n_dense": n_dense, "n_sink": n_sink}
    return out


def weighted_gather_torch(x: torch.Tensor, values: torch.Tensor, *, B: int = 16,  # noqa: N803
                          MODE: int = MODE_PAGE, DENSE_MAX: int | None = None,
                          G: int = 1, SINK_MAX: int = 1, D: int = D,  # noqa: N803
                          ) -> torch.Tensor:
    """Call 2 on torch tensors (the fast path; same result as ``weighted_gather`` for
    well-formed frames)."""
    import torch  # torch only on the fast paths: the NumPy golden needs none

    p = weighted_gather_params(B, MODE, DENSE_MAX, G, SINK_MAX, D)
    f, e = x.shape[0], p["E"]
    n_blk = values.shape[0] // BLK
    idx = x[:, :e].long() & 0xFFFF
    live = idx != UNUSED
    w = x[:, p["IDX_W"]:].double().reshape(f, e, BLK, G)
    w = torch.where(live[:, :, None, None], w, torch.zeros_like(w))
    vb = values.double().reshape(n_blk, BLK, D)
    vs = vb[torch.where(live, idx, torch.zeros_like(idx))]  # (F, E, 16, D)
    return torch.einsum("fesg,fesd->fgd", w, vs).round().long().reshape(f, G * D)


__all__ = [
    "BLK",
    "DENSE_MAX",
    "D_ALLOWED",
    "MODES",
    "MODE_CLUSTER",
    "MODE_PAGE",
    "Q_W",
    "SELECT_AND_SCORE_SIGNATURE",
    "TIE",
    "UNUSED",
    "WEIGHTED_GATHER_SIGNATURE",
    "WMAX",
    "block_scores",
    "descriptor",
    "pack_queries",
    "pack_weights",
    "select",
    "select_and_score",
    "select_and_score_operands",
    "select_and_score_params",
    "select_and_score_torch",
    "split_scores",
    "weighted_gather",
    "weighted_gather_operands",
    "weighted_gather_params",
    "weighted_gather_torch",
]
