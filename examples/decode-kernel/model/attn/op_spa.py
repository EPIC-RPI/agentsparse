"""Descriptor and golden model of hw/rtl/op_spa.sv, the fused page-attention engine in the
operator slot (contract.md, phase-2 revision). The arithmetic is the injector's
``units.spa_frame`` / ``units.spa_core``, imported unchanged through ``spa_ref``; the
functions here only cut it at the module boundaries of the module plan (one function per
module) and build test stimuli. Parameters come from model/config.py.

Operands: the stream ``x`` (uint8 rows: ``pack_frame``, a 64-byte descriptor and ``G``
int8 queries), the resident ``kv_image`` (uint8: ``write_kv_image``), the output ``y``
(uint8 rows: ``out_words``, 33 beats per query at D = 128, 17 at D = 64). ``DENSE`` (cfg_user bit 0) runs every
frame of a call in the dense mode (the baseline in the same unit).
"""

from __future__ import annotations

import struct
from collections.abc import Sequence
from typing import Any

import numpy as np
from config import PARAMS
from spa_ref import core, frame

sf = frame
BEAT = sf.BEAT
D, T, G_MAX = PARAMS["D"], PARAMS["T"], PARAMS["G_MAX"]
PRM = sf.FrameParams(t=T, d=D, exp_w=PARAMS["EXP_W"], exp_f=PARAMS["EXP_F"],
                     pad=PARAMS["PAD_PCT"] / 100)
OUT_Q_BYTES = PRM.out_bytes()


def frame_params(p: dict[str, Any]) -> Any:
    """The frame format (``FrameParams``) at build parameters ``p``: ``PRM`` at the
    config's, another width when a call names one (``golden`` takes the call's)."""
    return sf.FrameParams(t=int(p["T"]), d=int(p["D"]), exp_w=int(p["EXP_W"]),
                          exp_f=int(p["EXP_F"]), pad=int(p["PAD_PCT"]) / 100)
HDR_BEATS = PRM.hdr_stride // BEAT  # 9: sv, lo (4 beats), hi (4 beats); 5 at D = 64
RAW_BEATS = PRM.raw_page // BEAT  # 129: sv, keys (64), values (64); 65 at D = 64
PLANE_BEATS = PRM.plane // BEAT  # 16: one token per beat at D = 128 (8 at D = 64: two tokens a beat)
TOKEN_BEATS = D // BEAT  # 4: raw beats per token (2 at D = 64)

SIGNATURE: dict[str, Any] = {
    "unit": "op_spa",
    "golden": "op_spa:golden",
    "operands": [
        {"name": "x", "role": "stream", "opnd": 0, "dtype": "uint8",
         "shape": ["frames", "in_row"], "layout": "row"},
        {"name": "kv_image", "role": "resident", "opnd": 1, "dtype": "uint8",
         "shape": ["img_bytes"], "layout": "row"},
    ],
    "out": {"name": "y", "role": "out", "dtype": "uint8",
            "shape": ["frames", "G*OUT_Q_BYTES"], "layout": "row"},
}
PORTS = ("in", "res", "out")
CSR = {"DENSE": (0, 1)}
FRAME = {"d": D, "g_max": G_MAX, "out_bytes_per_query": OUT_Q_BYTES}


def cfg_user(params: dict[str, Any]) -> int:
    """cfg_user of a call: bit 0 DENSE."""
    return int(params.get("DENSE", 0)) & 1


def _check_domain() -> None:
    if D not in (64, 128) or 2 * T > BEAT:
        raise ValueError("the plane layout needs D = 64 or 128 (a token's 2-bit plane half a "
                         "beat or one beat) and 2 T <= 32 (contract 4)")


_check_domain()


# ── one golden function per module ──────────────────────────────────────────────────────


def _field(data: bytes, name: str) -> int:
    for nm, code, off in sf.DESC_FIELDS:
        if nm == name:
            return int(struct.unpack_from("<" + code, data, off)[0])
    raise KeyError(name)


def frame_check(row: Any, img_bytes: int, dense_call: bool = False,
                params: dict[str, Any] | None = None) -> str | None:
    """spa_check: why the engine refuses the frame of input row ``row`` (its bytes as the
    stream delivers them, whole beats) over an image of ``img_bytes`` bytes, or None when
    it is inside the unit's domain (contract section 5, amendment 2026-11-23). ``"g=0"``:
    no queries (no job, no output beats); every other reason: the frame runs as an empty
    frame (no reads; OUT_Q_BYTES / 32 x min(g, G_MAX) beats of zero words). A region counts as read when
    the frame may read it: every candidate's header and four planes (not only the selected
    pages' planes), the centroids when ranked, the sink, the tail's raw pages. ``params``:
    the call's build parameters (``golden``'s), default config.PARAMS."""
    p = {**PARAMS, **(params or {})}
    prm, d, g_max = frame_params(p), int(p["D"]), int(p["G_MAX"])
    data = row if isinstance(row, bytes) else bytes(np.asarray(row, dtype=np.uint8))
    beats = -(-len(data) // BEAT)  # the stream delivers whole beats
    data = data + bytes(max(0, sf.DESC_BYTES - len(data)))
    f = {nm: _field(data, nm) for nm, _, _ in sf.DESC_FIELDS}
    g, nt = f["g"], f["n_tiers"]
    if g == 0:
        return "g=0"
    tiers = [struct.unpack_from("<BBH", data, sf.TIER_OFFSET + 4 * i) for i in range(4)]
    dense = bool(f["flags"] & sf.F_DENSE) or dense_call
    ranked = not dense and f["n_cand"] > tiers[0][2]
    if g > g_max:
        return "g>G_MAX"
    if beats < 2 + (d // BEAT) * g:
        return "short"
    if not 1 <= nt <= 4:
        return "n_tiers"
    if any(kb not in core.BITS or vb not in core.BITS for kb, vb, _ in tiers[:nt]):
        return "bits"
    if f["kf"] < p["KF_MIN"]:
        return "kf"
    if ranked and f["n_cand"] > p["N_CAND_MAX"]:
        return "n_cand"
    names = ("cent_base", "hdr_base", "key_base", "val_base", "sink_base", "tail_base")
    if any(f[n] % BEAT for n in names):
        return "align"
    top = f["page_first"] + f["n_cand"]
    ends = []
    if ranked:
        ends.append(f["cent_base"] + top * d)
    if f["n_cand"]:
        ends += [f["hdr_base"] + top * prm.hdr_stride, f["key_base"] + top * prm.page_planes,
                 f["val_base"] + top * prm.page_planes]
    if f["flags"] & sf.F_SINK:
        ends.append(f["sink_base"] + prm.raw_stride)
    if f["n_tail"]:
        ends.append(f["tail_base"] + -(-f["n_tail"] // prm.t) * prm.raw_stride)
    if any(e > img_bytes for e in ends):
        return "image"
    return None


def front_fields(row: Any, img_bytes: int | None = None, dense_call: bool = False
                 ) -> dict[str, Any]:
    """spa_front: the descriptor fields of one input row (``parse_frame``), the queries
    as G_MAX x D int8 (rows past g zero) and their sum over the frame's queries; ``reject``
    (``frame_check`` over ``img_bytes``, None: not checked) and the job's ``n_cand``,
    ``n_tail``, ``sink``, 0 for a refused frame."""
    data = row if isinstance(row, bytes) else bytes(np.asarray(row, dtype=np.uint8))
    why = None if img_bytes is None else frame_check(row, img_bytes, dense_call)
    data = data + bytes(max(0, sf.DESC_BYTES - len(data)))  # a one-beat frame: as frame_check
    desc, q = sf.parse_frame(data, D)
    g = min(desc.g, G_MAX)
    qq = np.zeros((G_MAX, D), dtype=np.int64)
    qq[:g] = q[:g]
    rej = why is not None
    return {"desc": desc, "q": qq, "q_sum": qq.sum(0), "g": g, "reject": why,
            "n_cand": 0 if rej else desc.n_cand, "n_tail": 0 if rej else desc.n_tail,
            "sink": False if rej else desc.sink}


def query_store(query_bytes: bytes, g: int, kept: Any = None) -> tuple[np.ndarray, np.ndarray]:
    """spa_qbuf: the frame's queries as G_MAX x D int8 as its read port returns them, from
    the query beats received (``query_bytes``; the queries past them keep ``kept``, what
    the RAMs held, zeros by default), rows ``g`` and above read as zeros; and their sum
    over the queries."""
    qq = np.zeros((G_MAX, D), dtype=np.int64) if kept is None else np.array(kept, dtype=np.int64)
    q = np.frombuffer(query_bytes, dtype=np.int8).astype(np.int64)
    qq.reshape(-1)[:q.size] = q
    qq[min(g, G_MAX):] = 0
    return qq, qq.sum(0)


def cent_scores(q: Any, cent: Any) -> np.ndarray:
    """spa_cent: every candidate's score (``centroid_score``)."""
    return core.centroid_score(np.asarray(q), np.asarray(cent))


def kth_select(scores: Sequence[int], k: int) -> tuple[int, int]:
    """spa_select: for 1 <= k <= len(scores), the k-th largest score ``thr`` and the
    number ``take`` of scores equal to ``thr`` among the top k (the lowest indices)."""
    s = sorted((int(v) for v in scores), reverse=True)
    if not 1 <= k <= len(s):
        raise ValueError("1 <= k <= candidates")
    thr = s[k - 1]
    return thr, k - sum(v > thr for v in s)


def tier_bounds(scores: Sequence[int], tier_n: Sequence[int]) -> list[tuple[int, int, int]]:
    """spa_scores (spa_bounds over the frame's stored scores): per tier entry of four,
    ``(mode, thr, take)`` from the cumulative count ``C_i = n_0 + .. + n_i``: mode 0 none
    (``C_i = 0``; thr, take 0), 1 all (``C_i >= n_cand``; 0, 0), 2 the ``C_i``-th largest
    score and its tie budget (``kth_select``)."""
    out, c, n = [], 0, len(scores)
    for i in range(4):
        c += int(tier_n[i]) if i < len(tier_n) else 0
        if c == 0:
            out.append((0, 0, 0))
        elif c >= n:
            out.append((1, 0, 0))
        else:
            out.append((2, *kth_select(scores, c)))
    return out


def rank_pages(desc: Any, scores: Any, dense_call: bool = False) -> list[tuple[int, int, int]]:
    """spa_rank: the selected pages ``(page, kb, vb)`` in ascending order, as
    ``attend_frame`` selects them (``rank_blocks`` and ``tier_bits``)."""
    dense = desc.dense or dense_call
    tiers = ((8, 8, desc.n_cand),) if dense else desc.tiers
    nc = desc.n_cand
    if not dense and nc > tiers[0][2]:
        rank = core.rank_blocks(np.asarray(scores), np.ones(nc, dtype=bool))
    else:
        rank = np.arange(nc)
    kb, vb = sf.tier_bits(rank, tiers)
    return [(desc.page_first + int(i), int(kb[i]), int(vb[i])) for i in np.nonzero(kb)[0]]


def cent_fetches(desc: Any, cent_chunk: int | None = None) -> list[tuple[int, int]]:
    """spa_cfetch: a ranked frame's centroid fetches ``(offset, bytes)``: the candidates'
    centroids in ascending order, cut where the page index is a multiple of ``cent_chunk``
    (a power of two; at D = 128 and a chunk of 4 a 512-byte aligned fetch when the region
    is) and at the frame's last candidate; 0: one fetch, the trace's own."""
    chunk = PARAMS["CENT_CHUNK"] if cent_chunk is None else cent_chunk
    if chunk & (chunk - 1):
        raise ValueError("CENT_CHUNK: 0 or a power of two")
    out, i, n = [], 0, desc.n_cand
    while i < n:
        p = desc.page_first + i
        c = n - i if chunk == 0 else min(chunk - p % chunk, n - i)
        out.append((desc.cent_base + p * D, c * D))
        i += c
    return out


def frame_fetches(desc: Any, selected: Sequence[tuple[int, int, int]], dense_call: bool = False,
                  cent_chunk: int | None = None) -> list[tuple[int, int, str]]:
    """spa_sched: the frame's fetches ``(offset, bytes, purpose)`` in trace order from the
    descriptor and the selection (cross-tested against ``attend_frame``'s trace), the
    centroids cut as ``cent_fetches`` cuts them (``cent_chunk = 0``: the trace's one
    fetch)."""
    dense = desc.dense or dense_call
    out = []
    if not dense and desc.n_cand > desc.tiers[0][2]:
        out += [(a, n, "cent") for a, n in cent_fetches(desc, cent_chunk)]
    if desc.sink:
        out.append((desc.sink_base, PRM.raw_page, "sink"))
    for p, kb, vb in selected:
        out += [(desc.hdr_base + p * PRM.hdr_stride, PRM.hdr_bytes(desc.levels), "hdr"),
                (desc.key_base + p * PRM.page_planes, kb // 2 * PRM.plane, "key"),
                (desc.val_base + p * PRM.page_planes, vb // 2 * PRM.plane, "val")]
    for j in range(-(-desc.n_tail // T)):
        out.append((desc.tail_base + j * PRM.raw_stride, PRM.raw_page, "tail"))
    return out


def frame_requests(desc: Any, selected: Sequence[tuple[int, int, int]], base: int = 0,
                   dense_call: bool = False, cent_chunk: int | None = None,
                   split: bool = False) -> Any:
    """spa_sched: the port requests ``(address, beats)`` (``requests``: 512-byte cuts,
    4 KiB boundaries), the image at ``base``; ``split``: as two lists, the centroid
    requests and the others (each in order: with two frames in flight the next frame's
    centroid requests go between this frame's others, ``merges``)."""
    fx = frame_fetches(desc, selected, dense_call, cent_chunk)
    cut = [[(a, n // BEAT) for a, n, _ in sf.requests([sf.Fetch(base + a, n, pur, 0)])]
           for a, n, pur in fx]
    if not split:
        return [r for c in cut for r in c]
    cent = [r for c, (_, _, pur) in zip(cut, fx) if pur == "cent" for r in c]
    rest = [r for c, (_, _, pur) in zip(cut, fx) if pur != "cent" for r in c]
    return cent, rest


SEG_KIND = {"cent": 0, "sink": 1, "tail": 1, "hdr": 2, "key": 3, "val": 4, "end": 5}


def page_commands(desc: Any, selected: Sequence[tuple[int, int, int]], base: int = 0,
                  dense_call: bool = False) -> list[tuple[int, int, int, int, int]]:
    """spa_pfetch: the back frame's fetch commands ``(kind, address, beats, planes, valid
    tokens)`` (the segment kinds of ``SEG_KIND``): the sink, every selected page's header,
    key planes and value planes, the tail's raw pages, then the end segment (no fetch:
    address and beats 0; its planes and valid tokens are not read). Planes are 4 and valid
    tokens T unless the part says otherwise."""
    out = []
    it = iter(selected)
    tails = 0
    for a, n, pur in frame_fetches(desc, selected, dense_call):
        if pur == "cent":
            continue
        np_, nt = 4, T
        if pur == "hdr":
            _, kb, vb = next(it)
        elif pur == "key":
            np_ = kb // 2
        elif pur == "val":
            np_ = vb // 2
        elif pur == "tail":
            nt = min(T, desc.n_tail - T * tails)
            tails += 1
        out.append((SEG_KIND[pur], base + a, n // BEAT, np_, nt))
    return out + [(SEG_KIND["end"], 0, 0, 4, T)]


class FrameStages:
    """spa_frames, cycle by cycle: which frame is where (the front register of spa_front,
    the back register here). Rules: a frame enters the back register (``kload``) when the
    front holds one not yet handed and the back is free; it leaves the front (``f_free``)
    when it is in the back and its selection is done (no selection: done at once); the back
    frees at its last output beat (``k_done``). ``k_thr`` (the back frame's thresholds are
    ready) and ``cent_wait`` (its centroids are not all issued) are about the frame in both
    registers. ``load_ok``: FLIGHT 2 always, FLIGHT 1 only with the back free. ``fpar`` flips
    when a frame leaves the front; the back takes the front's ``fpar``."""

    def __init__(self, flight: int | None = None) -> None:
        self.flight = PARAMS["FLIGHT"] if flight is None else flight
        self.handed = self.s1d = self.kbusy = self.kstart = False
        self.fpar = self.kpar = 0

    def step(self, f_valid: bool, f_start: bool, f_ranked: bool, s1_done: bool,
             c_busy: bool, k_done: bool) -> dict[str, Any]:
        """The outputs of this cycle; then the state moves to the next."""
        kload = f_valid and not self.handed and not self.kbusy
        f_free = f_valid and self.handed and self.s1d
        out = {"kload": kload, "f_free": f_free, "k_start": self.kstart,
               "k_thr": not (f_valid and self.handed and not self.s1d),
               "cent_wait": f_valid and self.handed and c_busy,
               "load_ok": self.flight > 1 or not self.kbusy,
               "idle": not f_valid and not self.kbusy, "fpar": self.fpar, "kpar": self.kpar}
        if f_start:
            self.s1d = not f_ranked
        elif s1_done:
            self.s1d = True
        handed, fpar = self.handed, self.fpar
        if f_free:
            handed, fpar = False, 1 - self.fpar
        if kload:
            handed, self.kbusy, self.kpar = True, True, self.fpar
        elif k_done:
            self.kbusy = False
        self.handed, self.fpar, self.kstart = handed, fpar, kload
        return out


def frame_stages(events: Sequence[tuple[bool, bool, bool, bool, bool, bool]],
                 flight: int | None = None) -> list[dict[str, Any]]:
    """spa_frames: the outputs of every cycle of ``events`` (per cycle ``f_held, f_start,
    f_ranked, s1_done, c_busy, k_done``) from reset, by the rules of ``FrameStages``."""
    fs = FrameStages(flight)
    return [fs.step(*e) for e in events]


def merges(log: Sequence[Any], a: Sequence[Any], b: Sequence[Any]) -> bool:
    """Whether ``log`` interleaves ``a`` and ``b`` with each one's order kept (the request
    order of two frames in flight: the back frames' non-centroid requests ``a`` and the
    front frames' centroid requests ``b``, each in frame order)."""
    if len(log) != len(a) + len(b):
        return False
    js = {0}  # the positions in b reachable after each prefix of log (i = k - j in a)
    for k, e in enumerate(log):
        js = {j2 for j in js for j2, ok in ((j, k - j < len(a) and a[k - j] == e),
                                            (j + 1, j < len(b) and b[j] == e)) if ok}
        if not js:
            return False
    return True


def issue_pick(turn: int, p_want: bool, c_want: bool, every: int | None = None
               ) -> tuple[str | None, int]:
    """spa_sched: which command source the next issue serves, ``"c"`` (the front frame's
    centroid chunk), ``"p"`` (the back frame's fetch) or None, and the turn count after it
    (back-frame fetches issued since the last centroid chunk, saturating at ``every``): a
    centroid chunk goes when no back-frame fetch waits or ``every`` of them went since the
    last one (``every = 0``: centroid chunks first)."""
    every = PARAMS["CENT_EVERY"] if every is None else every
    if c_want and (not p_want or turn >= every):
        return "c", 0
    if p_want:
        return "p", min(turn + 1, every)
    return None, turn


def route_beats(fetches: Sequence[tuple[int, int, str]]) -> dict[str, list[tuple[str, int]]]:
    """spa_route: where every response beat of a frame goes, in order, per output: ``cent``
    (centroid beats), ``k`` and ``v`` (``(kind, index)``: ``meta`` header beats, ``plane``
    beats, ``raw`` beats, numbered within their part of the page) and the closing ``end``
    marker on ``v``."""
    out: dict[str, list[tuple[str, int]]] = {"cent": [], "k": [], "v": []}
    for _, n, pur in fetches:
        beats = n // BEAT
        if pur == "cent":
            out["cent"] += [("cent", i) for i in range(beats)]
        elif pur in ("sink", "tail"):
            half = (beats - 1) // 2
            out["v"].append(("meta", 0))
            out["k"] += [("raw", i) for i in range(half)]
            out["v"] += [("raw", i) for i in range(half)]
        elif pur == "hdr":
            out["v"].append(("meta", 0))
            out["k"] += [("meta", i) for i in range(beats - 1)]
        else:
            out["k" if pur == "key" else "v"] += [("plane", i) for i in range(beats)]
    out["v"].append(("end", 0))
    return out


P_META, P_PLANE, P_RAW, P_END = 0, 1, 2, 3  #: parts of a side's beat (spa_route)


def split_planes(beats: Sequence[tuple[bytes, int, int, int, int]]
                 ) -> list[tuple[bytes, int, int, int, int]]:
    """spa_psplit: a side's beats ``(data, part, index, planes, valid tokens)`` with every
    plane beat cut into its tokens' planes, ``PER = 32 / (D / 4)`` of them (1 at D = 128,
    2 at D = 64): token ``h`` of a plane beat leaves as the beat's bytes ``h D / 4 ..
    (h + 1) D / 4 - 1`` padded with zeros to a beat, index ``PER x index + h``; every other
    beat unchanged."""
    tb = D // 4  # bytes of one token's 2-bit plane
    per = BEAT // tb
    out = []
    for data, part, idx, np_, nt in beats:
        if part != P_PLANE:
            out.append((bytes(data), part, idx, np_, nt))
            continue
        for h in range(per):
            out.append((bytes(data[h * tb:(h + 1) * tb]) + bytes(BEAT - tb), part,
                        per * idx + h, np_, nt))
    return out


def assemble_tokens(raw: bytes, kind: str, n_planes: int = 4) -> np.ndarray:
    """spa_planes: the T x D stored bytes of one page part: ``plane`` (the first
    ``n_planes`` planes, low bits 0: ``_unplanes``) or ``raw`` (T x D int8 bytes)."""
    if kind == "plane":
        return sf._unplanes(raw, n_planes, T, D)
    return np.frombuffer(raw, dtype=np.uint8).astype(np.int64).reshape(T, D)


MODE_RAW, MODE_LEVELS, MODE_TWOS, MODE_SIGNMAG = 0, 1, 2, 3


def deq_lane(code: Any, bits: int, mode: int, lo: Any = 0, hi: Any = 0) -> np.ndarray:
    """spa_deq: the int8 value of stored bytes ``code`` read at ``bits`` under ``mode``
    (raw int8; page-local levels ``level_value``; ``reconstruct`` in two's complement or
    sign-magnitude)."""
    c = np.asarray(code, dtype=np.int64)
    if mode == MODE_RAW:
        return np.where(c >= 128, c - 256, c)
    if mode == MODE_LEVELS:
        return core.level_value(c, bits, lo, hi, PRM.pad)
    return core.reconstruct(sf._split(c), bits, "twos" if mode == MODE_TWOS else "signmag",
                            PRM.pad)


def level_product(code: Any, bits: int, lo: Any, hi: Any) -> np.ndarray:
    """spa_rl: ``(hi - lo) L`` with ``L`` the code's retained bits plus the pad (the
    product inside ``level_value``)."""
    c = np.asarray(code, dtype=np.int64)
    k = 8 - bits
    lv = ((c >> k) << k) + (core.pad_value(bits, PRM.pad) if k else 0)
    return (np.asarray(hi, dtype=np.int64) - np.asarray(lo, dtype=np.int64)) * lv


def exp_entry(i: int) -> int:
    """spa_exp_rom: entry ``i`` of the exponent table (``exp_lut``)."""
    return int(core.exp_lut(PRM.exp_w, PRM.exp_f)[i])


def token_logits(q: Any, keys: Any, kappa_q: int, kf: int) -> np.ndarray:
    """spa_dot: ``y = logit2(q . k')`` of every token, (G, N)."""
    return core.logit2(sf.token_score(q, keys), kappa_q, kf)


def entry_ref(y: Any) -> np.ndarray:
    """spa_smax_ybuf: an entry's reference candidate ``mb = ceil(max / 256)`` per query,
    ``y`` (G, n) the logits of its valid tokens."""
    return np.array([core.ref_ceil(int(r.max())) for r in np.asarray(y)], dtype=np.int64)


def ref_update(m: Any, mb: Any) -> tuple[np.ndarray, np.ndarray]:
    """spa_smax_ref: the reference after an entry with candidate ``mb`` and the entry's
    rescale shift ``up``, per query. The frame's first entry (``m`` None) sets ``m = mb``,
    ``up = 0``; a later one gives ``max(m, mb)`` and ``up = max(mb - m, 0)`` (the module
    saturates ``up`` at 63, as ``vacc_sums`` does)."""
    mb = np.asarray(mb, dtype=np.int64)
    if m is None:
        return mb.copy(), np.zeros_like(mb)
    m = np.asarray(m, dtype=np.int64)
    return np.maximum(m, mb), np.maximum(mb - m, 0)


def token_weights(y: Any, m: Any) -> np.ndarray:
    """spa_smax_wpipe: the weights ``e`` (G, n) of an entry's valid tokens ``y`` (G, n)
    against the reference ``m`` (G,): ``exp2_neg``, ``LUT[(u >> 2) & 63] >> (u >> 8)``
    with ``u = 256 m - y``."""
    y = np.asarray(y)
    return np.stack([core.exp2_neg(y[g], int(m[g]), PRM.exp_w, PRM.exp_f)
                     for g in range(len(y))])


def smax_weights(entries: Sequence[np.ndarray]) -> list[dict[str, np.ndarray]]:
    """spa_smax: per entry (``y`` (G, n) of its valid tokens, in order) the page maximum's
    ``mb``, the reference ``m`` after it, the rescale shift ``up`` and the weights ``e``
    (the online form of ``attend_frame``): ``entry_ref``, ``ref_update``, ``token_weights``
    in turn, one per functional unit."""
    out, m = [], None
    for y in entries:
        mb = entry_ref(y)
        m, up = ref_update(m, mb)
        out.append({"mb": mb, "m": m.copy(), "up": up, "e": token_weights(y, m)})
    return out


def vmul_products(code: Any, bits: int, mode: int, sv: int, e: Any) -> np.ndarray:
    """spa_vmul: ``e_g sv v'`` of one chunk, (G, lanes), ``v'`` by ``deq_lane``."""
    v = deq_lane(np.asarray(code), bits, mode)
    return np.asarray(e, dtype=np.int64)[:, None] * int(sv) * v[None, :]


def vacc_ops(rescs: Sequence[Any], g: int, ups: Sequence[Any] | None = None
             ) -> list[tuple[Any, ...]]:
    """spa_vseq: the accumulator operations of one frame in order, from its value tokens'
    rescale flags (and shifts ``ups``, G_MAX each; none: one bit) and ``g``: per token,
    when it asks for a rescale, ``max(1, max(up))`` SHIFT passes of one bit,
    ``("shift", c, s)`` for the ``R = D / VLANES`` chunks with ``s`` the queries' shifts
    of the pass (1 while a query's shift is not done, else 0), then ``("add", c)``; at the
    end marker ``("read", q, c)`` for every row of the first ``g`` queries, then
    ``("clear", c)`` for every row (the next frame starts from zero)."""
    r = D // PARAMS["VLANES"]
    ops: list[tuple[Any, ...]] = []
    for i, resc in enumerate(rescs):
        if resc:
            up = np.minimum(np.asarray(ups[i]), 63) if ups is not None else np.ones(G_MAX, int)
            for p in range(max(1, int(up.max()))):
                s = tuple(int(u > p) for u in up)
                ops += [("shift", c, s) for c in range(r)]
        ops += [("add", c) for c in range(r)]
    ops += [("read", q, c) for q in range(g) for c in range(r)]
    return ops + [("clear", c) for c in range(r)]


def vacc_sums(steps: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
              ) -> tuple[np.ndarray, np.ndarray]:
    """spa_vacc, spa_vrf: ``acc`` (G, D) and ``den`` (G,) after the entries ``(up, e, sv, v')`` in
    order: ``acc >>= up``, then ``acc += (e sv) v'``, ``den += e`` (int64)."""
    acc = np.zeros((G_MAX, D), dtype=np.int64)
    den = np.zeros(G_MAX, dtype=np.int64)
    for up, e, sv, v in steps:
        acc >>= np.minimum(up, 63)[:, None]
        den >>= np.minimum(up, 63)
        acc += (e * sv[None, :]) @ v
        den += e.sum(1)
    return acc, den


def out_beats(acc: Any, den: Any, g: int) -> bytes:
    """spa_out: the frame's output words for its first g queries (``out_words``)."""
    return sf.out_words(np.asarray(acc)[:g], np.asarray(den)[:g], PRM)


def golden(x: np.ndarray, kv_image: np.ndarray, **params: Any) -> np.ndarray:
    """Output rows for input rows ``x`` over the KV image (``attend_frame``, ``out_words``);
    ``DENSE`` sets every frame's dense flag. The build parameters are the call's (``params``
    over config.PARAMS: the harness runs a ``--set D=64`` point in a process whose config
    is the base point's)."""
    p = {**PARAMS, **params}
    prm, g_max = frame_params(p), int(p["G_MAX"])
    out_q = prm.out_bytes()
    img = bytes(np.asarray(kv_image, dtype=np.uint8))
    dense = bool(int(p.get("DENSE", 0)))
    rows = []
    for row in np.asarray(x, dtype=np.uint8):
        why = frame_check(row, len(img), dense, p)
        if why is not None:  # a refused frame: zero words for min(g, G_MAX) queries
            g_r = 0 if why == "g=0" else min(_field(bytes(row), "g"), g_max)
            rows.append(np.zeros(g_r * out_q, dtype=np.uint8))
            continue
        desc, q = sf.parse_frame(bytes(row), prm.d)
        if dense:
            desc.dense = True
        r = sf.attend_frame(desc, q, img, prm)
        rows.append(np.frombuffer(sf.out_words(r.acc, r.den, prm), dtype=np.uint8))
    g = int(p.get("G", g_max))
    return (np.stack(rows) if rows else np.zeros((0, g * out_q), dtype=np.uint8))


# ── stimuli ─────────────────────────────────────────────────────────────────────────────


def random_image(rng: np.random.Generator, n_pages: int, tail: int, *, sink: bool = True,
                 levels: bool = True, repr_: str = "signmag", extremes: bool = False,
                 prm: Any = None) -> Any:
    """A KV image of ``n_pages`` clustered pages (tokens packed in a random order, the sink
    page first when ``sink``) and ``tail`` raw tokens; ``extremes``: keys, values and
    centroids at +-127, scales at 65535; ``prm`` the frame format (default ``PRM``)."""
    prm = PRM if prm is None else prm
    d = prm.d
    s = n_pages * T + tail
    lim = 128
    k = rng.integers(-127, lim, (s, d))
    v = rng.integers(-127, lim, (s, d))
    sv = rng.integers(1, 65536, s)
    if extremes:
        k = np.where(rng.random((s, d)) < 0.5, -127, 127)
        v = np.where(rng.random((s, d)) < 0.5, -127, 127)
        sv[:] = 65535
    order = np.arange(n_pages * T)
    first = T if sink else 0
    order[first:] = first + rng.permutation(n_pages * T - first)
    pages = order.reshape(n_pages, T)
    cent = rng.integers(-127, lim, (n_pages, d))
    if extremes:
        cent[:] = 127
    return sf.write_kv_image(k, v, sv, pages, cent, boundary=n_pages * T, sink=sink,
                             levels=levels, repr=repr_, params=prm)


def frame_desc(img: Any, n_tail: int, tiers: Sequence[Sequence[int]], *, g: int = G_MAX,
               kappa: float = 2.0 ** -9, dense: bool = False, n_cand: int | None = None
               ) -> Any:
    """The descriptor of a frame over ``img`` with ``n_tail`` tail tokens (0 allowed) and
    every clustered page but the sink a candidate (or the first ``n_cand``)."""
    kq, kf = core.kappa_fixed(kappa)
    nc = img.n_pages - img.page_first if n_cand is None else n_cand
    return sf.FrameDesc(cent_base=img.base("CENT"), hdr_base=img.base("HDR"),
                        key_base=img.base("KEY"), val_base=img.base("VAL"),
                        sink_base=img.base("POS"), tail_base=img.tail_base,
                        page_first=img.page_first, n_cand=nc, n_tail=n_tail, kappa_q=kq,
                        kf=kf, g=g, tiers=tuple(tuple(int(v) for v in t) for t in tiers),
                        dense=dense, sink=img.sink, levels=img.levels, repr=img.repr)


def random_queries(rng: np.random.Generator, g: int, extremes: bool = False,
                   d: int | None = None) -> np.ndarray:
    d = D if d is None else d
    if extremes:
        return np.where(rng.random((g, d)) < 0.5, -127, 127)
    return rng.integers(-127, 128, (g, d))


def pack_rows(descs: Sequence[Any], qs: Sequence[Any], g: int) -> np.ndarray:
    """Stream rows of frames (all with ``g`` queries)."""
    return np.stack([np.frombuffer(sf.pack_frame(d, q), dtype=np.uint8)
                     for d, q in zip(descs, qs, strict=True)])


TIER_SETS = (((4, 4, 3),), ((8, 8, 2), (4, 4, 3)), ((8, 8, 1), (6, 4, 1), (4, 2, 2), (2, 2, 1)),
             ((8, 8, 64),), ((2, 8, 2), (8, 2, 0), (6, 6, 2)), ((8, 8, 0),))


def workload(point: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
    """The operands of one harness point: one random image (``n_pages``, ``tail`` tokens;
    ``levels``, ``repr``, ``sink``) and ``frames`` frames over it cycling the tier sets
    (ranked, unranked, every bit width, empty tiers), tails from 0 to ``tail``, the
    queries of ``G`` (per call), at the call's build parameters (``D``); ``one_beat``: every
    frame cut to its first beat (g = 0 by the golden's padding: no output words; run it
    with ``G = 0`` and after a call with g >= 1, whose descriptor the front held before)."""
    rng = np.random.default_rng(int(point.get("seed", 0)))
    prm = frame_params({**PARAMS, **params})
    g = int(params.get("G", G_MAX)) or G_MAX  # G = 0 (one_beat): frames of G_MAX, then cut
    n_pages, tail = int(point.get("n_pages", 12)), int(point.get("tail", 20))
    img = random_image(rng, n_pages, tail, sink=bool(point.get("sink", True)),
                       levels=bool(point.get("levels", True)),
                       repr_=str(point.get("repr", "signmag")), prm=prm)
    descs, qs = [], []
    for i in range(int(point.get("frames", 4))):
        descs.append(frame_desc(img, int(rng.integers(0, tail + 1)),
                                TIER_SETS[i % len(TIER_SETS)], g=g))
        qs.append(random_queries(rng, g, d=prm.d))
    x = pack_rows(descs, qs, g)
    name = f"random_{n_pages}p_{tail}t"
    if point.get("one_beat"):  # every frame cut to its first beat (a review)
        x, name = np.ascontiguousarray(x[:, :BEAT]), name + "_one_beat"
    return {"operands": [x, np.frombuffer(img.data, dtype=np.uint8)], "elems": len(descs),
            "workload": name}
