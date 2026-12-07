"""Golden model of the top-k column-select matvec operator unit (one function per module).

Per frame, one activation vector x (N_IN signed ACT_W-bit integers) arrives on the input
stream, IN_ACTS activations per word. The unit keeps the K activations of largest |x|
(ties: the lower index wins), reads only their weight columns from resident memory and
computes y = W[:, sel] @ x[sel] exactly; y (N_OUT int32 values) leaves on the output
stream. It never sorts: |x| is a small integer, so a histogram of the magnitudes gives the
K-th largest magnitude T, and a second pass keeps every |x| > T and the first ``take``
elements with |x| == T (``find_threshold``, ``select_keep``). That is the K-prefix of a
stable sort by descending |x|, the policy's ``tie="low_index"``.

Modules and their golden functions (the RTL headers name them):

    tkm_loader     load_frame         input words -> activation buffer, magnitudes
    tkm_histogram  histogram          one counter per magnitude
    tkm_threshold  find_threshold     T and take from the histogram
    tkm_front      front_frame        loader + histogram + scan: one frame's (T, take)
    tkm_select     select_pass        second pass: kept (index, x) in index order
    tkm_issue      column_requests    one column -> its read requests
    tkm_mac        mac_columns        accumulate x * column into N_OUT accumulators
    tkm_drain      drain_beats        accumulators -> output beats
    tkm_fetch      fetch_frame        issue + mac + drain for one frame's selections
    tkm_back       back_frame         select + fetch for one frame
    op_topk_matvec call               the unit: a call of cfg_frames frames

``topk_matvec(x_int, w_int, **params)`` is the unit-level golden function in the bridge
convention (the injector's ``unit_model`` and the operator runtime's ``golden`` backend),
``SIGNATURE`` its operand signature (harness.md, "operator"), and ``call_cycles`` the
cycle model of the RTL schedule (``Golden-timing`` of the top).
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np

from agentsparse.harness.memory_path.model import config as mp_config

from . import config

# ── parameters ───────────────────────────────────────────────────────────────────────


def params(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """The unit's effective parameters (config.PARAMS, then ``overrides``, re-derived)."""
    base = {k: v for k, v in config.PARAMS.items()}
    if overrides:
        unknown = sorted(set(overrides) - set(base))
        if unknown:
            raise ValueError(f"unknown unit parameters: {unknown}")
        base.update(overrides)
        base.update({k: v for k, v in config.derive(base).items() if k not in overrides})
    check(base)
    return base


def harness(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """The memory-path parameters the unit is built with: ``overrides``, else the harness
    names among the run's ``ASP_PARAMS`` (a study run), else the harness defaults."""
    if overrides is None:
        run = json.loads(os.environ.get("ASP_PARAMS") or "{}")
        overrides = {k: v for k, v in run.items() if k in mp_config.PARAMS}
    return mp_config.params(overrides)


def check(p: dict[str, Any], mp: dict[str, Any] | None = None) -> None:
    """The sizes the hardware supports (raises ValueError otherwise)."""
    mp = mp or mp_config.params()
    if p["N_IN"] % p["IN_ACTS"] or p["IN_ACTS"] & (p["IN_ACTS"] - 1):
        raise ValueError("N_IN must be a multiple of IN_ACTS (a power of two)")
    cb = col_beats(p, mp)
    if p["N_OUT"] * p["W_W"] % mp["BEAT_W"] or cb < 4 or cb & (cb - 1):
        raise ValueError("a weight column must be a power of two >= 4 beats (tkm_mac "
                         "reads a word again no sooner than 4 beats after it)")
    if p["N_IN"] >= 1 << p["CFG_K_W"]:
        raise ValueError("cfg_user's K field cannot hold N_IN")


def col_beats(p: dict[str, Any], mp: dict[str, Any]) -> int:
    """Read beats per weight column (N_OUT weights of W_W bits)."""
    return p["N_OUT"] * p["W_W"] // mp["BEAT_W"]


def req_beats(p: dict[str, Any], mp: dict[str, Any]) -> int:
    """Beats per request: a whole column, or MAX_BURST when the column is longer."""
    return min(mp["MAX_BURST"], col_beats(p, mp))


def cfg_user(k: int, dense: int, p: dict[str, Any]) -> int:
    """The configuration word: K in [CFG_K_W-1:0], DENSE at bit CFG_DENSE_BIT."""
    if not 0 <= k < 1 << p["CFG_K_W"]:
        raise ValueError(f"K={k} does not fit cfg_user's K field")
    return k | (int(bool(dense)) << p["CFG_DENSE_BIT"])


def mode(cfg: int, p: dict[str, Any]) -> tuple[int, bool]:
    """(K, dense) a configuration word means. K = 0 or K >= N_IN keeps every column, as
    the injector's ``vector_matvec`` does, and runs the dense path (no selector pass)."""
    k = cfg & ((1 << p["CFG_K_W"]) - 1)
    dense = bool((cfg >> p["CFG_DENSE_BIT"]) & 1) or k == 0 or k >= p["N_IN"]
    return k, dense


# ── data layouts (the operand signature's) ──────────────────────────────────────────


def stream_words(x: np.ndarray, p: dict[str, Any]) -> list[int]:
    """Input words of one frame: activation i in bits [(i % IN_ACTS)*ACT_W +: ACT_W] of
    word i // IN_ACTS (two's complement, little-endian byte order)."""
    raw = np.asarray(x, dtype=np.int64).astype(np.int8).tobytes()
    nb = p["IN_W"] // 8
    return [int.from_bytes(raw[i:i + nb], "little") for i in range(0, len(raw), nb)]


def weight_image(w: np.ndarray, p: dict[str, Any]) -> bytes:
    """Resident weights, layout ``column``: column j (w[:, j], N_OUT int8, row 0 first) at
    byte offset j * N_OUT; N_IN * N_OUT bytes in all, no padding."""
    w = np.asarray(w, dtype=np.int64)
    if w.shape != (p["N_OUT"], p["N_IN"]):
        raise ValueError(f"w must be ({p['N_OUT']}, {p['N_IN']}), got {w.shape}")
    return np.ascontiguousarray(w.T).astype(np.int8).tobytes()


def out_values(beats: list[bytes]) -> np.ndarray:
    """Output beats of one or more frames back to int32 values (little-endian, y[0]
    first)."""
    return np.frombuffer(b"".join(beats), dtype="<i4").astype(np.int64)


SIGNATURE: dict[str, Any] = {
    "unit": "op_topk_matvec",
    "golden": "agentsparse.harness.operator.units.topk_matvec.model.tkm:topk_matvec",
    "operands": [
        {"name": "x", "role": "stream", "opnd": 0, "dtype": "int8",
         "shape": ["frames", "N_IN"], "layout": "row",
         "bytes": "frames * N_IN",
         "layout_doc": "frame f, activation i at byte f*N_IN + i (two's complement); the "
                       "shell streams it as IN_W-bit words, IN_ACTS activations per word, "
                       "activation i in bits [(i % IN_ACTS)*8 +: 8]; in_last on word "
                       "N_IN/IN_ACTS - 1 of each frame. N_IN is a multiple of IN_ACTS."},
        {"name": "w", "role": "resident", "opnd": 1, "dtype": "int8",
         "shape": ["N_OUT", "N_IN"], "layout": "column",
         "bytes": "N_IN * N_OUT",
         "layout_doc": "column-major: byte j*N_OUT + o holds w[o, j] (numpy: "
                       "w.T.astype(int8).tobytes()); one column = N_OUT bytes = "
                       "N_OUT*8/BEAT_W beats, no padding (N_OUT*8 is a power-of-two "
                       "multiple of BEAT_W, >= 4 beats); base 4 KiB aligned"},
    ],
    "out": {"name": "y", "role": "out", "dtype": "int32", "shape": ["frames", "N_OUT"],
            "layout": "row", "bytes": "frames * N_OUT * 4",
            "layout_doc": "frame f, output o at byte (f*N_OUT + o)*4, int32 little-endian; "
                          "N_OUT*4/32 beats of 256 bits per frame, out_last on the last "
                          "beat of each frame"},
    "cfg_user": "K in bits [15:0] (0 or >= N_IN: every column), DENSE in bit 16",
    "params": ["N_IN", "N_OUT", "K", "DENSE"],
}


# ── one function per module ─────────────────────────────────────────────────────────


def magnitude(x: np.ndarray) -> np.ndarray:
    """|x| of signed ACT_W-bit values, 0..MAX_MAG (|-2^(ACT_W-1)| fits unsigned)."""
    return np.abs(np.asarray(x, dtype=np.int64))


def load_frame(x: np.ndarray, dense: bool, p: dict[str, Any]) -> tuple[list[int], np.ndarray]:
    """tkm_loader: (words written to the activation buffer, in order; magnitudes sent to
    the histogram, in index order: none in dense mode)."""
    mags = np.zeros(0, dtype=np.int64) if dense else magnitude(x)
    return stream_words(x, p), mags


def histogram(mags: np.ndarray, p: dict[str, Any]) -> np.ndarray:
    """tkm_histogram: count of each magnitude 0..MAX_MAG (N_BINS counters)."""
    return np.bincount(np.asarray(mags, dtype=np.int64), minlength=p["N_BINS"])


def find_threshold(hist: np.ndarray, k: int, p: dict[str, Any]) -> tuple[int, int, int]:
    """tkm_threshold: (T, take, cycles). T is the K-th largest magnitude, ``take`` how many
    elements with |x| == T are kept (K minus the count above T), ``cycles`` the bins
    visited, one per cycle from MAX_MAG down to T. Needs 1 <= k <= sum(hist)."""
    if not 1 <= k <= int(np.sum(hist)):
        raise ValueError(f"k={k} must be in 1..{int(np.sum(hist))}")
    above = 0
    for b in range(p["MAX_MAG"], -1, -1):
        if above + int(hist[b]) >= k:
            return b, k - above, p["MAX_MAG"] - b + 1
        above += int(hist[b])
    raise AssertionError("unreachable: the bins sum to at least k")


def front_frame(x: np.ndarray, k: int, dense: bool, p: dict[str, Any]) -> tuple[int, int]:
    """tkm_front: the (T, take) handed to the back for one frame ((0, 0) in dense mode)."""
    if dense:
        return 0, 0
    thr, take, _ = find_threshold(histogram(magnitude(x), p), k, p)
    return thr, take


def select_keep(mags: np.ndarray, thr: int, take: int) -> np.ndarray:
    """Keep mask in index order: |x| > T, or |x| == T while fewer than ``take`` were kept."""
    mags = np.asarray(mags, dtype=np.int64)
    at_thr = mags == thr
    return (mags > thr) | (at_thr & (np.cumsum(at_thr) <= take))


def select_pass(x: np.ndarray, thr: int, take: int, dense: bool) -> list[tuple[int, int]]:
    """tkm_select: the (index, x) pairs pushed for the requests, ascending index."""
    x = np.asarray(x, dtype=np.int64)
    keep = np.ones(len(x), dtype=bool) if dense else select_keep(magnitude(x), thr, take)
    return [(int(i), int(x[i])) for i in np.flatnonzero(keep)]


def column_requests(cols: list[int], base: int, p: dict[str, Any], mp: dict[str, Any]
                    ) -> list[tuple[int, int]]:
    """tkm_issue: the (byte address, beats) requests for the columns, in order: column j
    at base + j * N_OUT, cut into requests of ``req_beats`` beats."""
    rb, cb = req_beats(p, mp), col_beats(p, mp)
    out = []
    for j in cols:
        for r in range(cb // rb):
            out.append((base + j * p["N_OUT"] + r * rb * mp["BEAT_BYTES"], rb))
    return out


def mac_columns(xs: list[int], cols: np.ndarray, p: dict[str, Any]) -> np.ndarray:
    """tkm_mac: N_OUT accumulators of sum_j cols[:, j] * xs[j] (exact; ACC_W cannot
    overflow, config.derive)."""
    xs_a = np.asarray(xs, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64).reshape(p["N_OUT"], len(xs_a))
    acc = cols @ xs_a
    lim = 1 << (p["ACC_W"] - 1)
    assert np.all((acc >= -lim) & (acc < lim)), "ACC_W too narrow (config.derive)"
    return acc


def drain_beats(acc: np.ndarray, mp: dict[str, Any]) -> list[bytes]:
    """tkm_drain: output beats of one frame, OUT_BYTES each: acc[0] first, int32 little-
    endian; the last beat carries out_last."""
    raw = np.asarray(acc, dtype=np.int64).astype("<i4").tobytes()
    ob = mp["OUT_BYTES"]
    return [raw[i:i + ob] for i in range(0, len(raw), ob)]


def fetch_frame(sel: list[tuple[int, int]], w: np.ndarray, base: int, p: dict[str, Any],
                mp: dict[str, Any]) -> tuple[list[tuple[int, int]], list[bytes]]:
    """tkm_fetch: (requests, output beats) of one frame's selections."""
    idx = [i for i, _ in sel]
    acc = mac_columns([v for _, v in sel], np.asarray(w)[:, idx], p)
    return column_requests(idx, base, p, mp), drain_beats(acc, mp)


def back_frame(x: np.ndarray, thr: int, take: int, dense: bool, w: np.ndarray, base: int,
               p: dict[str, Any], mp: dict[str, Any]
               ) -> tuple[list[tuple[int, int]], list[bytes]]:
    """tkm_back: (requests, output beats) of one frame, given the front's (T, take)."""
    return fetch_frame(select_pass(x, thr, take, dense), w, base, p, mp)


def call(xs: np.ndarray, w: np.ndarray, cfg: int, base: int, p: dict[str, Any],
         mp: dict[str, Any]) -> dict[str, Any]:
    """op_topk_matvec: one call of ``len(xs)`` frames. Returns ``requests`` (all frames,
    in order), ``out`` (output beats), ``lasts`` (indices of beats with out_last),
    ``selected`` (per frame, ascending indices) and ``y`` (frames x N_OUT)."""
    k, dense = mode(cfg, p)
    reqs: list[tuple[int, int]] = []
    beats: list[bytes] = []
    lasts: list[int] = []
    selected = []
    for x in np.asarray(xs, dtype=np.int64):
        thr, take = front_frame(x, k, dense, p)
        sel = select_pass(x, thr, take, dense)
        r, b = fetch_frame(sel, w, base, p, mp)
        reqs += r
        beats += b
        lasts.append(len(beats) - 1)
        selected.append([i for i, _ in sel])
    y = out_values(beats).reshape(len(selected), p["N_OUT"]) if selected else \
        np.zeros((0, p["N_OUT"]), dtype=np.int64)
    return {"requests": reqs, "out": beats, "lasts": lasts, "selected": selected, "y": y}


# ── the unit-level golden function (bridge.md convention) ───────────────────────────


def topk_matvec(x_int: np.ndarray, w_int: np.ndarray, K: int = config.PARAMS["K"],  # noqa: N803
                DENSE: int = 0) -> dict[str, np.ndarray]:  # noqa: N803
    """The unit on int64 arrays ``x_int`` (frames, n_in) and ``w_int`` (n_out, n_in).

    Returns ``out`` (frames, n_out) int64, the exact integer results the hardware writes
    (as int32), and ``selected`` (frames, n_in) bool when K selects (0 < K < n_in and not
    DENSE). Agrees bit for bit with the injector's ``vector_matvec.matvec`` at an
    accumulator wide enough not to overflow (ACC_W >= 28 covers any 5632-input frame)."""
    x = np.asarray(x_int, dtype=np.int64)
    w = np.asarray(w_int, dtype=np.int64)
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError(f"x (frames, n_in) and w (n_out, n_in), got {x.shape}, {w.shape}")
    if x.size and (x.min() < -128 or x.max() > 127) or w.size and (w.min() < -128
                                                                  or w.max() > 127):
        raise ValueError("operands must be int8")
    n_in = x.shape[1]
    dense = bool(DENSE) or K == 0 or n_in <= K
    if dense:
        mask = np.ones(x.shape, dtype=bool)
    else:
        mags = magnitude(x)
        mask = np.zeros(x.shape, dtype=bool)
        for r in range(x.shape[0]):
            hist = np.bincount(mags[r], minlength=129)
            above, thr = 0, 0
            for b in range(128, -1, -1):
                if above + int(hist[b]) >= K:
                    thr = b
                    break
                above += int(hist[b])
            mask[r] = select_keep(mags[r], thr, K - above)
    out = np.where(mask, x, 0) @ w.T
    res = {"out": out}
    if not dense:
        res["selected"] = mask
    return res


def topk_matvec_torch(x_int: Any, w_int: Any, K: int = config.PARAMS["K"],  # noqa: N803
                      DENSE: int = 0) -> dict[str, Any]:  # noqa: N803
    """The injector's fast path for ``topk_matvec`` (``unit_model`` looks for
    ``<function>_torch``): the same results on torch int64 tensors, through the
    injector's exact int8 kernels (``vector_matvec.matvec_torch`` with a 32-bit
    accumulator, which these operands cannot overflow). Operands within +-127 (the
    symmetric quantization's range; the injector refuses -128). Needs torch and the
    injector."""
    from torch_model_injector.units.vector_matvec import matvec_torch

    res = matvec_torch(x_int, w_int, ACC_W=32, SAT=1, K=0 if DENSE else K)
    return {k: res[k] for k in ("out", "selected") if k in res}


# ── cycle model ─────────────────────────────────────────────────────────────────────
#
# The RTL's schedule in the ideal environment the testbenches can reproduce: the input
# always valid, every request accepted at once, a request's beats available `latency`
# cycles after its handshake and returned one per cycle in request order, the output
# always ready. Each constant below is a count of registers on the path, explained in
# walkthrough.md ("Cycles per frame").

FRONT_TOPK = 5  # go -> loader active; magnitude and loaded registered; count registered
#                in the scan; scan done -> hand-off
FRONT_DENSE = 2  # loaded registered; -> hand-off
SEL_TO_REQ = 6  # hand-off -> element 0 decided (3), FIFO (1), issue take (1), request (1)
FLUSH = 6  # last beat -> MAC empty (4) -> drain go -> first output beat (2)


def threshold_cycles(hist: np.ndarray, k: int, p: dict[str, Any]) -> int:
    """tkm_threshold: cycles from start to done: the bins visited, one more because each
    bin's count is registered before the compare, and done registered."""
    return find_threshold(hist, k, p)[2] + 2


def loader_cycles(dense: bool, p: dict[str, Any]) -> int:
    """tkm_loader, input always valid: cycles from go to loaded (go's cycle is 0): the
    first word is taken in cycle 1, its last activation 32 cycles later, and loaded is
    registered with the last magnitude."""
    return p["IN_WORDS"] + 1 if dense else p["N_IN"] + 2


def select_cycles(i: int) -> int:
    """tkm_select, FIFO never full: cycle (go = 0) in which element i is decided: one
    cycle to read word 0, one to load it while word 1 is read."""
    return 3 + i


def drain_cycles(p: dict[str, Any], mp: dict[str, Any]) -> list[int]:
    """tkm_drain, output always ready: the cycle (go = 0) of each output beat: one cycle to
    read word 0, then one beat per cycle."""
    return list(range(2, 2 + p["N_OUT"] * p["OUT_LANE_W"] // mp["OUT_W"]))


def front_cycles(x: np.ndarray, k: int, dense: bool, p: dict[str, Any]) -> int:
    """tkm_front: cycles from a frame's go (the previous hand-off, or the call's start)
    to its hand-off: N_IN magnitudes at one per cycle, the scan (MAX_MAG - T + 1 bins),
    three registered hand-offs; dense: IN_WORDS words, one per cycle."""
    if dense:
        return p["IN_WORDS"] + FRONT_DENSE
    _, _, scan = find_threshold(histogram(magnitude(x), p), k, p)
    return p["N_IN"] + scan + FRONT_TOPK


def back_cycles(sel: list[tuple[int, int]], p: dict[str, Any], mp: dict[str, Any],
                latency: int) -> tuple[int, int]:
    """tkm_back: (cycles from the hand-off to the frame's out_last, to the next hand-off
    the back can take). Column c (index i_c) is requested no earlier than SEL_TO_REQ +
    i_c cycles after the hand-off, RPC + 1 cycles after the previous column, and 3 cycles
    after column c - COL_DEPTH has left the column FIFO; its beats follow at one per
    cycle once `latency` has passed. Exact while the selection FIFO never fills (it fills
    only when the column FIFO is the limit, which then sets the pace)."""
    cb, rb = col_beats(p, mp), req_beats(p, mp)
    rpc = cb // rb
    q_prev = -(10 ** 9)
    beat = -(10 ** 9)  # cycle of the last beat accepted
    ends: list[int] = []  # cycle of each column's last beat
    for c, (i, _) in enumerate(sel):
        q = max(SEL_TO_REQ + i, q_prev + rpc + 1)
        if c >= p["COL_DEPTH"]:
            q = max(q, ends[c - p["COL_DEPTH"]] + 3)
        for r in range(rpc):
            for _ in range(rb):
                beat = max(beat + 1, q + r + latency)
        ends.append(beat)
        q_prev = q
    out_beats = p["N_OUT"] * p["OUT_LANE_W"] // mp["OUT_W"]
    last = ends[-1] + FLUSH + out_beats - 1
    return last, last + 1


def call_cycles(xs: np.ndarray, cfg: int, p: dict[str, Any], mp: dict[str, Any],
                latency: int) -> int:
    """op_topk_matvec: cycles from the start pulse to the done pulse of a call in the
    ideal environment. The front of frame f+1 starts with the hand-off of frame f and
    overlaps the back of frame f; the back of frame f+1 starts when both are ready."""
    k, dense = mode(cfg, p)
    xs = np.asarray(xs, dtype=np.int64)
    if not len(xs):
        return 1
    front_go, back_free, last = 0, 0, 0
    for x in xs:
        hand = max(front_go + front_cycles(x, k, dense, p), back_free)
        thr, take = front_frame(x, k, dense, p)
        out_last, free = back_cycles(select_pass(x, thr, take, dense), p, mp, latency)
        last, back_free, front_go = hand + out_last, hand + free, hand
    return last + 1


def frame_cycles_formula(k: int, p: dict[str, Any], mp: dict[str, Any], latency: int,
                         first_idx: int = 0) -> int:
    """The steady-state cycles per frame a reader can check by hand (the back sets the
    pace): SEL_TO_REQ + first kept index + latency + K * COL_BEATS beats - 1 (the last
    beat's cycle) + FLUSH + the output beats. Equals back_cycles(...)[1] whenever the
    beats never wait for a request (true at the full size: a column's 64 beats take
    longer than requesting the next)."""
    out_beats = p["N_OUT"] * p["OUT_LANE_W"] // mp["OUT_W"]
    return SEL_TO_REQ + first_idx + latency + k * col_beats(p, mp) - 1 + FLUSH + out_beats
