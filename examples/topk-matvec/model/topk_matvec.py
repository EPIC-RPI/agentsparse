"""Golden model: top-k column-select matvec by magnitude histogram (one function per module).

One activation vector x (N_IN signed ACT_W-bit integers) is read twice from a buffer.
Pass 1 counts the magnitudes into N_BINS bins (`histogram`); a scan from the largest
magnitude down finds the K-th largest magnitude T and how many elements equal to T to keep
(`find_threshold`); pass 2 keeps, in index order, every |x| > T and the first `take`
elements with |x| == T (`select_keep`). That is exactly the K-prefix of a stable sort by
descending |x| (ties: the lower index wins; the policy's tie="low_index"), emitted in
ascending index order. The kept columns of W (N_OUT x N_IN, signed W_W-bit) are read one
per cycle and accumulated exactly (`mac_columns`).

Cycle counts are design facts of the RTL (contract section 6), stated here so the
testbenches take them from the model: see `select_cycles` and `vector_cycles`.
"""
from __future__ import annotations

import numpy as np

from config import PARAMS

N_IN, N_OUT, K = PARAMS["N_IN"], PARAMS["N_OUT"], PARAMS["K"]
ACT_W, W_W, ACC_W = PARAMS["ACT_W"], PARAMS["W_W"], PARAMS["ACC_W"]
MAX_MAG, N_BINS, DENSE = PARAMS["MAX_MAG"], PARAMS["N_BINS"], PARAMS["DENSE"]
ACT_MIN, ACT_MAX = -(1 << (ACT_W - 1)), (1 << (ACT_W - 1)) - 1
W_MIN, W_MAX = -(1 << (W_W - 1)), (1 << (W_W - 1)) - 1

# Fixed cycle costs of the RTL schedule (topk_select / dense_select / topk_matvec).
SELECT_FIXED = 4  # start, end of pass 1, scan start/done hand-offs, end of pass 2
DENSE_FIXED = 1  # start, end of the single pass
MAC_TAIL = 3  # column read, product register, accumulate after the last selection


def _check_x(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.int64)
    if x.shape != (N_IN,):
        raise ValueError(f"x must have shape ({N_IN},), got {x.shape}")
    if x.min() < ACT_MIN or x.max() > ACT_MAX:
        raise ValueError(f"activations must fit signed {ACT_W}-bit")
    return x


def _wrap(v: np.ndarray, width: int) -> np.ndarray:
    m = 1 << width
    return ((v + (m >> 1)) % m) - (m >> 1)


def magnitude(x: np.ndarray) -> np.ndarray:
    """|x| of signed ACT_W-bit values, 0..MAX_MAG (|-2^(ACT_W-1)| = MAX_MAG fits unsigned)."""
    return np.abs(np.asarray(x, dtype=np.int64))


def histogram(mags: np.ndarray) -> np.ndarray:
    """Count of each magnitude 0..MAX_MAG (N_BINS counters)."""
    return np.bincount(np.asarray(mags, dtype=np.int64), minlength=N_BINS)


def find_threshold(hist: np.ndarray, k: int = K) -> tuple[int, int, int]:
    """(T, take, cycles): T is the K-th largest magnitude, `take` how many elements with
    |x| == T are kept (K minus the count above T), `cycles` the bins visited (one per
    cycle, from MAX_MAG down to T)."""
    if not 1 <= k <= int(np.sum(hist)):
        raise ValueError(f"k={k} must be in 1..{int(np.sum(hist))}")
    above = 0
    for b in range(MAX_MAG, -1, -1):
        if above + int(hist[b]) >= k:
            return b, k - above, MAX_MAG - b + 1
        above += int(hist[b])
    raise AssertionError("unreachable: the bins sum to at least k")


def select_keep(mags: np.ndarray, thr: int, take: int) -> np.ndarray:
    """Keep mask in index order: |x| > T, or |x| == T while fewer than `take` were kept."""
    mags = np.asarray(mags, dtype=np.int64)
    at_thr = mags == thr
    first_ties = at_thr & (np.cumsum(at_thr) <= take)
    return (mags > thr) | first_ties


def topk_select(x: np.ndarray, k: int = K) -> tuple[np.ndarray, int]:
    """(selected indices ascending, cycles from start to done) of the selector."""
    mags = magnitude(_check_x(x))
    thr, take, scan = find_threshold(histogram(mags), k)
    sel = np.flatnonzero(select_keep(mags, thr, take))
    return sel, select_cycles(scan)


def dense_select(x: np.ndarray) -> tuple[np.ndarray, int]:
    """Baseline: every index in order, one pass."""
    _check_x(x)
    return np.arange(N_IN), N_IN + DENSE_FIXED


def select_cycles(scan_cycles: int) -> int:
    """Cycles from start to done of topk_select: two passes, the scan, the hand-offs."""
    return 2 * N_IN + (scan_cycles - 1) + SELECT_FIXED


def mac_columns(xs: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """N_OUT accumulators of sum_j cols[:, j] * xs[j], wrapped to ACC_W bits."""
    xs = np.asarray(xs, dtype=np.int64)
    cols = np.asarray(cols, dtype=np.int64).reshape(N_OUT, len(xs))
    return _wrap(cols @ xs, ACC_W)


def topk_matvec(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """(y[N_OUT], selected indices ascending, columns read) of the whole unit."""
    w = np.asarray(w, dtype=np.int64)
    if w.shape != (N_OUT, N_IN):
        raise ValueError(f"w must have shape ({N_OUT}, {N_IN}), got {w.shape}")
    if w.min() < W_MIN or w.max() > W_MAX:
        raise ValueError(f"weights must fit signed {W_W}-bit")
    sel, _ = dense_select(x) if DENSE else topk_select(x)
    y = mac_columns(np.asarray(x, dtype=np.int64)[sel], w[:, sel])
    return y, sel, len(sel)


def vector_cycles(x: np.ndarray) -> int:
    """Cycles from start to done of the whole unit for one vector."""
    _, cycles = dense_select(x) if DENSE else topk_select(x)
    return cycles + MAC_TAIL


def topk_reference(x: np.ndarray, k: int = K) -> np.ndarray:
    """The policy's definition (tie="low_index"): K-prefix of a stable descending sort by
    |x|, returned ascending. Used only to test that the histogram method equals it."""
    order = np.argsort(-np.abs(np.asarray(x, dtype=np.int64)), kind="stable")
    return np.sort(order[:k])


def pack_column(w: np.ndarray, j: int) -> int:
    """Column-RAM word for column j: row i in bits [i*W_W +: W_W]."""
    word = 0
    for i in range(N_OUT):
        word |= (int(w[i, j]) & ((1 << W_W) - 1)) << (i * W_W)
    return word
