"""Golden model of ``rtl/op_dense_small.sv``: an exact int8 matvec with an optional int32
bias, ``y = W x (+ b)``, 32 outputs per frame, accumulators wrapping at 32 bits (exact for
any N_IN below 2**17: |x w| <= 2**14 per term)."""

from __future__ import annotations

from typing import Any

import numpy as np

N_OUT = 32  # DS_LANES: one int8 weight per lane in each 256-bit beat
ACC_BITS = 32


def wrap32(v: np.ndarray) -> np.ndarray:
    return ((v.astype(np.int64) + (1 << 31)) % (1 << 32) - (1 << 31)).astype(np.int32)


def dense_small(x: np.ndarray, w: np.ndarray, b: np.ndarray | None = None,
                **params: Any) -> np.ndarray:
    """``x`` int [frames, n_in], ``w`` int8 [32, n_in], ``b`` int32 [32] or None ->
    int32 [frames, 32]."""
    x = np.asarray(x, dtype=np.int64)
    w = np.asarray(w, dtype=np.int64)
    if w.shape[0] != N_OUT or x.shape[-1] != w.shape[1] or w.shape[1] % N_OUT:
        raise ValueError(f"op_dense_small: w must be [{N_OUT}, n_in] with n_in a multiple "
                         f"of {N_OUT} matching x; got x {x.shape}, w {w.shape}")
    acc = x @ w.T
    if b is not None:
        acc = acc + np.asarray(b, dtype=np.int64).reshape(1, N_OUT)
    return wrap32(acc)


def cfg_user(n_in: int, bias: bool, p: dict[str, Any]) -> int:
    """cfg_user of a call: input beats per frame, and the bias flag."""
    nb = n_in // p["DS_LANES"]
    if not 0 < nb < 1 << p["DS_NB_W"] or n_in % p["DS_LANES"]:
        raise ValueError(f"n_in {n_in}: a positive multiple of {p['DS_LANES']} below "
                         f"{p['DS_LANES'] << p['DS_NB_W']}")
    return nb | (int(bias) << p["DS_BIAS_BIT"])


def requests(n_in: int, frames: int, bias: bool, w_base: int, b_base: int,
             p: dict[str, Any]) -> list[tuple[int, int]]:
    """The unit's resident requests, ``(address, beats)`` in issue order: the bias once
    (``DS_OUT_BEATS`` beats), then per frame the ``n_in`` weight columns in maximum-length
    requests cut at frame and page ends."""
    bb, page = p["BEAT_BYTES"], p["PAGE_BYTES"]
    out: list[tuple[int, int]] = []
    if frames == 0 or n_in == 0:
        return out
    if bias:
        out.append((b_base, p["DS_OUT_BEATS"]))
    for _ in range(frames):
        addr, left = w_base, n_in
        while left:
            n = min(p["MAX_BURST"], left, (page - addr % page) // bb)
            out.append((addr, n))
            addr += n * bb
            left -= n
    return out
