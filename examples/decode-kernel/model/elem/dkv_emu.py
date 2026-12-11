"""Verbatim copies of the decode-kernel emulator's element ops (``model/dk_emu.py`` at
``SOURCE_COMMIT``): the golden functions of this study's tasks (contract 6). The
emulator's methods that are not free functions (``DkEmulator.rmsnorm``, ``add``, the
quantiser rounding of ``_act``) are restated in ``model/dk_elem.py`` and their source
expressions are checked by ``model/test_dk_vendor.py``. Do not edit: re-vendor instead.
"""

from __future__ import annotations

import numpy as np

import dkv_fp as F

f32 = np.float32
SOURCE_STUDY = "decode-kernel"
SOURCE_COMMIT = "ba32df0c223830dfe2dd3464e68e73666f749172"
SOURCE_FILE = "model/dk_emu.py"
SOURCE_SHA256 = "7c67965f88ab87f049c20ba5cb3176d375e467080ab02b94731fdd0ef8e62342"
COPIED = ['act_quant', 'row_scale', 'sum_sq', 'rope_apply', 'swiglu', 'argmax_c30']


def act_quant(x: np.ndarray, bits: int) -> tuple[np.ndarray, np.int64, np.float32,
                                                  np.float32]:
    """Contract 6.1 ``act_quant`` up to the rounding: ``(v, z, s, inv)`` with ``v = x * inv``
    (float32, in code units before the zero point), the zero point ``z`` and the scale
    ``s``; ``codes = clamp(rne(v) + z, 0, 2^b - 1)``. All-zero range: ``v = 0``, ``z = 0``,
    ``s = 0`` (C17)."""
    qmax = (1 << bits) - 1
    lo = min(np.min(x), x.dtype.type(0))
    hi = max(np.max(x), x.dtype.type(0))
    rg = F.ftz(hi - lo)
    if rg == 0:
        return np.zeros_like(x), np.int64(0), f32(0), f32(0)
    inv = F.ftz(f32(qmax) * F.recip(rg))
    z = np.int64(min(max(int(F.rne(F.ftz(-lo * inv))), 0), qmax))
    v = F.ftz(x * inv)
    s = F.ftz(rg * f32(1.0 / qmax))
    return v, z, s, inv


def row_scale(acc: np.ndarray, s_x: np.float32, e: np.ndarray) -> np.ndarray:
    """Contract 6.1 ``row_scale``: ``t = ldexp(s_x, -e[r])`` (flushed; an overflow to
    infinity is status 3), ``y = f32(acc) * t``."""
    with np.errstate(over="ignore"):
        t = np.ldexp(np.full(len(e), s_x, dtype=f32), -np.asarray(e, dtype=np.int32))
    t = F.ftz(t)
    return F.ftz(F.i2f(acc) * t)


def sum_sq(x: np.ndarray, lanes: int = 16) -> np.float32:
    """Contract 6.1 ``sum_sq`` (as revised in R1b): ``p[i] = sum_{c = i mod 16} x[c]^2``,
    each sequential in ``c``; then ``S = T(p0..p7) + T(p8..p15)`` with ``T(a..h) =
    ((a + b) + (c + d)) + ((e + f) + (g + h))``: a pairwise tree in index order."""
    dt = x.dtype.type
    p = np.zeros(lanes, dtype=x.dtype)
    for k in range(len(x) // lanes):
        seg = x[k * lanes:(k + 1) * lanes]
        p = F.ftz(p + F.ftz(seg * seg))
    while len(p) > 1:
        p = F.ftz(p[0::2] + p[1::2])
    return dt(p[0])


def rope_apply(x: np.ndarray, row: np.ndarray) -> np.ndarray:
    """Contract 6.1 ``rope`` on the last axis of ``x`` (length ``HD``) with one table row
    ``[cos[0..HD/2), sin[0..HD/2)]``: pairs ``(c, c + HD/2)``;
    ``lo' = (lo * cos) - (hi * sin)``, ``hi' = (lo * sin) + (hi * cos)``."""
    h = x.shape[-1] // 2
    cs, sn = row[:h].astype(x.dtype), row[h:].astype(x.dtype)
    lo, hi = x[..., :h], x[..., h:]
    out = np.empty_like(x)
    out[..., :h] = F.ftz(F.ftz(lo * cs) - F.ftz(hi * sn))
    out[..., h:] = F.ftz(F.ftz(lo * sn) + F.ftz(hi * cs))
    return out


def swiglu(g: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Contract 6.1 ``swiglu``: ``sg = sigmoid(g)``, ``a = g * sg``, ``out = a * u``."""
    sg = F.sigmoid(g)
    return F.ftz(F.ftz(g * sg.astype(g.dtype)) * u)


def argmax_c30(logits: np.ndarray) -> int:
    """C30: argmax by the monotonic integer key of the float32 bits; the lower id wins on
    equal keys; NaN refused."""
    x = np.asarray(logits, dtype=np.float32)
    if np.any(np.isnan(x)):
        raise F.NonFinite("argmax of NaN (status 3)")
    u = x.view(np.uint32).astype(np.int64)
    key = np.where(u >> 31, 0xFFFFFFFF - u, u | 0x80000000)
    return int(np.argmax(key))
