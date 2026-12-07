"""Error of the three fable5_llm cells against the real functions, from the golden models
of :mod:`.fable5_fx` (the cells equal them bit for bit: ``tb/third_party/test_fx_*.py``).

- rsqrt and recip: the result depends on ``v`` only through its normalised mantissa ``m``
  (31 or 32 leading bits) and an exact power of two, so a sweep over every mantissa is a
  sweep over every input with at most 31 (recip) or 32 (rsqrt) significant bits, for every
  ``p``. A wider ``v`` loses its low bits in the normalisation (floor), which adds at most
  2**-30 (recip) or 2**-31 (rsqrt) of relative error on the low side; measured here on
  random wide inputs with exact rational arithmetic.
- silu: every one of the 2**21 inputs.

``python -m agentsparse.harness.lib.model.fable5_fx_error [--stride N]`` prints the bounds
(``--stride 1``, the default, is the full sweep: about two minutes for rsqrt).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from typing import Any

import numpy as np

from agentsparse.harness.lib.model import fable5_fx as fx

CHUNK = 1 << 22


def _recip_np(m: np.ndarray) -> np.ndarray:
    seed = np.array(fx.recip_table(), dtype=np.int64)
    r = seed[(m >> 22) & 0xFF] << 15
    for _ in range(2):
        mr = (m * r) >> 30
        r = (r * ((2 << 30) - mr)) >> 30
    return r


def _rsqrt_np(m: np.ndarray) -> np.ndarray:
    seed = np.array(fx.rsqrt_table(), dtype=np.int64)
    idx = np.where(m >= 1 << 31, 256 + ((m >> 23) & 0xFF), (m >> 22) & 0xFF)
    r = seed[idx] << 15
    for _ in range(2):
        r2 = (r * r) >> 30
        mr2 = (m * r2) >> 30
        r = (r * ((3 << 30) - mr2)) >> 31
    return r


def recip_sweep(stride: int = 1) -> dict[str, Any]:
    """Relative error r*m/2**60 - 1 over every mantissa m in [2**30, 2**31) (step
    ``stride``)."""
    lo, hi = 1 << 30, 1 << 31
    worst_lo, worst_hi, at_lo, at_hi, n = 0.0, 0.0, 0, 0, 0
    for a in range(lo, hi, CHUNK * stride):
        m = np.arange(a, min(a + CHUNK * stride, hi), stride, dtype=np.int64)
        r = _recip_np(m)
        err = (r * m - (1 << 60)).astype(np.float64) / float(1 << 60)  # exact integer
        i, j = int(err.argmin()), int(err.argmax())
        if err[i] < worst_lo:
            worst_lo, at_lo = float(err[i]), int(m[i])
        if err[j] > worst_hi:
            worst_hi, at_hi = float(err[j]), int(m[j])
        n += m.size
    return {"inputs": n, "stride": stride, "min_rel": worst_lo, "max_rel": worst_hi,
            "min_at_m": at_lo, "max_at_m": at_hi}


def rsqrt_sweep(stride: int = 1) -> dict[str, Any]:
    """Relative error r * sqrt(m) / 2**45 - 1 over every m in [2**30, 2**32)."""
    lo, hi = 1 << 30, 1 << 32
    worst_lo, worst_hi, at_lo, at_hi, n = 0.0, 0.0, 0, 0, 0
    for a in range(lo, hi, CHUNK * stride):
        m = np.arange(a, min(a + CHUNK * stride, hi), stride, dtype=np.int64)
        r = _rsqrt_np(m)
        # (r/2**30)**2 * (m/2**30) - 1, then the square root's relative error
        sq = (r.astype(np.float64) / 2.0**30) ** 2 * (m.astype(np.float64) / 2.0**30)
        err = np.sqrt(sq) - 1.0
        i, j = int(err.argmin()), int(err.argmax())
        if err[i] < worst_lo:
            worst_lo, at_lo = float(err[i]), int(m[i])
        if err[j] > worst_hi:
            worst_hi, at_hi = float(err[j]), int(m[j])
        n += m.size
    return {"inputs": n, "stride": stride, "min_rel": worst_lo, "max_rel": worst_hi,
            "min_at_m": at_lo, "max_at_m": at_hi}


def wide_inputs(n: int = 4000, seed: int = 5) -> dict[str, Any]:
    """Relative error on random v of 32 to 48 bits (where the normalisation truncates),
    exact rational arithmetic."""
    r = random.Random(seed)
    out: dict[str, Any] = {}
    for name, fn, power in (("recip", fx.recip_q, 1), ("rsqrt", fx.rsqrt_q, 2)):
        lo_e, hi_e = 0.0, 0.0
        for _ in range(n):
            v = r.getrandbits(r.randint(32, 48)) | 1 << 31
            p = r.randint(0, 63)
            mant, e = fn(v, p)
            x = fx.value(mant, e) ** power * v / (2 ** p)  # (f(v) ** power) * v -> 1
            err = math.pow(float(x), 1.0 / power) - 1.0
            lo_e, hi_e = min(lo_e, err), max(hi_e, err)
        out[name] = {"inputs": n, "min_rel": lo_e, "max_rel": hi_e}
    return out


def silu_sweep() -> dict[str, Any]:
    """Absolute error in Q12 units of fx_silu against x*sigmoid(x), every input, by
    range of |x|; the rail: the output stops at 32767 / 4096."""
    x = np.arange(-(1 << 20), 1 << 20, dtype=np.int64)
    t = np.array(fx.sigmoid_table(), dtype=np.int64)
    xc = np.clip(x, -(16 << 12), (16 << 12) - 1)
    u = xc + (16 << 12)
    k, frac = u >> 9, u & 0x1FF
    sig = t[k] + (((t[k + 1] - t[k]) * frac + 256) >> 9)
    prod = x * sig
    half = 1 << 14
    y = np.where(prod >= 0, (prod + half) >> 15, -((-prod + half) >> 15))
    y = np.clip(y, -(1 << 15), (1 << 15) - 1)
    xf = x.astype(np.float64) / 4096.0
    exact = xf / (1.0 + np.exp(-xf))
    err = y.astype(np.float64) - exact * 4096.0  # Q12 units
    out: dict[str, Any] = {"inputs": int(x.size)}
    bands = {"|x| < 8": np.abs(xf) < 8.0,
             "-16 <= x < -8": (xf >= -16.0) & (xf < -8.0),
             "8 <= x < 16 (rail)": (xf >= 8.0) & (xf < 16.0),
             "x < -16": xf < -16.0, "x >= 16 (rail)": xf >= 16.0}
    for name, sel in bands.items():
        e = err[sel]
        out[name] = {"inputs": int(sel.sum()), "max_abs_lsb": float(np.abs(e).max()),
                     "max_abs": float(np.abs(e).max() / 4096.0),
                     "mean_abs_lsb": float(np.abs(e).mean())}
    rail = int(x[y == (1 << 15) - 1].min())
    out["rail_from_x"] = rail / 4096.0  # first input whose output is the clip value
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m agentsparse.harness.lib.model.fable5_fx_error",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("--stride", type=int, default=1, help="mantissa step (1: every one)")
    args = ap.parse_args(argv)
    res = {"recip": recip_sweep(args.stride), "rsqrt": rsqrt_sweep(args.stride),
           "wide": wide_inputs(), "silu": silu_sweep()}
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
