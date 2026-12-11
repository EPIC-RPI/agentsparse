"""Verbatim copies of the decode-kernel study's float helpers and own functions
(``model/dk_fp.py`` at ``SOURCE_COMMIT``): the golden arithmetic of this study's tasks.

The framework has no mechanism for a golden function of another study (a framework limitation noted by the study, as in
``lin4`` F2), so the definitions below are copied unchanged; ``model/test_dk_vendor.py``
fails when one differs from the kernel study's committed source, when the recorded digest
does not match the file at the commit, or when the copies disagree with the kernel's own
functions on seeded inputs. Do not edit: re-vendor (and update the digests) instead.
"""

from __future__ import annotations

import hashlib
import math
from decimal import Decimal, getcontext
from fractions import Fraction

import numpy as np

SOURCE_STUDY = "decode-kernel"
SOURCE_COMMIT = "ba32df0c223830dfe2dd3464e68e73666f749172"
SOURCE_FILE = "model/dk_fp.py"
SOURCE_SHA256 = "2417d7d96f9d677c70301acf212bf5ba8a02120b49fcc69b8cace9cfb8c70911"
COPIED = ['f32', 'TINY', 'SIG_LO,SIG_HI,SIG_SHIFT', 'SIG_N', 'SIG_SHA256', 'NonFinite', 'ftz', 'rne', 'recip', '_rsqrt_scalar', 'rsqrt', 'i2f', 'nearest_f32', '_SIG', 'sigmoid_table', 'sigmoid_sha256', 'sigmoid']

f32 = np.float32


TINY = f32(2.0 ** -126)


SIG_LO, SIG_HI, SIG_SHIFT = -16, 16, 5


SIG_N = (SIG_HI - SIG_LO) << SIG_SHIFT


SIG_SHA256 = "3c1224e23cffa407c6c1ce4c72c7e12eace13384dd0639dd0b0b73487801f873"


class NonFinite(FloatingPointError):
    """A float result that is infinite or NaN: status 3 at the stage that made it
    (contract 6.2, "never propagated silently")."""


def ftz(a):
    """Subnormal results flushed to a zero of the same sign (dtype kept); a non-finite
    result raises :class:`NonFinite` (status 3). Every float op's result passes here."""
    a = np.asarray(a)
    if a.dtype.kind == "f" and not np.all(np.isfinite(a)):
        raise NonFinite("a non-finite float result (status 3)")
    if a.dtype == np.float32:
        return np.where(np.abs(a) < TINY, a * f32(0), a).astype(np.float32)
    return a


def rne(v) -> np.ndarray:
    """Round half to even to int64 (``np.rint`` is round half to even)."""
    return np.rint(np.asarray(v, dtype=np.float64)).astype(np.int64)


def recip(x):
    """``1/x`` correctly rounded to binary32 (IEEE division), flushed."""
    x = np.asarray(x, dtype=np.float32)
    if np.any(~np.isfinite(x)) or np.any(x == 0):
        raise NonFinite("recip of zero or a non-finite value (status 3)")
    return ftz(np.divide(f32(1), x, dtype=np.float32))


def _rsqrt_scalar(x: float) -> np.float32:
    b = int(np.asarray(x, dtype=np.float32).view(np.uint32))
    if b >> 31 or (b >> 23) == 0 or (b >> 23) == 255:
        raise NonFinite("rsqrt of a non-positive, subnormal or non-finite value (status 3)")
    n, k = (1 << 23) | (b & 0x7FFFFF), (b >> 23) - 150      # x = n * 2^k
    if k & 1:
        n, k = n << 1, k - 1
    s = 40                                                  # q = floor(2^s / sqrt(n))
    q = math.isqrt((1 << (2 * s)) // n)
    shift = q.bit_length() - 24
    q24 = q >> shift
    # round to nearest: compare the exact value with the midpoint (q24 + 1/2) 2^shift
    lhs, rhs = 4 << (2 * s), (2 * q24 + 1) ** 2 * (1 << (2 * shift)) * n
    if lhs > rhs or (lhs == rhs and q24 & 1):
        q24 += 1
    # value = q24 * 2^(shift - s) * 2^(-k/2)
    return ftz(np.float32(math.ldexp(q24, shift - s - k // 2)))[()]


def rsqrt(x):
    """``1/sqrt(x)`` correctly rounded to binary32 (exact integer method), flushed."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 0:
        return _rsqrt_scalar(float(x))
    return np.array([_rsqrt_scalar(float(v)) for v in x.reshape(-1)],
                    dtype=np.float32).reshape(x.shape)


def i2f(n) -> np.ndarray:
    """Integers to binary32, round to nearest even (exact through float64 below 2^53)."""
    n = np.asarray(n, dtype=np.int64)
    if np.any(np.abs(n) >= (1 << 53)):
        raise OverflowError("i2f: magnitude 2^53 or more")
    return n.astype(np.float64).astype(np.float32)


def nearest_f32(q: Fraction) -> int:
    """Bits of the binary32 nearest to the positive rational ``q`` (ties to even); normal
    results only."""
    e = q.numerator.bit_length() - q.denominator.bit_length()
    if Fraction(2) ** e > q:
        e -= 1
    # q in [2^e, 2^(e+1)): mantissa m = q * 2^(23 - e) rounded
    scaled = q * Fraction(2) ** (23 - e)
    m, rem = divmod(scaled.numerator, scaled.denominator)
    twice = 2 * rem
    if twice > scaled.denominator or (twice == scaled.denominator and m & 1):
        m += 1
    if m == 1 << 24:
        m, e = 1 << 23, e + 1
    if not -126 <= e <= 127:
        raise OverflowError("nearest_f32: outside the normal range")
    return ((e + 127) << 23) | (m & 0x7FFFFF)


_SIG: np.ndarray | None = None


def sigmoid_table() -> np.ndarray:
    """The 1,025 table values: binary32 nearest to 1 / (1 + exp(-x_i)), x_i = -16 + i/32,
    computed with 60 significant decimal digits and rounded once (P3)."""
    global _SIG
    if _SIG is None:
        getcontext().prec = 60
        bits = []
        for i in range(SIG_N + 1):
            x = Decimal(SIG_LO) + Decimal(i) / Decimal(1 << SIG_SHIFT)
            s = Decimal(1) / (Decimal(1) + (-x).exp())
            bits.append(nearest_f32(Fraction(s)))
        _SIG = np.array(bits, dtype=np.uint32).view(np.float32)
    return _SIG


def sigmoid_sha256() -> str:
    return hashlib.sha256(sigmoid_table().astype("<f4").tobytes()).hexdigest()


def sigmoid(x):
    """The table sigmoid (P3): for -16 <= x < 16, ``u = (x + 16) * 32``, ``i = floor(u)``,
    ``t = u - i``, ``y = y_i + t * (y_{i+1} - y_i)``, each a rounded binary32 op;
    0 below -16, 1 from 16."""
    x = np.asarray(x)
    if np.any(np.isnan(x)):
        raise NonFinite("sigmoid of NaN (status 3)")
    tab = sigmoid_table()
    dt = np.dtype(np.float64 if x.dtype == np.float64 else np.float32)  # f64: a control
    xs = x.astype(dt)
    inside = (xs >= SIG_LO) & (xs < SIG_HI)
    xc = np.where(inside, xs, dt.type(0))
    u = ftz((xc + dt.type(-SIG_LO)) * dt.type(1 << SIG_SHIFT))
    i = np.minimum(np.floor(u).astype(np.int64), SIG_N - 1)
    t = ftz(u - i.astype(dt))
    y0, y1 = tab[i].astype(dt), tab[i + 1].astype(dt)
    y = ftz(y0 + ftz(t * ftz(y1 - y0)))
    return np.where(inside, y, np.where(xs < SIG_LO, dt.type(0), dt.type(1))).astype(dt)
