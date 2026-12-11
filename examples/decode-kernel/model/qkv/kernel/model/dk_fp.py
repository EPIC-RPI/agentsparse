"""Float32 helpers and the own functions of the decode kernel, as the emulator computes
them (NumPy, vectorised). Their definitions are contract.md's PROPOSED section (R1); the
stand-in kernel (`model/dk_standin.py`) implements the same definitions a second time,
by integer operations on the bit patterns, and `model/test_dk_funcs.py` checks the two
agree.

- every float result is flushed to a signed zero when subnormal (:func:`ftz`);
- ``recip(x)``: the binary32 value nearest to ``1/x`` (ties to even), i.e. IEEE
  division ``1.0f / x`` (correctly rounded by IEEE 754), flushed;
- ``rsqrt(x)``: the binary32 value nearest to ``1/sqrt(x)`` (ties to even), computed here
  exactly with integers (`math.isqrt`);
- ``sigmoid(x)``: a piecewise-linear table, 1,024 segments of width 2^-5 on [-16, 16),
  table values the binary32 nearest to the exact sigmoid at the breakpoints
  (:func:`sigmoid_table`, digest in the contract), interpolated in a declared order;
  exactly 0 below -16 and 1 from 16;
- ``i2f(n)``: an integer converted to binary32 by round to nearest, ties to even;
- ``rne(v)``: round half to even of a value to an integer;
- ``kappa_fixed`` and the 64-entry exponent table of the dense attention.
"""

from __future__ import annotations

import hashlib
import math
from decimal import Decimal, getcontext
from fractions import Fraction

import numpy as np

f32 = np.float32
TINY = f32(2.0 ** -126)

#: dense attention: EXP2[i] = the integer nearest 2^16 * 2^(-i/64) (contract PROPOSED P5)
EXP2 = (65536, 64830, 64132, 63441, 62757, 62081, 61413, 60751, 60097, 59449, 58809,
        58176, 57549, 56929, 56316, 55709, 55109, 54515, 53928, 53347, 52773, 52204,
        51642, 51085, 50535, 49991, 49452, 48920, 48393, 47871, 47356, 46846, 46341,
        45842, 45348, 44859, 44376, 43898, 43425, 42958, 42495, 42037, 41584, 41136,
        40693, 40255, 39821, 39392, 38968, 38548, 38133, 37722, 37316, 36914, 36516,
        36123, 35734, 35349, 34968, 34591, 34219, 33850, 33486, 33125)
EXP2_FRAC = 6          # table index bits
EXP2_ONE = 16          # EXP2[0] = 2^16: weights are 2^-16 units
EXP2_CUT = 17          # an integer part of 17 or more gives weight 0

#: sigmoid table (P3): breakpoints x_i = SIG_LO + i * 2^-SIG_SHIFT, i = 0 .. SIG_N
SIG_LO, SIG_HI, SIG_SHIFT = -16, 16, 5
SIG_N = (SIG_HI - SIG_LO) << SIG_SHIFT     # 1,024 segments
#: sha256 of the table's 1,025 binary32 words, little-endian (contract PROPOSED P3)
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


def kappa_fixed(kappa: np.float32) -> tuple[int, int]:
    """``(kappa_q, kf)`` with ``kappa ~ kappa_q * 2^-kf``, ``kappa_q`` in [2^15, 2^16):
    the 24-bit significand rounded to 16 bits, **half up** (P5, C21 as revised K1: the
    attention unit's ``spa_core.kappa_fixed``, ``floor(kappa 2^kf + 1/2)``)."""
    b = int(np.asarray(kappa, dtype=np.float32).view(np.uint32))
    eb = b >> 23
    if b >> 31 or eb == 0 or eb == 255:
        raise FloatingPointError("kappa must be a positive normal float")
    m = (1 << 23) | (b & 0x7FFFFF)
    q, rem = m >> 8, m & 0xFF
    if rem >= 128:
        q += 1
    kf = 142 - eb
    if q == 1 << 16:
        q, kf = 1 << 15, kf - 1
    if not 0 <= kf <= 127:
        raise OverflowError(f"kappa_fixed: shift {kf} outside 0..127")
    return q, kf


def exp2_weights(d: np.ndarray, kf: int) -> np.ndarray:
    """Weights ``2^16 * 2^(-d * 2^-kf)`` of non-negative integer logit gaps ``d`` (P5):
    integer part ``d >> kf`` shifts, the top 6 fraction bits index EXP2."""
    d = np.asarray(d, dtype=np.int64)
    ip = d >> kf
    fp = d & ((1 << kf) - 1)
    idx = fp >> (kf - EXP2_FRAC) if kf >= EXP2_FRAC else fp << (EXP2_FRAC - kf)
    tab = np.asarray(EXP2, dtype=np.int64)
    return np.where(ip < EXP2_CUT, tab[idx] >> np.minimum(ip, 62), 0)


__all__ = ["EXP2", "NonFinite", "exp2_weights", "ftz", "i2f", "kappa_fixed", "nearest_f32",
           "recip", "rne", "rsqrt", "sigmoid", "sigmoid_sha256", "sigmoid_table"]
