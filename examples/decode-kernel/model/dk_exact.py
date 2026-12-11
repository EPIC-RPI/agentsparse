"""A third reading of the contract's float ops, in exact rational arithmetic, for the
worked examples of contract PROPOSED P9 (a test helper; it imports nothing of
`dk_emu`, `dk_fp` or `dk_standin`).

Every binary32 operation is the exact rational result rounded once to the nearest
binary32 with IEEE gradual underflow (ties to even, on the subnormal grid below 2^-126),
then a subnormal result flushed to zero (6.1, the rule 5.1 keeps; a review: R1 to A2
rounded with an unbounded exponent first, the rule 5.1 rejected). Values are
:class:`fractions.Fraction`; :func:`bits` gives a value's binary32 pattern.
"""

from __future__ import annotations

import math
import struct
from decimal import Decimal, getcontext
from fractions import Fraction as Q

MIN_NORMAL = Q(1, 2 ** 126)


class NZ(Q):
    """Negative zero (a Fraction equal to 0 that remembers its sign)."""


def signbit(v: Q) -> bool:
    return isinstance(v, NZ) or v < 0


def zero(neg: bool) -> Q:
    return NZ(0) if neg else Q(0)


def r32(q: Q) -> Q:
    """``q`` rounded to the nearest binary32 (ties to even), subnormal results to a zero
    of the result's sign; an exact zero keeps its sign (:class:`NZ`)."""
    if q == 0:
        return zero(isinstance(q, NZ))
    sign, a = (-1 if q < 0 else 1), abs(Q(q))
    e = a.numerator.bit_length() - a.denominator.bit_length()
    while Q(2) ** e > a:
        e -= 1
    while Q(2) ** (e + 1) <= a:
        e += 1
    e = max(e, -126)                       # below 2^-126: the subnormal grid 2^-149
    t = a / Q(2) ** (e - 23)
    n, rem = divmod(t.numerator, t.denominator)
    if 2 * rem > t.denominator or (2 * rem == t.denominator and n % 2):
        n += 1
    v = Q(n) * Q(2) ** (e - 23)
    if v >= Q(2) ** 128:
        raise OverflowError("not finite")
    return zero(sign < 0) if v < MIN_NORMAL else sign * v


def f(x) -> Q:
    """A binary32 literal (given as float or str) as an exact value."""
    if isinstance(x, float) and x == 0 and math.copysign(1.0, x) < 0:
        return NZ(0)
    return r32(Q(x))


def bits(v: Q) -> str:
    x = -0.0 if isinstance(v, NZ) else float(v)
    return "0x%08x" % struct.unpack("<I", struct.pack("<f", x))[0]


def mul(a: Q, b: Q) -> Q:
    p = Q(a) * Q(b)
    return zero(signbit(a) != signbit(b)) if p == 0 else r32(p)


def add(a: Q, b: Q) -> Q:
    """IEEE addition with round to nearest: x + (-x) = +0; -0 + -0 = -0."""
    s = Q(a) + Q(b)
    if s == 0:
        return zero(a == 0 and b == 0 and signbit(a) and signbit(b))
    return r32(s)


def neg(a: Q) -> Q:
    return zero(not signbit(a)) if a == 0 else -Q(a)


def sub(a: Q, b: Q) -> Q:
    return add(a, neg(b))


def recip(a: Q) -> Q:
    return r32(1 / Q(a))


def rne(q: Q) -> int:
    n = math.floor(q)
    d = q - n
    return n + 1 if d > Q(1, 2) or (d == Q(1, 2) and n % 2) else n


def i2f(n: int) -> Q:
    return r32(Q(n))


# .. ops ...............................................................................

def rope(x: list[Q], cos: list[Q], sin: list[Q]) -> list[Q]:
    h = len(x) // 2
    out = list(x)
    for c in range(h):
        lo, hi = x[c], x[c + h]
        out[c] = sub(mul(lo, cos[c]), mul(hi, sin[c]))
        out[c + h] = add(mul(lo, sin[c]), mul(hi, cos[c]))
    return out


def sym(x: list[Q]) -> tuple[list[Q], Q]:
    """Values in code units and the scale (``sym_quant``: 127 * recip(max |x|))."""
    a = max(abs(v) for v in x)
    if a == 0:
        return [Q(0)] * len(x), Q(1)
    kq = mul(Q(127), recip(a))
    return [mul(v, kq) for v in x], mul(a, r32(Q(1, 127)))


def q_quant(q: list[list[Q]], s_k: list[Q], kappa_c: Q) -> tuple[list[list[Q]], Q]:
    qp = [[mul(v, s_k[c]) for c, v in enumerate(row)] for row in q]
    flat, s_q = sym([v for row in qp for v in row])
    hd = len(s_k)
    return [flat[i:i + hd] for i in range(0, len(flat), hd)], mul(s_q, kappa_c)


def v_quant(v: list[Q], inv_sigma: Q) -> tuple[list[Q], Q]:
    vals, s_v = sym(v)
    return vals, mul(s_v, inv_sigma)


def kappa_fixed(kappa: Q) -> tuple[int, int]:
    """``kappa_q`` in [2^15, 2^16) and ``kf`` with ``kappa_q = rne(kappa * 2^kf)``."""
    kf = 0
    while kappa * Q(2) ** kf < 2 ** 15:
        kf += 1
    while kappa * Q(2) ** kf >= 2 ** 16:
        kf -= 1
    q = math.floor(kappa * Q(2) ** kf + Q(1, 2))          # half up (C21, K1)
    if q == 2 ** 16:
        q, kf = 2 ** 15, kf - 1
    return q, kf


def exp2_entry(i: int) -> int:
    getcontext().prec = 60
    v = Decimal(2) ** 16 * (-(Decimal(i) / 64) * Decimal(2).ln()).exp()
    return rne(Q(v))


def attend(qc: list[int], kappa: Q, words: list[list[int]], hd: int
           ) -> tuple[list[int], int]:
    kq, kf = kappa_fixed(kappa)
    xs = [sum(qc[c] * w[1 + c] for c in range(hd)) * kq for w in words]
    m = max(xs)
    acc, den = [0] * hd, 0
    for x, w in zip(xs, words, strict=True):
        d = m - x
        frac = d - ((d >> kf) << kf)
        idx = frac >> (kf - 6) if kf >= 6 else frac << (6 - kf)
        wt = exp2_entry(idx) >> (d >> kf) if (d >> kf) < 17 else 0
        den += wt
        for c in range(hd):
            acc[c] += wt * w[0] * w[1 + hd + c]
    return acc, den


def attn_norm(acc: list[int], den: int, sigma: Q) -> list[Q]:
    t = mul(sigma, recip(i2f(den)))
    return [mul(i2f(a), t) for a in acc]


def sig_entry(i: int) -> Q:
    getcontext().prec = 60
    x = Decimal(-16) + Decimal(i) / 32
    return r32(Q(Decimal(1) / (Decimal(1) + (-x).exp())))


def sigmoid(x: Q) -> Q:
    if x < -16:
        return Q(0)
    if x >= 16:
        return Q(1)
    u = mul(add(x, Q(16)), Q(32))
    i = min(math.floor(u), 1023)
    t = sub(u, Q(i))
    y0, y1 = sig_entry(i), sig_entry(i + 1)
    return add(y0, mul(t, sub(y1, y0)))


def swiglu(g: list[Q], u: list[Q]) -> list[Q]:
    return [mul(mul(a, sigmoid(a)), b) for a, b in zip(g, u, strict=True)]


def had(x: list[Q]) -> list[Q]:
    """Contract 6.1 ``had`` (A2): butterfly stages ``step = 1, 2, .., n / 2``, each ``(a +
    b, a - b)`` rounded; then each element times ``r32(1 / (2^(k // 2) s))``, ``s`` the
    binary32 ``sqrt 2`` for odd ``k = log2 n``, else 1."""
    x, n = list(x), len(x)
    step, k = 1, 0
    while step < n:
        for i in range(0, n, 2 * step):
            for j in range(i, i + step):
                a, b = x[j], x[j + step]
                x[j], x[j + step] = add(a, b), sub(a, b)
        step, k = 2 * step, k + 1
    s = f(math.sqrt(2.0)) if k % 2 else Q(1)
    inv = r32(Q(1) / r32(Q(2 ** (k // 2)) * s))
    return [mul(v, inv) for v in x]


def sum_sq(x: list[Q]) -> Q:
    p = [Q(0)] * 16
    for i in range(16):
        for c in range(i, len(x), 16):
            p[i] = add(p[i], mul(x[c], x[c]))

    def tree(v: list[Q]) -> Q:
        if len(v) == 1:
            return v[0]
        h = len(v) // 2
        return add(tree(v[:h]), tree(v[h:]))

    return tree(p)


__all__ = ["NZ", "add", "attend", "attn_norm", "bits", "f", "had", "i2f", "kappa_fixed", "mul",
           "q_quant", "r32", "recip", "rne", "rope", "sigmoid", "sub", "sum_sq", "swiglu",
           "sym", "v_quant"]
