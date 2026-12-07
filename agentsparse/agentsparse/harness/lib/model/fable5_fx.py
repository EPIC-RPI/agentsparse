"""Golden models of the three vendored fable5_llm arithmetic cells (``third_party/
fable5_llm/rtl/fx_rsqrt.sv``, ``fx_recip.sv``, ``fx_silu.sv``), written here from the
arithmetic definition of each cell (upstream ``ref/fixedpoint.py``: seed table, Newton
steps, piecewise-linear table), not from their RTL. Ours, Apache-2.0.

Formats (value of an integer ``x`` with ``f`` fraction bits is ``x * 2**-f``):

- **rsqrt** ``rsqrt_q(v, p)``: input ``v * 2**-p`` (``v`` 1 .. 2**48 - 1, ``p`` 0 .. 63);
  output ``(r, e)`` with ``1 / sqrt(v * 2**-p) ~= r * 2**-30 * 2**e``, ``r`` in
  (2**29, 2**30] (Q30 in (0.5, 1]), ``e`` a small signed integer (8 bits in the cell).
  Normalise ``v`` to ``m`` in [1, 4) (Q30) with an even exponent, a 512-entry Q15 seed
  indexed by the leading mantissa bits, two Newton steps ``r <- r * (3 - m r^2) / 2``
  with floor shifts.
- **recip** ``recip_q(v, p)``: input as for rsqrt; ``1 / (v * 2**-p) ~= r * 2**-30 * 2**e``;
  ``m`` in [1, 2) (Q30), a 256-entry Q15 seed, two Newton steps ``r <- r * (2 - m r)``.
  Normalising a ``v`` wider than 31 bits drops its low bits (floor).
- **silu** ``silu_q(x)``: ``x`` Q12 in 21 signed bits (|x| < 256); ``sigmoid`` a 256-segment
  piecewise-linear Q15 table over [-16, 16) (ends saturated: the clamp holds the argument
  in [-16, 16 - 2**-12]); ``silu = x * sigmoid(x)`` rounded half away from zero to Q12 and
  clipped to 16 signed bits, so the output saturates at 32767 / 4096 (just under +8.0).

The seed and sigmoid tables are computed here with exact rational / high-precision
arithmetic (:func:`rsqrt_table`, :func:`recip_table`, :func:`sigmoid_table`) and checked
against the vendored ROM files, read as data (:func:`read_rom`).
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import cache
from pathlib import Path

ROM_DIR = Path(__file__).resolve().parents[1] / "third_party" / "fable5_llm" / "rtl" / "roms"
ROM_FILES = {"fx_rsqrt": "rsqrt_rom.hex", "fx_recip": "recip_rom.hex",
             "fx_silu": "sigmoid_pair_rom.hex"}

V_BITS = 48          # width of the serial cells' v input
P_MAX = 63           # p_in is 6 bits
X_BITS = 21          # fx_silu input width (Q12)
Q = 30               # output mantissa fraction bits of rsqrt and recip
SEED_F = 15          # seed table fraction bits
SIG_F = 15           # sigmoid table fraction bits
X_F = 12             # silu input and output fraction bits


def rom_file(cell: str) -> Path:
    """Absolute path of the vendored ROM file ``cell`` reads (its ``ROM_FILE``)."""
    return ROM_DIR / ROM_FILES[cell]


def read_rom(cell: str) -> list[int]:
    """Words of the vendored ROM file of ``cell`` (one hex word per line)."""
    return [int(w, 16) for w in rom_file(cell).read_text().split()]


def _round_half_up(q: Fraction) -> int:
    return math.floor(q + Fraction(1, 2))


def _round_rsqrt(scale: int, mant: Fraction) -> int:
    """round(scale / sqrt(mant)) exactly: the integer n nearest to it, from integer square
    roots of the squared comparison (no float)."""
    target = Fraction(scale * scale) / mant  # (scale / sqrt(mant))**2
    n = math.isqrt(math.floor(target))
    while Fraction(n + 1) ** 2 <= target:
        n += 1
    # n <= scale/sqrt(mant) < n + 1: compare with n + 1/2
    return n + 1 if Fraction(2 * n + 1, 2) ** 2 <= target else n


@cache
def rsqrt_table() -> tuple[int, ...]:
    """512 Q15 seeds: 1/sqrt at the midpoint of 256 segments of [1, 2) (entries 0..255)
    and 256 segments of [2, 4) (entries 256..511)."""
    lo = [Fraction(1) + Fraction(2 * i + 1, 512) for i in range(256)]
    hi = [Fraction(2) + Fraction(2 * i + 1, 256) for i in range(256)]
    return tuple(_round_rsqrt(1 << SEED_F, m) for m in lo + hi)


@cache
def recip_table() -> tuple[int, ...]:
    """256 Q15 seeds: 1/m at the midpoint of 256 segments of [1, 2)."""
    return tuple(_round_half_up(Fraction(1 << SEED_F) / (1 + Fraction(2 * i + 1, 512)))
                 for i in range(256))


@cache
def sigmoid_table() -> tuple[int, ...]:
    """257 Q15 knots of the sigmoid at x = -16 + k/8, k = 0..256, saturated at 32767 (so a
    gate value fits 16 signed bits)."""
    out = []
    with localcontext() as ctx:
        ctx.prec = 60
        for k in range(257):
            x = Decimal(-16) + Decimal(k) / 8
            s = Decimal(1 << SIG_F) / (1 + (-x).exp())
            n = int(s.to_integral_value(rounding="ROUND_HALF_UP"))
            out.append(min(n, (1 << SIG_F) - 1))
    return tuple(out)


def sigmoid_pairs() -> list[int]:
    """The 256 words of the pair-packed sigmoid ROM: knot k in bits [15:0], knot k+1 in
    [31:16] (one read gives both ends of segment k)."""
    t = sigmoid_table()
    return [(t[k + 1] << 16) | t[k] for k in range(256)]


def _check_v(v: int, p: int) -> None:
    if not 0 < v < (1 << V_BITS):
        raise ValueError(f"v = {v}: the cells take 1 <= v < 2**{V_BITS} (v = 0 has no "
                         "result; the cell does not guard it)")
    if not 0 <= p <= P_MAX:
        raise ValueError(f"p = {p}: 0 <= p <= {P_MAX}")


def rsqrt_q(v: int, p: int) -> tuple[int, int]:
    """(r, e): 1/sqrt(v * 2**-p) ~= r * 2**-30 * 2**e."""
    _check_v(v, p)
    # v = m * 2**s with m in [2**30, 2**32) and s - p even, so the square root of
    # 2**(s - p + 30) is a whole power of two
    s = v.bit_length() - 32
    if (s - p) & 1:
        s += 1
    m = v >> s if s >= 0 else v << -s
    big = m >= 1 << 31  # m in [2, 4)
    idx = 256 + ((m >> 23) & 0xFF) if big else (m >> 22) & 0xFF
    r = rsqrt_table()[idx] << (Q - SEED_F)
    for _ in range(2):
        r2 = (r * r) >> Q
        mr2 = (m * r2) >> Q
        r = (r * ((3 << Q) - mr2)) >> (Q + 1)
    exp2 = s - p + Q  # v * 2**-p = (m * 2**-30) * 2**exp2, exp2 even
    return r, -(exp2 // 2)


def recip_q(v: int, p: int) -> tuple[int, int]:
    """(r, e): 1/(v * 2**-p) ~= r * 2**-30 * 2**e."""
    _check_v(v, p)
    s = v.bit_length() - 31
    m = v >> s if s >= 0 else v << -s  # [2**30, 2**31): [1, 2) in Q30
    r = recip_table()[(m >> 22) & 0xFF] << (Q - SEED_F)
    for _ in range(2):
        mr = (m * r) >> Q
        r = (r * ((2 << Q) - mr)) >> Q
    return r, -(s + Q - p)


def rshr(v: int, s: int) -> int:
    """Shift right by ``s`` >= 0 rounding half away from zero."""
    if s == 0:
        return v
    half = 1 << (s - 1)
    return (v + half) >> s if v >= 0 else -((-v + half) >> s)


def sigmoid_q(x: int) -> int:
    """sigmoid of Q12 ``x``, Q15 in [0, 32767]: the table segment of the clamped argument,
    interpolated with a floor shift (round constant 256 of 512)."""
    xc = max(-(16 << X_F), min(x, (16 << X_F) - 1))
    u = xc + (16 << X_F)  # [0, 2**17)
    k, frac = u >> 9, u & 0x1FF
    t = sigmoid_table()
    a, b = t[k], t[k + 1]
    return a + (((b - a) * frac + 256) >> 9)


def silu_q(x: int) -> int:
    """silu of Q12 ``x`` (21 signed bits), Q12 clipped to 16 signed bits."""
    if not -(1 << (X_BITS - 1)) <= x < 1 << (X_BITS - 1):
        raise ValueError(f"x = {x}: fx_silu takes {X_BITS} signed bits")
    y = rshr(x * sigmoid_q(x), SIG_F)
    return max(-(1 << 15), min(y, (1 << 15) - 1))


def value(r: int, e: int) -> Fraction:
    """The exact value r * 2**-30 * 2**e of a (mantissa, exponent) result."""
    k = e - Q
    return Fraction(r) * (Fraction(2) ** k)


SILU_LATENCY = 7  # fx_silu: in_valid at an edge, out_valid seven edges later
