"""Golden model of ``rtl/asp_silu.sv``: SiLU ``x * sigmoid(x)`` over the whole 21-bit Q12
input range with an output as wide as the input, so nothing saturates. Ours, Apache-2.0.

The method is the vendored ``fx_silu``'s (fable5_llm; ``fable5_fx.py::silu_q``): a
256-segment piecewise-linear sigmoid over [-16, 16) in Q15, knots at ``-16 + k/8``, the
argument clamped into the table, the interpolation ``a + ((b - a) * frac + 256) >> 9``,
the product with ``x`` shifted down 15 bits rounding half away from zero. Two things
differ, both so that the output covers the gate inputs a Llama MLP produces (Llama-3.1-8B:
-28.0 to +23.4 at the MLP gate inputs over 8,239 tokens; ``fx_silu`` stops at +7.99976):

- the knots are not capped at 32767: ``sigmoid(16) * 2**15`` rounds to 32768, so the
  table reads exactly 1.0 at its top and ``silu(x) = x`` for ``x >= 16``, where the
  capped table gives ``x * 32767 / 32768`` (an error growing to 32 LSB at the input limit);
  a knot takes 17 unsigned bits;
- the output is 21 signed bits Q12 (``|silu(x)| <= |x|`` for ``x > 0`` and
  ``silu(x) >= -0.2785``), not 16 bits clipped at +8.

The gate product ``silu(g) * u`` stays outside the cell: ``u`` arrives in the linear
layer's own format (the epilogue's), which is the datapath's choice, not this cell's.

Formats: ``x`` Q12 in 21 signed bits (``|x| < 256``); ``y`` Q12 in 21 signed bits.
"""

from __future__ import annotations

from decimal import Decimal, localcontext
from functools import cache

X_BITS = 21  # input and output width (signed, Q12)
X_F = 12  # fraction bits of x and y
SIG_F = 15  # fraction bits of the sigmoid knots
KNOT_BITS = 17  # 0 .. 32768 unsigned
SEGMENTS = 256  # over [-16, 16): 1/8 each
FRAC_BITS = 9  # Q12 bits below the segment index (16 << 12 spans 2**17 = 256 * 2**9)
LATENCY = 5  # an input transfer at edge t -> out_valid after edge t + 4 (see the RTL)
X_MIN, X_MAX = -(1 << (X_BITS - 1)), (1 << (X_BITS - 1)) - 1


@cache
def knots() -> tuple[int, ...]:
    """257 Q15 knots ``round_half_up(2**15 * sigmoid(-16 + k/8))``, k = 0..256, exact to
    60 digits, not capped (the top ones are 32768)."""
    out = []
    with localcontext() as ctx:
        ctx.prec = 60
        for k in range(SEGMENTS + 1):
            x = Decimal(-16) + Decimal(k) / 8
            s = Decimal(1 << SIG_F) / (1 + (-x).exp())
            out.append(int(s.to_integral_value(rounding="ROUND_HALF_UP")))
    return tuple(out)


def table_words() -> list[int]:
    """The 256 words of the cell's ROM: segment k's knots, ``a = knot[k]`` in bits
    [16:0] and ``b = knot[k + 1]`` in [33:17] (one read gives both ends)."""
    t = knots()
    return [(t[k + 1] << KNOT_BITS) | t[k] for k in range(SEGMENTS)]


def table_literal() -> str:
    """The ROM contents as the SystemVerilog literal the RTL carries (``TABLE``), word k
    in bits [k*34 +: 34], eight words per line, highest word first."""
    w = 2 * KNOT_BITS
    words = table_words()
    hexd = -(-w // 4)
    lines = []
    for hi in range(SEGMENTS - 1, -1, -8):
        lines.append(", ".join(f"{w}'h{words[k]:0{hexd}x}" for k in range(hi, hi - 8, -1)))
    return "{\n" + ",\n".join(lines) + "\n}"


def check_x(x: int) -> None:
    if not X_MIN <= x <= X_MAX:
        raise ValueError(f"x = {x}: asp_silu takes {X_BITS} signed bits")


def segment(x: int) -> tuple[int, int]:
    """(segment index, 9-bit fraction) of ``x`` clamped to [-16, 16 - 2**-12]."""
    xc = max(-(16 << X_F), min(x, (16 << X_F) - 1))
    u = xc + (16 << X_F)  # [0, 2**17)
    return u >> FRAC_BITS, u & ((1 << FRAC_BITS) - 1)


def sigmoid_w(x: int) -> int:
    """sigmoid of Q12 ``x``, Q15 in [0, 32768]."""
    k, frac = segment(x)
    t = knots()
    a, b = t[k], t[k + 1]
    return a + (((b - a) * frac + (1 << (FRAC_BITS - 1))) >> FRAC_BITS)


def rshr(v: int, s: int) -> int:
    """Shift right by ``s`` > 0 rounding half away from zero."""
    half = 1 << (s - 1)
    return (v + half) >> s if v >= 0 else -((-v + half) >> s)


def silu_w(x: int) -> int:
    """silu of Q12 ``x`` (21 signed bits), Q12 in 21 signed bits (never saturates)."""
    check_x(x)
    y = rshr(x * sigmoid_w(x), SIG_F)
    assert X_MIN <= y <= X_MAX  # |y| <= |x| for x > 0, y >= -0.28 for x < 0
    return y


def silu_np(x):
    """:func:`silu_w` on a NumPy int64 array (the same integer steps, vectorised)."""
    import numpy as np

    t = np.array(knots(), dtype=np.int64)
    xc = np.clip(x, -(16 << X_F), (16 << X_F) - 1)
    u = xc + (16 << X_F)
    k, frac = u >> FRAC_BITS, u & ((1 << FRAC_BITS) - 1)
    a, b = t[k], t[k + 1]
    sig = a + (((b - a) * frac + (1 << (FRAC_BITS - 1))) >> FRAC_BITS)
    m = x * sig
    half = 1 << (SIG_F - 1)
    return np.where(m >= 0, (m + half) >> SIG_F, -((-m + half) >> SIG_F))


def error_bound(x):
    """The stated bound on ``|silu_w(x) - x sigmoid(x)|`` in Q12 LSB for a NumPy int64 array
    ``x``: 0.5 for the output rounding, plus inside the table ``|x| * 2**12`` times the
    segment's interpolation error ``max |sigmoid''| * h**2 / 8`` (h = 1/8, the maximum
    taken on the segment at 64 points and its ends, padded by 1 %) and one Q15 unit (half
    for the knots' rounding, half for the interpolation's); outside it ``|x| *
    sigmoid(-16) * 2**12`` (at most 0.0074)."""
    import numpy as np

    xf = x.astype(np.float64) / (1 << X_F)
    grid = -16 + np.arange(SEGMENTS)[:, None] / 8 + np.linspace(0, 1 / 8, 65)[None, :]
    sg = 1 / (1 + np.exp(-grid))
    d2 = np.abs(sg * (1 - sg) * (1 - 2 * sg)).max(axis=1) * 1.01
    k = (np.clip(x, -(16 << X_F), (16 << X_F) - 1) + (16 << X_F)) >> FRAC_BITS
    inside = np.abs(xf) * (1 << X_F) * (d2[k] / (8 * 64) + 1 / (1 << SIG_F))
    outside = np.abs(xf) * (1 << X_F) / (1 + np.exp(16.0))
    table = (xf >= -16) & (xf < 16)
    return 0.5 + np.where(table, inside, outside)


def error_sweep(lo: int = X_MIN, hi: int = X_MAX) -> dict[str, float]:
    """Error of :func:`silu_np` against ``x / (1 + exp(-x))`` (float64) for every input
    in [lo, hi], in Q12 LSB, overall and per range."""
    import numpy as np

    x = np.arange(lo, hi + 1, dtype=np.int64)
    y = silu_np(x)
    xf = x.astype(np.float64) / (1 << X_F)
    ref = xf / (1.0 + np.exp(-xf))
    err = (y.astype(np.float64) / (1 << X_F) - ref) * (1 << X_F)
    out: dict[str, float] = {"inputs": int(x.size), "max_abs_lsb": float(np.abs(err).max()),
                             "mean_abs_lsb": float(np.abs(err).mean())}
    for name, a, b in (("x<-16", -256, -16), ("-16<=x<-8", -16, -8), ("|x|<8", -8, 8),
                       ("8<=x<16", 8, 16), ("x>=16", 16, 256),
                       ("measured gate range -28..23.4", -28.0, 23.4)):
        sel = (xf >= a) & (xf < b) if name != "measured gate range -28..23.4" else \
            (xf >= a) & (xf <= b)
        if sel.any():
            out[f"max_abs_lsb {name}"] = float(np.abs(err[sel]).max())
    return out


if __name__ == "__main__":
    import json

    print(json.dumps(error_sweep(), indent=1))
