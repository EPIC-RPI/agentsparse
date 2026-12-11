"""The own functions and the worked examples (contract.md 1.3 and PROPOSED): the
emulator's implementation (`dk_fp`, `dk_emu`) against the stand-in's independent one
(`dk_standin`), on exhaustive 16-bit slices of the float32 patterns and on the
hand-checked examples."""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

import dk_emu as E
import dk_fp as F
import dk_standin as S

f32 = np.float32


def _slice(exp_bits: int) -> np.ndarray:
    """Every float32 with the given biased exponent and the top 16 mantissa bits varied
    (the low 7 bits set to a fixed odd pattern)."""
    m = (np.arange(1 << 16, dtype=np.uint32) << 7) | 0x55
    return ((np.uint32(exp_bits) << 23) | m).view(np.float32)


@pytest.mark.parametrize("eb", [127, 128, 1, 200])
def test_recip_two_implementations_agree_on_a_16_bit_slice(eb):
    x = _slice(eb)
    emu = F.recip(x)
    stand = np.array([S.recip(v) for v in x], dtype=np.float32)       # all 65,536
    assert emu.tobytes() == stand.tobytes()


@pytest.mark.parametrize("eb", [127, 128, 60, 200])
def test_rsqrt_two_implementations_agree_on_a_16_bit_slice(eb):
    x = _slice(eb)[::11]                  # every 11th: the stand-in's rationals are slow
    emu = F.rsqrt(x)
    stand = np.array([S.rsqrt(v) for v in x], dtype=np.float32)
    assert emu.tobytes() == stand.tobytes()


def test_rsqrt_is_correctly_rounded():
    rng = np.random.default_rng(3)
    for b in rng.integers(1 << 23, 0x7F000000, size=400, dtype=np.uint32):
        x = np.uint32(b).view(np.float32)
        r = F.rsqrt(x)
        xq = Fraction(float(x))
        lo = np.nextafter(r, f32(0))
        hi = np.nextafter(r, f32(np.inf))
        # r is the nearest: the exact 1/sqrt(x) lies between the two midpoints
        mlo = (Fraction(float(lo)) + Fraction(float(r))) / 2
        mhi = (Fraction(float(r)) + Fraction(float(hi))) / 2
        assert mlo * mlo * xq <= 1 <= mhi * mhi * xq


def test_powers_of_two_are_exact():
    for k in range(-60, 61):
        assert F.recip(f32(2.0 ** k)) == f32(2.0 ** -k)
        assert S.recip(f32(2.0 ** k)) == f32(2.0 ** -k)
    for k in range(-30, 31):
        assert F.rsqrt(f32(4.0 ** k)) == f32(2.0 ** -k)
        assert S.rsqrt(f32(4.0 ** k)) == f32(2.0 ** -k)


def test_i2f_two_implementations_agree():
    rng = np.random.default_rng(5)
    vals = [0, 1, -1, (1 << 24) + 1, (1 << 24) + 3, -(1 << 25) - 2, (1 << 47) + 12345,
            (1 << 52) - 1, -(1 << 50) - (1 << 26)]
    vals += [int(v) for v in rng.integers(-(1 << 52), 1 << 52, size=2000)]
    emu = F.i2f(np.array(vals, dtype=np.int64))
    stand = np.array([S.i2f(v) for v in vals], dtype=np.float32)
    assert emu.tobytes() == stand.tobytes()


def test_rne_two_implementations_agree_on_halves():
    v = np.array([k + 0.5 for k in range(-6, 6)] + [0.49999, 2.50001, -0.5, 7.0])
    assert [int(x) for x in F.rne(v)] == [S.rne(float(x)) for x in v]
    assert [S.rne(x) for x in (0.5, 1.5, 2.5, -0.5, -1.5, -2.5)] == [0, 2, 2, 0, -2, -2]


def test_exponent_table_by_integer_roots_equals_the_literal():
    assert tuple(S.exp2_table()) == F.EXP2


def test_constants_are_the_nearest_binary32():
    for q in (15, 127, 255, 64):
        assert f32(1.0 / q) == S.const(1, q)
    for hd in (16, 64):
        assert f32(math.log2(math.e) / math.sqrt(hd)) == S.kappa_const(hd)


def test_kappa_fixed_two_implementations_agree():
    k = S.StandIn.kappa_fixed
    rng = np.random.default_rng(7)
    for b in rng.integers(0x30000000, 0x3F800000, size=3000, dtype=np.uint32):
        x = np.uint32(b).view(np.float32)
        assert F.kappa_fixed(x) == k(None, x)
    q, kf = F.kappa_fixed(f32(0.75))
    assert (q, kf) == (49152, 16)


def test_sigmoid_table_digest_and_accuracy():
    assert F.sigmoid_sha256() == F.SIG_SHA256
    x = np.linspace(-20, 20, 200001).astype(np.float32)
    exact = 1.0 / (1.0 + np.exp(-x.astype(np.float64)))
    err = np.abs(F.sigmoid(x).astype(np.float64) - exact)
    assert err.max() < 1.5e-5            # P3's bound: linear interpolation at h = 2^-5
    assert F.sigmoid(f32(-16.0001)) == 0 and F.sigmoid(f32(16.0)) == 1


def test_worked_example_a_activation_quantiser():
    x = np.array([-1.0, 0.5, 3.0, 0.0], dtype=np.float32)
    v, z, s, inv = E.act_quant(x, 4)
    assert inv == f32(3.75) and z == 4
    assert list(F.rne(v) + z) == [0, 6, 15, 4]
    assert list(F.rne(v)) == [-4, 2, 11, 0]
    assert s == f32(4.0) * f32(1.0 / 15)
    assert float(s) == 0.266666680574417114


def test_worked_example_b_one_row():
    w = np.array([[3, -2, 7, -8]], dtype=np.int8)
    m = np.array([[40000, 50000]], dtype=np.uint16)
    acc = E.lin_acc(w, m, np.array([-4, 2, 11, 0]), group=2)
    assert int(acc[0]) == 3_210_000
    y = E.row_scale(acc, f32(0.25), np.array([20]))
    assert float(y[0]) == 0.765323638916015625


def test_worked_example_c_head_nibbles():
    w = np.int16(-100)
    hi, lo = int(w >> 4), int(w & 15)
    assert (hi, lo) == (-7, 12) and 16 * hi + lo == -100
    assert 16 * (hi * 3) + lo * 3 == -300


def test_shifted_value_is_not_the_kernels_rounding():
    """Why the activation taps hold ``code - z`` (the kernel study's question log, F4, R1): half to even of
    ``v + z`` and ``rne(v) + z`` differ at an exact half when z is odd."""
    v, zp = 2.5, 1
    assert int(np.rint(v + zp)) == 4 and int(np.rint(v)) + zp == 3


def test_scale_format_takes_the_largest_exponent():
    m, e = E.scale_format(np.array([0.04, 0.01]))
    assert m.max() <= 65535 and np.rint(0.04 * 2.0 ** (e + 1)) > 65535
