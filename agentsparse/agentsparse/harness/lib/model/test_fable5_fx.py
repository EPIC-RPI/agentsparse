import random

import numpy as np
import pytest

from agentsparse.harness.lib.model import fable5_fx as fx
from agentsparse.harness.lib.model import fable5_fx_error as fe


def test_tables_computed_here_equal_the_vendored_roms():
    # the seeds and knots from their definition (exact arithmetic) against the ROM files
    # the cells read ($readmemh), word for word
    assert list(fx.rsqrt_table()) == fx.read_rom("fx_rsqrt")
    assert list(fx.recip_table()) == fx.read_rom("fx_recip")
    assert fx.sigmoid_pairs() == fx.read_rom("fx_silu")
    t = fx.sigmoid_table()
    # monotone: the cell computes b - a unsigned
    assert all(b >= a for a, b in zip(t, t[1:], strict=False))


def test_hand_checked_points():
    # 1/sqrt(1) and 1/1: m = 1 exactly; the Newton steps land one unit low
    assert fx.rsqrt_q(1, 0) == ((1 << 30) - 1, 0)
    assert fx.recip_q(1, 0) == ((1 << 30) - 1, 0)
    # 1/sqrt(4096 * 2**-12) = 1; 1/(3) = 0.333.. = r * 2**-30 * 2**-1
    assert fx.rsqrt_q(4096, 12) == ((1 << 30) - 1, 0)
    r, e = fx.recip_q(3, 0)
    assert e == -1 and abs(r / 2**30 * 2**e - 1 / 3) < 1e-9
    # silu(0) = 0; silu(1.0) = 0.7311 * 4096 = 2994.6 -> 2995 or its PWL neighbour
    assert fx.silu_q(0) == 0
    assert abs(fx.silu_q(4096) - 2994.6) <= 1.5
    assert fx.silu_q((1 << 20) - 1) == 32767 and fx.silu_q(-(1 << 20)) == 0


def test_out_of_domain_is_refused():
    for bad in ((0, 0), (1 << 48, 0), (1, 64), (1, -1)):
        with pytest.raises(ValueError):
            fx.rsqrt_q(*bad)
        with pytest.raises(ValueError):
            fx.recip_q(*bad)
    with pytest.raises(ValueError):
        fx.silu_q(1 << 20)


def test_vectorised_sweep_models_equal_the_scalar_golden():
    r = random.Random(3)
    ms = [r.randrange(1 << 30, 1 << 31) for _ in range(500)] + [1 << 30, (1 << 31) - 1]
    got = fe._recip_np(np.array(ms, dtype=np.int64)).tolist()
    assert got == [fx.recip_q(m, 0)[0] for m in ms]
    ms = [r.randrange(1 << 30, 1 << 32) for _ in range(500)] + [1 << 30, (1 << 32) - 1]
    got = fe._rsqrt_np(np.array(ms, dtype=np.int64)).tolist()
    # p = 0: a v of 31 or 32 bits normalises to itself (s = 0 in both cases)
    want = [fx.rsqrt_q(m, 0)[0] for m in ms]
    assert got == want


def test_error_bounds_on_a_strided_sweep():
    # the full sweep (stride 1, catalogue notes) gives the same bounds; this is 1/4096 of it
    rec = fe.recip_sweep(4096)
    rsq = fe.rsqrt_sweep(4096)
    assert rec["min_rel"] > -2.0e-9 and rec["max_rel"] < 1.0e-9
    assert rsq["min_rel"] > -2.0e-9 and rsq["max_rel"] < 2.5e-9
    wide = fe.wide_inputs(300)
    assert all(abs(w[k]) < 2.5e-9 for w in wide.values() for k in ("min_rel", "max_rel"))


def test_silu_error_and_rail():
    s = fe.silu_sweep()
    assert s["|x| < 8"]["max_abs_lsb"] < 2.0
    assert s["-16 <= x < -8"]["max_abs_lsb"] < 1.5
    assert s["x < -16"]["max_abs_lsb"] < 0.01
    assert 8.0 < s["rail_from_x"] < 8.01  # the output stops at 32767 / 4096
