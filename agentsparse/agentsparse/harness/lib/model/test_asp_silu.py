import re

import numpy as np
import pytest

from agentsparse.harness import lib
from agentsparse.harness.lib.model import asp_silu as sl
from agentsparse.harness.lib.model import fable5_fx as fx


def test_the_rtl_table_is_the_golden_table():
    text = (lib.RTL_DIR / "asp_silu.sv").read_text()
    words = [int(w, 16) for w in re.findall(r"34'h([0-9a-f]+)", text)]
    assert words == sl.table_words()[::-1]  # the literal lists word 255 first


def test_knots_are_fx_silus_knots_without_the_cap():
    ours, theirs = sl.knots(), fx.sigmoid_table()
    assert [min(k, 32767) for k in ours] == list(theirs)
    assert ours[0] == 0 and ours[-1] == 32768
    assert all(b >= a for a, b in zip(ours, ours[1:], strict=False))  # b - a unsigned
    assert max(b - a for a, b in zip(ours, ours[1:], strict=False)) < 1 << 10


def test_equal_to_fx_silu_below_its_rail():
    # where neither the cap nor the clip of fx_silu acts, the two laws are one
    xs = np.arange(-(1 << 20), 8 << 12, 13)
    assert all(sl.silu_w(int(x)) == fx.silu_q(int(x)) for x in xs)


def test_hand_checked_points():
    assert sl.silu_w(0) == 0
    assert abs(sl.silu_w(4096) - 2994.6) <= 1.5  # silu(1) = 0.7311
    assert sl.silu_w(16 << 12) == 16 << 12  # sigmoid reads exactly 1 at the table top
    g = round(23.375 * 4096)  # the largest gate input measured on Llama-3.1-8B
    assert sl.silu_w(g) == g
    assert sl.silu_w(sl.X_MAX) == sl.X_MAX and sl.silu_w(sl.X_MIN) == 0
    assert sl.silu_w(-28 << 12) == 0  # -28 * 6.9e-13, far below half an LSB
    with pytest.raises(ValueError):
        sl.silu_w(sl.X_MAX + 1)


def test_numpy_law_is_the_scalar_law():
    xs = np.arange(sl.X_MIN, sl.X_MAX + 1, 997)
    assert (sl.silu_np(xs) == [sl.silu_w(int(x)) for x in xs]).all()


def test_every_input_within_the_stated_bound():
    x = np.arange(sl.X_MIN, sl.X_MAX + 1, dtype=np.int64)
    xf = x / 4096.0
    err = np.abs(sl.silu_np(x) / 4096.0 - xf / (1 + np.exp(-xf))) * 4096
    bound = sl.error_bound(x)
    assert (err <= bound).all(), x[err > bound][:5]
    assert err.max() < 1.91 and bound.max() < 3.0
    stats = sl.error_sweep()
    assert stats["max_abs_lsb measured gate range -28..23.4"] < 1.91
