"""Tests of the golden model, one group per hardware module. They define correctness
before any hardware exists."""

import numpy as np
import pytest
from config import PARAMS
from sparsify import (
    COUNT_W,
    DATA_MAX,
    DATA_MIN,
    RESET_COUNT,
    RESET_OUTPUTS,
    THRESH_MAX,
    keep_filter,
    kept_count,
    magnitude,
    sparsify_stream,
    stage_timing,
)

THRESH_MID = THRESH_MAX // 2  # keeps about half of uniformly drawn elements, at any DATA_W


def test_magnitude_needs_one_extra_bit():
    m = magnitude(np.array([0, 1, -1, DATA_MAX, DATA_MIN]))
    np.testing.assert_array_equal(m, [0, 1, 1, DATA_MAX, DATA_MAX + 1])
    # |DATA_MIN| = 2**(DATA_W-1) needs DATA_W + 1 bits as an unsigned value: MAG_W.
    assert int(m.max()) == 1 << (PARAMS["DATA_W"] - 1) and int(m.max()) < 1 << PARAMS["MAG_W"]


def test_magnitude_rejects_out_of_range():
    with pytest.raises(ValueError):
        magnitude(np.array([DATA_MAX + 1]))


def test_keep_filter_threshold_zero_keeps_everything():
    x = np.array([0, 1, -1, DATA_MAX, DATA_MIN])
    out, keep = keep_filter(x, 0)
    np.testing.assert_array_equal(out, x)
    assert keep.all()


def test_keep_filter_boundary_is_inclusive():
    out, keep = keep_filter(np.array([5, -5, 4, -4]), 5)
    np.testing.assert_array_equal(out, [5, -5, 0, 0])
    np.testing.assert_array_equal(keep, [True, True, False, False])


def test_keep_filter_data_min_always_survives():
    out, keep = keep_filter(np.array([DATA_MIN]), THRESH_MAX)
    assert keep[0] and out[0] == DATA_MIN


def test_keep_filter_range_checks():
    with pytest.raises(ValueError):
        keep_filter(np.array([0]), -1)
    with pytest.raises(ValueError):
        keep_filter(np.array([0]), THRESH_MAX + 1)


def test_kept_count_wraps():
    assert kept_count(np.array([True, False, True])) == 2
    assert kept_count(np.array([True, True]), start=(1 << COUNT_W) - 1) == 1


def test_sparsify_stream_random_consistency():
    rng = np.random.default_rng(0)
    x = rng.integers(DATA_MIN, DATA_MAX + 1, size=1000)
    out, keep, count = sparsify_stream(x, THRESH_MID)
    assert ((np.abs(x) >= THRESH_MID) == keep).all() and (out[~keep] == 0).all()
    assert 0 < count < x.size  # the threshold splits the stream
    np.testing.assert_array_equal(out[keep], x[keep])
    assert count == int(keep.sum())


def test_stage_timing_streams_one_per_cycle_without_backpressure():
    ins, outs = stage_timing(4, [], [])
    assert ins == [0, 1, 2, 3] and outs == [1, 2, 3, 4]


def test_stage_timing_fills_while_the_sink_stalls():
    # the empty register takes an element although the sink is stalled; the next one waits
    ins, outs = stage_timing(2, [], [True, True, True])
    assert ins == [0, 3] and outs == [3, 4]


def test_stage_timing_gaps_delay_inputs_only():
    ins, outs = stage_timing(3, [True, False, True, True], [])
    assert ins == [1, 4, 5] and outs == [2, 5, 6]


def test_stage_timing_random_patterns_keep_order_and_occupancy():
    rng = np.random.default_rng(3)
    n = 64
    gaps = list(rng.random(3 * n) < 0.3)
    stalls = list(rng.random(3 * n) < 0.4)
    ins, outs = stage_timing(n, gaps, stalls)
    assert len(ins) == len(outs) == n
    assert all(o > i for i, o in zip(ins, outs, strict=True))  # at least one cycle inside
    assert all(ins[j + 1] >= outs[j] for j in range(n - 1))  # never two elements held
    assert all(not stalls[o] for o in outs if o < len(stalls))


def test_reset_outputs_are_idle():
    assert RESET_OUTPUTS["out_valid"] == 0 and RESET_COUNT == 0
