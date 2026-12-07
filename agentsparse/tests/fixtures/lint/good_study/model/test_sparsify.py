"""Golden-model tests: they define correctness before any hardware exists."""

import random

import pytest
from sparsify import COUNT_W, DATA_MAX, DATA_MIN, THRESH_MAX, count_kept, gate


def test_gate_boundary_is_inclusive():
    assert gate(5, 5) == (5, True)
    assert gate(-5, 5) == (-5, True)
    assert gate(4, 5) == (0, False)
    assert gate(-4, 5) == (0, False)


def test_gate_extremes():
    assert gate(DATA_MIN, THRESH_MAX) == (DATA_MIN, True)
    assert gate(DATA_MAX, THRESH_MAX) == (DATA_MAX, True)
    assert gate(0, 0) == (0, True)
    assert gate(0, 1) == (0, False)


def test_gate_rejects_out_of_range():
    with pytest.raises(ValueError):
        gate(DATA_MAX + 1, 0)
    with pytest.raises(ValueError):
        gate(0, THRESH_MAX + 1)


def test_gate_random_against_abs():
    rng = random.Random(0)
    for _ in range(1000):
        x = rng.randint(DATA_MIN, DATA_MAX)
        threshold = rng.randint(0, THRESH_MAX)
        y, keep = gate(x, threshold)
        assert keep == (abs(x) >= threshold)
        assert y == (x if keep else 0)


def test_count_kept_counts_survivors():
    assert count_kept([]) == 0
    assert count_kept([True, False, True]) == 2
    assert count_kept(iter([False] * 10)) == 0


def test_count_kept_fits_the_counter():
    assert 0 <= count_kept([True] * 1000) < (1 << COUNT_W)
