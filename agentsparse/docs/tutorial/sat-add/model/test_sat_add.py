"""Tests of the golden model; the first is the contract's worked example, by hand."""

import numpy as np
import pytest
from config import PARAMS
from sat_add import DATA_MAX, DATA_MIN, sat_add

A = [100, 100, -100, -128, 5]
B = [27, 28, -29, -128, -7]


@pytest.mark.skipif(PARAMS["DATA_W"] != 8, reason="the contract's example is at DATA_W = 8")
def test_contract_example():
    np.testing.assert_array_equal(sat_add(A, B, 1), [127, 127, -128, -128, -2])
    np.testing.assert_array_equal(sat_add(A, B, 0), [127, -128, 127, 0, -2])


def test_corners_at_any_width():
    a = [DATA_MAX, DATA_MIN, DATA_MAX, DATA_MIN, 0]
    b = [DATA_MAX, DATA_MIN, DATA_MIN, DATA_MAX, 0]
    np.testing.assert_array_equal(sat_add(a, b, 1), [DATA_MAX, DATA_MIN, -1, -1, 0])
    np.testing.assert_array_equal(sat_add(a, b, 0), [-2, 0, -1, -1, 0])


def test_in_range_sums_agree_and_out_of_range_differ():
    rng = np.random.default_rng(1)
    a = rng.integers(DATA_MIN, DATA_MAX + 1, 1000)
    b = rng.integers(DATA_MIN, DATA_MAX + 1, 1000)
    exact = a + b
    inside = (exact >= DATA_MIN) & (exact <= DATA_MAX)
    np.testing.assert_array_equal(sat_add(a, b, 1)[inside], exact[inside])
    np.testing.assert_array_equal(sat_add(a, b, 0)[inside], exact[inside])
    assert (sat_add(a, b, 1)[~inside] != sat_add(a, b, 0)[~inside]).all()


def test_rejects_out_of_range_operands():
    with pytest.raises(ValueError):
        sat_add([DATA_MAX + 1], [0])
