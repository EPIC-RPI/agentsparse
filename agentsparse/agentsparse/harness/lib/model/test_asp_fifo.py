"""Tests of the FIFO golden model."""

import pytest

from agentsparse.harness.lib.model.asp_fifo import fifo_trace


def test_fill_then_drain_in_order():
    pushes = [(True, i, False) for i in range(5)]
    pops = [(False, 0, True) for _ in range(5)]
    out = fifo_trace(pushes + pops, depth=4)
    assert [o[0] for o in out[:5]] == [True, True, True, True, False]  # full after four
    assert [o[2] for o in out[5:]] == [0, 1, 2, 3, None]
    assert out[4][3] == 4


def test_simultaneous_push_pop_keeps_count():
    out = fifo_trace([(True, 7, False), (True, 8, True), (False, 0, True)], depth=2)
    assert [o[3] for o in out] == [0, 1, 1]
    assert out[1][2] == 7 and out[2][2] == 8


def test_depth_must_be_power_of_two():
    with pytest.raises(ValueError):
        fifo_trace([], depth=3)
