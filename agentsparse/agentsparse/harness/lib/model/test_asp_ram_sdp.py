"""Tests of the simple dual-port RAM golden model."""

from agentsparse.harness.lib.model.asp_ram_sdp import ram_trace


def test_read_after_write_and_read_old_data():
    out = ram_trace(
        [(True, 3, 11, 0), (True, 3, 22, 3), (False, 0, 0, 3), (False, 0, 0, 0)], aw=2
    )
    # cycle 1 reads addr 3 while 22 is written: old word 11 appears in cycle 2
    assert out == [None, None, 11, 22]


def test_address_wraps_at_depth():
    out = ram_trace([(True, 5, 9, 0), (False, 0, 0, 1), (False, 0, 0, 0)], aw=2)
    assert out[2] == 9
