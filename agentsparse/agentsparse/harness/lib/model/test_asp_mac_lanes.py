import pytest

from agentsparse.harness.lib.model.asp_mac_lanes import latency, mac_lanes, pack, unpack


def test_extremes_and_wrap():
    # (-128) * (-128) = 16384; two of them in 16 bits wrap to 32768 -> 0x8000
    out = mac_lanes([([0x80], [0x80], True, False), ([0x80], [0x80], False, True)], 8, 8, 16)
    assert out == [[0x8000]]


def test_forty_lanes_all_ones():  # every lane counted, not a multiple of 16 only
    out = mac_lanes([([1] * 40, [1] * 40, True, True)], 8, 8, 32)
    assert out == [[1] * 40] and sum(out[0]) == 40


def test_first_restarts():
    out = mac_lanes([([2], [3], True, True), ([1], [1], True, True)], 8, 8, 16)
    assert out == [[6], [1]]
    assert unpack(pack([1, 0xFF], 8), 2, 8) == [1, 0xFF]


def test_latency_counts_the_registered_stages():
    assert [latency(p) for p in (0, 1, 2)] == [1, 2, 3]
    with pytest.raises(ValueError, match="PIPE = 3"):
        latency(3)


def test_a_sum_begun_without_first_is_refused():
    with pytest.raises(ValueError, match="first beat after reset"):
        mac_lanes([([1], [1], False, True)], 8, 8, 16)
