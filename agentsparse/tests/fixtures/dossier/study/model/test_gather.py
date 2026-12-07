from gather import block_address, count_beats


def test_block_address():
    assert block_address(3, 2) == 6


def test_count_beats():
    assert count_beats([1, 2]) == 2
