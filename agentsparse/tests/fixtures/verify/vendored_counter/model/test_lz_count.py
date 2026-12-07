from lz_count import COUNT_W, lz_count


def test_lz_count():
    assert lz_count(1) == (COUNT_W - 1, 0)
    assert lz_count(0)[1] == 1
