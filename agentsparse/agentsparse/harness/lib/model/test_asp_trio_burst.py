import random

from agentsparse.harness.lib.model.asp_burst_cut import bursts, max_in_flight
from agentsparse.harness.lib.model.asp_histogram import histogram
from agentsparse.harness.lib.model.asp_kth_scan import kth_scan, scan_cycles
from agentsparse.harness.lib.model.asp_tie_select import tie_select, top_k


def test_histogram_wraps_and_ignores_out_of_range():
    assert histogram([0, 1, 1, 5, 9], 6, 4) == [1, 2, 0, 0, 0, 1]
    assert histogram([2] * 17, 4, 4) == [0, 0, 1, 0]


def test_kth_scan_hand_example():
    # bins 0..7: values 7,7,5,5,5,2 -> k=3 is in bin 5 with 2 above: take 1
    h = histogram([7, 7, 5, 5, 5, 2], 8, 8)
    assert kth_scan(h, 3) == (5, 1, False) and scan_cycles(h, 3) == 3 + 2
    assert kth_scan(h, 2) == (7, 2, False)
    assert kth_scan(h, 0) == (7, 0, False)
    assert kth_scan(h, 6) == (2, 1, False)
    assert kth_scan(h, 9) == (0, 0, True)


def test_trio_is_top_k_with_ties_to_the_lower_index():
    r = random.Random(3)
    for _ in range(200):
        n, bins = r.randint(1, 40), r.choice((2, 5, 16))
        mags = [r.randrange(bins) for _ in range(n)]
        k = r.randint(0, n)
        thr, take, fewer = kth_scan(histogram(mags, bins, 8), k)
        assert not fewer
        kept = tie_select([(m, i) for i, m in enumerate(mags)], thr, take)
        assert kept == top_k(mags, k, bins)


def test_bursts_cut_at_max_and_page():
    got = bursts(0x0FC0, 10, max_burst=4, page_bytes=4096, beat_bytes=32)
    assert got == [(0x0FC0, 2), (0x1000, 4), (0x1080, 4)]
    assert bursts(0, 0, max_burst=4, page_bytes=4096, beat_bytes=32) == []
    r = random.Random(1)
    for _ in range(300):
        a, n = r.randrange(0, 1 << 16, 64), r.randint(1, 300)
        b = bursts(a, n, max_burst=r.choice((1, 3, 16)), page_bytes=1024, beat_bytes=64)
        assert sum(x for _, x in b) == n
        assert all(x // 1024 == (x + (k - 1) * 64) // 1024 for x, k in b)


def test_in_flight_count():
    assert max_in_flight([0, 1, 2], [1, 5, 6]) == 2
