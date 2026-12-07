"""Tests of the golden model: each module's function, and the whole unit against the
policy's definition of top-k (stable sort, ties to the lower index)."""
import numpy as np
import pytest

from topk_matvec import (ACC_W, ACT_MAX, ACT_MIN, DENSE, K, MAC_TAIL, MAX_MAG, N_BINS, N_IN,
                         N_OUT, W_MAX, W_MIN, dense_select, find_threshold, histogram,
                         mac_columns, magnitude, pack_column, select_cycles, select_keep,
                         topk_matvec, topk_reference, topk_select, vector_cycles)


def _rand(seed, ties=False):
    r = np.random.default_rng(seed)
    if ties:  # realistic: small magnitudes, many equal, scattered zeros
        x = np.round(r.standard_t(4, N_IN) * 6).clip(ACT_MIN, ACT_MAX).astype(np.int64)
        x[r.integers(0, N_IN, N_IN // 4)] = 0
    else:
        x = r.integers(ACT_MIN, ACT_MAX + 1, N_IN)
    return x, r.integers(W_MIN, W_MAX + 1, (N_OUT, N_IN))


def test_magnitude_covers_the_most_negative_value():
    assert list(magnitude(np.array([0, 5, -5, ACT_MAX, ACT_MIN]))) == [0, 5, 5, ACT_MAX, MAX_MAG]


def test_histogram_counts_every_magnitude():
    h = histogram(np.array([0, 3, 3, MAX_MAG, 1]))
    assert len(h) == N_BINS and h[0] == 1 and h[3] == 2 and h[MAX_MAG] == 1 and h.sum() == 5


def test_worked_example_of_the_contract():
    mags = magnitude(np.array([2, -5, 0, 5, 1, -2, 5, 3]))
    h = histogram(mags)
    assert find_threshold(h, 3) == (5, 3, MAX_MAG - 5 + 1)
    assert find_threshold(h, 4)[:2] == (3, 1)
    thr, take, _ = find_threshold(h, 5)
    assert (thr, take) == (2, 1)
    assert list(np.flatnonzero(select_keep(mags, thr, take))) == [0, 1, 3, 6, 7]


def test_find_threshold_edges():
    h = histogram(np.zeros(10, dtype=np.int64))
    assert find_threshold(h, 10) == (0, 10, MAX_MAG + 1)  # all zero: scan walks every bin
    h = histogram(np.full(10, MAX_MAG))
    assert find_threshold(h, 1) == (MAX_MAG, 1, 1)
    with pytest.raises(ValueError):
        find_threshold(h, 11)


def test_select_keep_takes_the_lowest_index_ties():
    mags = np.array([4, 7, 4, 4, 9, 4])
    assert list(select_keep(mags, 4, 2)) == [True, True, True, False, True, False]


@pytest.mark.parametrize("ties", [False, True])
def test_selection_equals_stable_sort_topk(ties):
    if DENSE:
        pytest.skip("dense baseline point")
    for seed in range(30):
        x, _ = _rand(seed, ties)
        sel, cycles = topk_select(x)
        assert len(sel) == K and np.array_equal(sel, topk_reference(x))
        thr = np.sort(np.abs(x))[-K]
        assert cycles == select_cycles(MAX_MAG - thr + 1)


def test_all_equal_vector_keeps_the_first_k():
    if DENSE:
        pytest.skip("dense baseline point")
    x = np.full(N_IN, -3)
    assert np.array_equal(topk_select(x)[0], np.arange(K))


def test_mac_columns_is_exact():
    r = np.random.default_rng(1)
    xs, cols = r.integers(ACT_MIN, ACT_MAX + 1, 5), r.integers(W_MIN, W_MAX + 1, (N_OUT, 5))
    assert np.array_equal(mac_columns(xs, cols), cols @ xs)


def test_unit_matches_masked_dense_product():
    for seed in range(10):
        x, w = _rand(seed, ties=seed % 2 == 1)
        y, sel, n = topk_matvec(x, w)
        xm = np.zeros_like(x)
        xm[sel] = x[sel]
        assert n == (N_IN if DENSE else K) and np.array_equal(y, w @ xm)


def test_extremes_do_not_overflow():
    x = np.full(N_IN, ACT_MIN)
    w = np.full((N_OUT, N_IN), W_MIN)
    y, _, n = topk_matvec(x, w)
    assert np.all(y == n * ACT_MIN * W_MIN) and y.max() < (1 << (ACC_W - 1))


def test_dense_select_and_cycles():
    x, _ = _rand(2)
    sel, cycles = dense_select(x)
    assert np.array_equal(sel, np.arange(N_IN)) and cycles == N_IN + 1
    assert vector_cycles(x) == (cycles if DENSE else topk_select(x)[1]) + MAC_TAIL


def test_range_checks_and_pack():
    x, w = _rand(1)
    with pytest.raises(ValueError):
        topk_matvec(np.append(x, 0), w)
    x[0] = ACT_MAX + 1
    with pytest.raises(ValueError):
        topk_matvec(x, w)
    w[0, 0], w[1, 0] = -1, 1
    assert pack_column(w, 0) & 0xFFFF == 0x01FF


def test_golden_on_capture(replay):
    """Real layer-10 vectors: the histogram selection equals the stable-sort reference."""
    if DENSE:
        pytest.skip("dense baseline point")
    w = replay["weight_int"][:N_OUT]
    for vec in replay:
        x = vec["input_int"]
        y, sel, _ = topk_matvec(x, w)
        assert np.array_equal(sel, topk_reference(x))
        assert np.array_equal(y, mac_columns(x[sel], w[:, sel]))
