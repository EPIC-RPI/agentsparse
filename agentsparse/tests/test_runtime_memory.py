"""The runtime's host memory gives memory back, refuses plans that cannot fit before they
run, and takes per-call parameters."""

from __future__ import annotations

import gc

import numpy as np
import pytest

from agentsparse import runtime
from agentsparse.runtime import session as rt_session
from agentsparse.runtime.hostmem import ALIGN, CHANNEL_BYTES, SHARED, HostArena

MiB = 1 << 20


def test_closed_sessions_give_their_memory_back():
    """Before: a bump allocator, so 20 sessions of a 48 MB tensor filled channel 4 of
    256 MiB at the sixth (MemoryError: channel 4 is full)."""
    big = np.zeros(48 * 10**6, dtype=np.int8)
    live = SHARED.live()
    for _ in range(20):
        with runtime.open("golden", "op_passthrough", params={"N": 64}) as s:
            s.to(big, name="big")
            s.call(np.ones((2, 64), dtype=np.int8))  # pooled staging and output too
    assert SHARED.live() == live


def test_dropped_and_freed_tensors_give_memory_back():
    s = runtime.open("golden", "op_passthrough", params={"N": 64})
    try:
        base = SHARED.in_use()
        for _ in range(20):
            s.to(np.zeros(48 * 10**6, dtype=np.int8))  # dropped at once
        gc.collect()
        assert SHARED.in_use() == base
        t = s.load("w", np.zeros(10 * MiB, dtype=np.int8))
        assert s.load("w", np.zeros(10 * MiB, dtype=np.int8)) is t  # idempotent while held
        t.free()
        assert SHARED.in_use() == base and t.freed
        t.free()  # twice: nothing
    finally:
        s.close()


def test_cached_plan_does_not_keep_a_tensor_alive():
    s = runtime.open("golden", "op_dense_small", params={"N_IN": 64})
    try:
        x = np.ones((3, 64), dtype=np.int8)
        w = s.to(np.ones((32, 64), dtype=np.int8), layout="w")
        y0 = s.call(x, w)
        assert (s.call(x, w) == y0).all()  # cached plan
        before = SHARED.in_use()
        del w
        gc.collect()
        assert SHARED.in_use() < before
        w2 = s.to(np.full((32, 64), 2, dtype=np.int8), layout="w")  # may reuse the address
        assert (s.call(x, w2) == 2 * y0).all()
    finally:
        s.close()


def test_a_call_that_cannot_fit_is_refused_before_it_runs():
    s = runtime.open("golden", "op_passthrough", params={"N": 64})
    try:
        too_big = rt_session.ShapeOnly((300 * MiB // 64, 64), np.int8)
        with pytest.raises(rt_session.RuntimeCallError, match="do not fit"):
            s.check_fit([(too_big,)])
        small = np.ones((2, 64), dtype=np.int8)
        with pytest.raises(rt_session.RuntimeCallError, match="do not fit"):
            s.call_many([(small,), (np.zeros((300 * MiB // 64, 64), dtype=np.int8),)])
        assert s.calls == 0  # nothing ran, not even the first call
        s.check_fit([(small,), {"operands": (small,), "out": "card"}])
    finally:
        s.close()


def test_many_card_outputs_are_counted_together():
    s = runtime.open("golden", "op_passthrough", params={"N": 64})
    try:
        x = rt_session.ShapeOnly((CHANNEL_BYTES // 64 // 4, 64), np.int8)  # 64 MiB out each
        s.check_fit([{"operands": (x,), "out": "card"}] * 3)
        with pytest.raises(rt_session.RuntimeCallError, match="channel 1"):
            s.check_fit([{"operands": (x,), "out": "card"}] * 5)
    finally:
        s.close()


def test_arena_first_fit_coalesces_and_refuses_double_free():
    a = HostArena(capacity=16 * ALIGN)
    b1, b2, b3 = (a.alloc(ALIGN, 3) for _ in range(3))
    assert [b.address - 3 * a.capacity for b in (b1, b2, b3)] == [0, ALIGN, 2 * ALIGN]
    a.free(b2)
    assert a.alloc(100, 3).address == b2.address  # first fit reuses the hole
    a.free(b1)
    with pytest.raises(ValueError, match="freed twice"):
        a.free(b1)
    assert a.fits({3: [13 * ALIGN]}) == []
    assert a.fits({3: [14 * ALIGN]})  # 13 pages free in one range at the top, one at 0
    assert a.fits({3: [14 * ALIGN]}, release=[b3]) == []
    with pytest.raises(MemoryError, match="channel 3 is full"):
        a.alloc(15 * ALIGN, 3)
    a.reset()
    a.free(b3)  # from before the reset: ignored
    assert a.live() == 0 and a.alloc(16 * ALIGN, 3).address == 3 * a.capacity


def test_arena_coalesces_a_freed_range_with_the_free_range_before_it():
    """Freed in address order, two neighbours become one range with the free top: the whole
    channel is one range again (before, only the range after a freed buffer merged)."""
    a = HostArena(capacity=4 * ALIGN)
    b1, b2 = a.alloc(ALIGN, 3), a.alloc(ALIGN, 3)
    a.free(b1)
    a.free(b2)  # its free neighbour is before it (b1's range) and after it (the top)
    assert a.alloc(4 * ALIGN, 3).address == 3 * a.capacity


def test_the_arena_refuses_a_channel_that_is_no_memory():
    """Below the session's own check (staging channels come from slot parameters): a
    negative channel gave a negative address, 256 the address of DDR[0]."""
    a = HostArena()
    for ch in (-1, 256):
        with pytest.raises(rt_session.RuntimeCallError, match="is not a memory channel"):
            a.alloc(ALIGN, ch)


def test_per_call_parameters_are_per_call():
    """Before: unit parameters were frozen when the session opened (K or DENSE per call
    needed a new session)."""
    rng = np.random.default_rng(3)
    w = rng.integers(-128, 128, (128, 64), dtype=np.int8)
    x = rng.integers(-128, 128, (4, 64), dtype=np.int8)
    base = {"N_IN": 64, "N_OUT": 128}
    want = {}
    for k, d in ((8, 0), (3, 0), (5, 1)):
        with runtime.open("golden", "topk_matvec", params={**base, "K": k, "DENSE": d}) as s:
            want[k, d] = s.call(x, s.load("w", w))
    with runtime.open("golden", "topk_matvec", params={**base, "K": 8}) as s:
        h = s.load("w", w)
        for (k, d), y in want.items():
            assert (s.call(x, h, params={"K": k, "DENSE": d}) == y).all()
        assert (s.call(x, h) == want[8, 0]).all()  # the session's again
        with pytest.raises(rt_session.RuntimeCallError, match="not run-time parameters"):
            s.call(x, h, params={"N_IN": 64})
        ys = s.call_many([{"operands": (x, h), "params": {"K": 3}}, (x, h)])
        assert (ys[0] == want[3, 0]).all() and (ys[1] == want[8, 0]).all()
