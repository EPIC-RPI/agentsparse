"""Tests of the golden model (model/tkm.py): every module's function, the unit-level
function against the policy's definition and the injector's vector_matvec, the layouts of
the operand signature, and the cycle model's closed form."""

from __future__ import annotations

import numpy as np
import pytest

from agentsparse.harness.operator.units.topk_matvec.model import tkm

SMALL = tkm.params({"N_IN": 64, "N_OUT": 128})  # the smallest column: 4 beats
FULL = tkm.params({"N_IN": 5632, "N_OUT": 2048})  # whatever ASP_PARAMS says
MP = tkm.harness({})


def _x(rng, n, lo=-128, hi=127):
    return rng.integers(lo, hi + 1, n)


def stable_topk(x, k):
    order = np.argsort(-np.abs(np.asarray(x)), kind="stable")
    return np.sort(order[:k])


def test_worked_example():
    """contract example: x = [2, -5, 0, 5, 1, -2, 5, 3]; K = 5 keeps 0, 1, 3, 6, 7."""
    p = dict(SMALL)
    x = np.array([2, -5, 0, 5, 1, -2, 5, 3])
    hist = tkm.histogram(tkm.magnitude(x), p)
    assert tkm.find_threshold(hist, 3, p) == (5, 3, 124)
    assert tkm.find_threshold(hist, 4, p)[:2] == (3, 1)
    thr, take, _ = tkm.find_threshold(hist, 5, p)
    assert (thr, take) == (2, 1)
    assert list(np.flatnonzero(tkm.select_keep(tkm.magnitude(x), thr, take))) == [0, 1, 3, 6, 7]


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("span", [127, 3, 0])  # span 3 and 0: nearly every element ties
def test_histogram_method_is_the_stable_sort(seed, span):
    rng = np.random.default_rng(seed)
    x = _x(rng, 64, -span - (seed % 2), span)
    for k in (1, 2, 7, 32, 63, 64):
        thr, take = tkm.front_frame(x, k, False, SMALL)
        sel = [i for i, _ in tkm.select_pass(x, thr, take, False)]
        assert sel == list(stable_topk(x, k)), (k, x)


def test_find_threshold_refuses_k0():
    with pytest.raises(ValueError):
        tkm.find_threshold(np.ones(129, dtype=np.int64), 0, SMALL)


def test_mode_and_cfg_user():
    p = SMALL
    assert tkm.mode(tkm.cfg_user(5, 0, p), p) == (5, False)
    assert tkm.mode(tkm.cfg_user(5, 1, p), p) == (5, True)
    assert tkm.mode(tkm.cfg_user(0, 0, p), p) == (0, True)  # K = 0: every column
    assert tkm.mode(tkm.cfg_user(64, 0, p), p) == (64, True)  # K = N_IN: dense path


def test_load_frame_words_and_magnitudes():
    rng = np.random.default_rng(1)
    x = _x(rng, 64)
    words, mags = tkm.load_frame(x, False, SMALL)
    assert len(words) == SMALL["IN_WORDS"] == 2
    for i, v in enumerate(x):
        byte = (words[i // 32] >> (8 * (i % 32))) & 0xFF
        assert (byte - 256 if byte > 127 else byte) == v
    assert list(mags) == list(np.abs(x))
    assert len(tkm.load_frame(x, True, SMALL)[1]) == 0


def test_select_pass_dense_and_count():
    rng = np.random.default_rng(2)
    x = _x(rng, 64)
    assert [i for i, _ in tkm.select_pass(x, 0, 0, True)] == list(range(64))
    thr, take = tkm.front_frame(x, 9, False, SMALL)
    sel = tkm.select_pass(x, thr, take, False)
    assert len(sel) == 9 and all(v == x[i] for i, v in sel)


def test_column_requests():
    reqs = tkm.column_requests([0, 3], 0x1000, SMALL, MP)
    assert reqs == [(0x1000, 4), (0x1000 + 3 * 128, 4)]  # one 4-beat request per column
    full = tkm.column_requests([5], 0, FULL, MP)
    assert full == [(5 * 2048 + r * 512, 16) for r in range(4)]
    assert all(a % 4096 + b * 32 <= 4096 for a, b in full)  # never crosses a page


def test_mac_and_drain():
    rng = np.random.default_rng(3)
    cols = _x(rng, 128 * 5).reshape(128, 5)
    xs = list(_x(rng, 5))
    acc = tkm.mac_columns(xs, cols, SMALL)
    assert np.array_equal(acc, cols @ np.array(xs))
    beats = tkm.drain_beats(acc, MP)
    assert len(beats) == 128 * 4 // 32 and all(len(b) == 32 for b in beats)
    assert np.array_equal(tkm.out_values(beats), acc)


def test_accumulator_cannot_overflow_at_full_size():
    worst = FULL["N_IN"] * 128 * 128
    assert worst < 1 << (FULL["ACC_W"] - 1) and FULL["ACC_W"] <= FULL["OUT_LANE_W"]
    x = np.full(FULL["N_IN"], -128)
    acc = tkm.mac_columns(list(x[:64]), np.full((FULL["N_OUT"], 64), -128), FULL)
    assert acc.max() == 64 * 128 * 128


@pytest.mark.parametrize("cfg", [(7, 0), (0, 0), (64, 0), (7, 1), (1, 0)])
def test_call_equals_unit_function(cfg):
    rng = np.random.default_rng(4)
    xs = _x(rng, 3 * 64, -6, 6).reshape(3, 64)  # many ties
    w = _x(rng, 128 * 64).reshape(128, 64)
    k, dense = cfg
    got = tkm.call(xs, w, tkm.cfg_user(k, dense, SMALL), 0x2000, SMALL, MP)
    want = tkm.topk_matvec(xs, w, K=k, DENSE=dense)
    assert np.array_equal(got["y"], want["out"])
    assert got["lasts"] == [15, 31, 47]  # 16 output beats per frame
    if "selected" in want:
        assert [list(np.flatnonzero(m)) for m in want["selected"]] == got["selected"]
    per_frame = [tkm.back_frame(x, *tkm.front_frame(x, k, tkm.mode(
        tkm.cfg_user(k, dense, SMALL), SMALL)[1], SMALL), tkm.mode(
        tkm.cfg_user(k, dense, SMALL), SMALL)[1], w, 0x2000, SMALL, MP) for x in xs]
    assert sum((r for r, _ in per_frame), []) == got["requests"]
    sel0 = tkm.select_pass(xs[0], 0, 0, True)
    assert tkm.fetch_frame(sel0, w, 0, SMALL, MP)[1] == tkm.drain_beats(xs[0] @ w.T, MP)


def test_layouts_of_the_signature():
    rng = np.random.default_rng(5)
    w = _x(rng, 128 * 64).reshape(128, 64)
    img = np.frombuffer(tkm.weight_image(w, SMALL), dtype=np.int8)
    assert all(img[j * 128 + o] == w[o, j] for o in (0, 5, 127) for j in (0, 9, 63))
    x = _x(rng, 64)
    raw = b"".join(v.to_bytes(32, "little") for v in tkm.stream_words(x, SMALL))
    assert np.array_equal(np.frombuffer(raw, dtype=np.int8), x)
    names = [o["name"] for o in tkm.SIGNATURE["operands"]]
    assert names == ["x", "w"] and tkm.SIGNATURE["out"]["dtype"] == "int32"


def test_agrees_with_the_injectors_vector_matvec():
    vm = pytest.importorskip("torch_model_injector.units.vector_matvec")
    rng = np.random.default_rng(6)
    x = _x(rng, 6 * 5632, -20, 20).reshape(6, 5632)  # integer ties, as on real data
    w = _x(rng, 64 * 5632).reshape(64, 5632)
    for k in (0, 1, 704, 1408, 5631, 5632):
        ref = vm.matvec(x, w, LANES=16, ACC_W=32, SAT=1, K=k)
        got = tkm.topk_matvec(x, w, K=k)
        assert np.array_equal(ref["out"], got["out"]) and ref["saturated"].sum() == 0
        assert ("selected" in ref) == ("selected" in got)
        if "selected" in ref:
            assert np.array_equal(ref["selected"], got["selected"])


def test_torch_fast_path_equals_numpy():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torch_model_injector.units.vector_matvec")
    rng = np.random.default_rng(8)
    x = _x(rng, 4 * 5632, -20, 20).reshape(4, 5632)
    w = _x(rng, 32 * 5632, -127, 127).reshape(32, 5632)  # symmetric int8: never -128
    for k, dense in ((704, 0), (0, 0), (704, 1), (5632, 0)):
        ref = tkm.topk_matvec(x, w, K=k, DENSE=dense)
        got = tkm.topk_matvec_torch(torch.tensor(x), torch.tensor(w), K=k, DENSE=dense)
        assert set(ref) == set(got)
        assert all(np.array_equal(ref[key], got[key].numpy()) for key in ref)


def test_cycle_model():
    rng = np.random.default_rng(7)
    x = _x(rng, FULL["N_IN"])
    thr, take = tkm.front_frame(x, 704, False, FULL)
    sel = tkm.select_pass(x, thr, take, False)
    _, scan = tkm.find_threshold(tkm.histogram(tkm.magnitude(x), FULL), 704, FULL)[1:]
    assert tkm.front_cycles(x, 704, False, FULL) == FULL["N_IN"] + scan + 5
    assert tkm.front_cycles(x, 704, True, FULL) == FULL["IN_WORDS"] + 2
    _, free = tkm.back_cycles(sel, FULL, MP, latency=90)
    assert free == tkm.frame_cycles_formula(704, FULL, MP, 90, first_idx=sel[0][0])
    xs = np.stack([x, x])
    total = tkm.call_cycles(xs, tkm.cfg_user(704, 0, FULL), FULL, MP, 90)
    assert total == tkm.front_cycles(x, 704, False, FULL) + 2 * free
    dense = tkm.back_cycles(tkm.select_pass(x, 0, 0, True), FULL, MP, 90)[1]
    assert dense == tkm.frame_cycles_formula(5632, FULL, MP, 90)


def test_module_timing_functions():
    """The per-module cycle counts the testbenches compare with, at the full size."""
    hist = tkm.histogram(np.array([5, 5, 0]), FULL)
    assert tkm.threshold_cycles(hist, 2, FULL) == (128 - 5 + 1) + 2
    assert tkm.loader_cycles(False, FULL) == 5634 and tkm.loader_cycles(True, FULL) == 177
    assert tkm.select_cycles(0) == 3 and tkm.select_cycles(5631) == 5634
    beats = tkm.drain_cycles(FULL, MP)
    assert beats[0] == 2 and len(beats) == 256 and beats[-1] == 257


def test_check_refuses_short_columns():
    with pytest.raises(ValueError, match=">= 4 beats"):
        tkm.params({"N_IN": 64, "N_OUT": 64})  # 2 beats: tkm_mac's read-after-write hazard
