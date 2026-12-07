"""Golden model of the two-call block-sparse attention operator (units/block_attention)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from tmi_studies.units import block_attention as ba

from torch_model_injector import loopback
from torch_model_injector.opbackend import Operator

SEL = "tmi_studies.units.block_attention:select_and_score"
GAT = "tmi_studies.units.block_attention:weighted_gather"


def page_meta(keys: np.ndarray) -> np.ndarray:
    kb = keys.reshape(-1, 16, 64).astype(np.int64)
    return np.concatenate([kb.min(1), kb.max(1)], 1).astype(np.int8)


def test_hand_example_page() -> None:
    # Three pages; only channel 0 is non-zero. q = +2 on channel 0.
    keys = np.zeros((48, 64), dtype=np.int8)
    keys[0:16, 0] = np.arange(1, 17)  # page 0: bound max(2*16, 2*1) = 32
    keys[16:32, 0] = -5  # page 1: bound -10
    keys[32:48, 0] = 7  # page 2: the dense (newest) page
    q = np.zeros((1, 64), dtype=np.int64)
    q[0, 0] = 2
    x = ba.pack_queries(q, n_cand=[2], n_dense=[1])
    a1 = {"SINK_MAX": 0}  # the A1 layout (no sink entry)
    out = ba.select_and_score(x, page_meta(keys), keys, B=1, MODE=0, **a1)
    p = ba.select_and_score_params(B=1, MODE=0, **a1)
    assert out.shape == (1, p["OUT_W"]) == (1, 8 + 16 * 2)
    entries, scores = ba.split_scores(out, B=1, MODE=0, **a1)
    assert entries.tolist() == [[0, 2]]
    assert scores[0, 0].tolist() == [2 * i for i in range(1, 17)]
    assert scores[0, 1].tolist() == [14] * 16
    # index beat: entries 0 and 2 in the first word, 0xFFFF elsewhere
    assert int(out[0, 0]) == (2 << 16) | 0
    assert int(np.int64(out[0, 1]) & 0xFFFFFFFF) == 0xFFFFFFFF
    # B >= n_cand: every candidate, no metadata needed for the choice
    e2, _ = ba.split_scores(ba.select_and_score(x, page_meta(keys), keys, B=4, MODE=0, **a1),
                            B=4, **a1)
    assert e2.tolist() == [[0, 1, 2, -1, -1]]
    # A4: with SINK_MAX = 1 and n_sink = 0 the format is A1's with one leading filler entry
    e3, s3 = ba.split_scores(ba.select_and_score(x, page_meta(keys), keys, B=1, MODE=0), B=1)
    assert e3.tolist() == [[-1, 0, 2]] and (s3[0, 1:] == scores[0]).all()


def test_ties_go_to_the_lower_index() -> None:
    keys = np.ones((5 * 16, 64), dtype=np.int8)
    meta = np.ones((5, 64), dtype=np.int8)  # every centroid scores the same
    meta[3] = 2  # block 3 scores highest
    q = np.ones((1, 64), dtype=np.int64)
    x = ba.pack_queries(q, n_cand=[4], n_dense=[1])
    for fn in (ba.select_and_score,
               lambda *a, **k: ba.select_and_score_torch(*map(torch.from_numpy, a), **k).numpy()):
        e, _ = ba.split_scores(fn(x, meta, keys, B=2, MODE=1, SINK_MAX=0), B=2, MODE=1,
                               SINK_MAX=0)
        assert e.tolist() == [[0, 3, 4, -1, -1, -1]]


@pytest.mark.parametrize("mode", [0, 1])
@pytest.mark.parametrize("b", [1, 3, 16])
def test_torch_fast_path_matches_numpy(mode: int, b: int) -> None:
    rng = np.random.default_rng(mode * 100 + b)
    nb = 37
    keys = rng.integers(-127, 128, (nb * 16, 64)).astype(np.int8)
    meta = page_meta(keys) if mode == 0 else rng.integers(-3, 4, (nb, 64)).astype(np.int8)
    f = 64
    q = rng.integers(-127, 128, (f, 64))
    dm = ba.DENSE_MAX[mode]
    nd = rng.integers(0, dm + 1, f)
    nc = rng.integers(0, nb - dm + 1, f)
    x = ba.pack_queries(q, nc, nd)
    out = ba.select_and_score(x, meta, keys, B=b, MODE=mode)
    t = ba.select_and_score_torch(*map(torch.from_numpy, (x, meta, keys)), B=b, MODE=mode)
    assert np.array_equal(out, t.numpy())
    entries, sc = ba.split_scores(out, B=b, MODE=mode)
    w = rng.integers(-ba.WMAX, ba.WMAX + 1, sc.shape) * (entries[..., None] >= 0)
    xw = ba.pack_weights(entries, w)
    values = rng.integers(-127, 128, (nb * 16, 64)).astype(np.int8)
    g = ba.weighted_gather(xw, values, B=b, MODE=mode)
    gt = ba.weighted_gather_torch(torch.from_numpy(xw), torch.from_numpy(values), B=b, MODE=mode)
    assert np.array_equal(g, gt.numpy())
    i = int(np.argmax((entries >= 0).sum(1)))
    live = entries[i] >= 0
    ref = np.einsum("es,esd->d", w[i, live],
                    values.reshape(nb, 16, 64)[entries[i, live]].astype(np.int64))
    assert np.array_equal(ref, g[i])


def test_validation_is_loud() -> None:
    keys = np.zeros((32, 64), dtype=np.int8)
    q = np.zeros((1, 64), dtype=np.int64)
    with pytest.raises(ValueError, match="n_cand"):
        ba.select_and_score(ba.pack_queries(q, [2], [1]), page_meta(keys), keys, B=1)
    x = ba.pack_queries(q, [1], [1])
    x[0, 5] = 1
    x[0, 5] = 0
    x[0, 7] = 1
    with pytest.raises(ValueError, match="descriptor"):
        ba.select_and_score(x, page_meta(keys), keys, B=1)
    xw = ba.pack_weights(np.array([[0, -1]]), np.ones((1, 2, 16), dtype=np.int64))
    with pytest.raises(ValueError, match="unused entry"):
        ba.weighted_gather(xw, keys, B=1, SINK_MAX=0)
    with pytest.raises(ValueError, match="n_sink"):
        ba.select_and_score(ba.pack_queries(q, [0], [1], [1]), page_meta(keys), keys, B=1)


def test_loopback_runs_both_calls_with_card_tensors() -> None:
    rng = np.random.default_rng(1)
    nb = 12
    keys = rng.integers(-127, 128, (nb * 16, 64)).astype(np.int8)
    values = rng.integers(-127, 128, (nb * 16, 64)).astype(np.int8)
    q = rng.integers(-127, 128, (8, 64))
    x = ba.pack_queries(q, np.full(8, 10), np.ones(8, dtype=int))
    params = {"B": 4, "MODE": 0}
    with Operator("fake", SEL, params) as sel, Operator("fake", GAT, params) as gat:
        meta_t = sel.to(page_meta(keys), name="meta")
        keys_t = sel.to(keys, name="keys")
        out = sel(x, meta_t, keys_t).numpy()
        assert np.array_equal(out, ba.select_and_score(x, page_meta(keys), keys, **params))
        entries, sc = ba.split_scores(out, **params)
        w = np.abs(sc) % 1000 * (entries[..., None] >= 0)
        xw = ba.pack_weights(entries, w)
        acc = gat(xw, gat.to(values, name="values")).numpy()
        assert acc.dtype == np.int64 and acc.shape == (8, 64)
        assert np.array_equal(acc, ba.weighted_gather(xw, values, **params))
        with pytest.raises(Exception, match="Q_W is 96"):
            sel(np.ascontiguousarray(x[:, :64]), meta_t, keys_t)


def test_signatures_are_well_formed() -> None:
    loopback.check_signature(ba.select_and_score_operands)
    loopback.check_signature(ba.weighted_gather_operands)
    p = ba.select_and_score_params(B=16, MODE=1, SINK_MAX=0)
    assert (p["E"], p["MW"], p["OUT_W"], p["CFG_USER"]) == (20, 64, 16 + 320, 16 | 1 << 16)
    g = ba.weighted_gather_params(B=16, MODE=0, SINK_MAX=0)
    assert (g["E"], g["X_W"]) == (17, 32 + 272)
    p4 = ba.select_and_score_params(B=16, MODE=0)  # A4: one sink entry
    assert (p4["E"], p4["IDX_W"], p4["OUT_W"]) == (18, 16, 16 + 18 * 16)


def test_captures_reproduce() -> None:
    """Frames captured from TinyLlama layer 10 (kv head 0) by the policy at the time, with
    their recorded outputs: the golden still reproduces them. A fixture of the tests' own
    (``fixtures/attn_block_capture``: a few frames of two of the study's captures, page
    mode before A4 and cluster mode with G = 8 and a sink; key and value blocks no frame
    references set to 0), so it does not depend on ``docs/results``."""
    import ast
    from pathlib import Path

    files = sorted((Path(__file__).parent / "fixtures/attn_block_capture").glob("*.npz"))
    assert len(files) == 2
    for f in files:
        d = np.load(f)
        p = ast.literal_eval(str(d["params"]))
        p.setdefault("SINK_MAX", 0)  # captures made before A4 carry no sink entry
        assert np.array_equal(ba.select_and_score(d["q"], d["meta"], d["keys"], **p), d["out1"])
        assert np.array_equal(ba.weighted_gather(d["x2"], d["values"], **p), d["acc"])


@pytest.mark.parametrize("mode", [0, 1])
def test_grouped_queries_share_one_selection(mode: int) -> None:
    """A2/A3: G queries per frame, block score summed over them, scores and weights
    slot-major (entry, slot, query); G = 1 frames are the A1 format."""
    rng = np.random.default_rng(7 + mode)
    nb, g, b = 29, 8, 5
    keys = rng.integers(-127, 128, (nb * 16, 64)).astype(np.int8)
    meta = page_meta(keys) if mode == 0 else rng.integers(-9, 10, (nb, 64)).astype(np.int8)
    f = 12
    q = rng.integers(-127, 128, (f, g, 64))
    dm = ba.DENSE_MAX[mode]
    nc = rng.integers(0, nb - dm + 1, f)
    nd = rng.integers(0, dm + 1, f)
    x = ba.pack_queries(q, nc, nd)
    p = {"B": b, "MODE": mode, "G": g, "SINK_MAX": 0}
    assert x.shape == (f, 32 + 64 * g)
    out = ba.select_and_score(x, meta, keys, **p)
    t = ba.select_and_score_torch(*map(torch.from_numpy, (x, meta, keys)), **p)
    assert np.array_equal(out, t.numpy())
    entries, sc = ba.split_scores(out, **p)
    assert sc.shape == (f, b + dm, 16, g)
    for i in range(f):  # the selection of the summed score, and every query's q.k
        score = sum(ba.block_scores(q[i, h], meta.astype(np.int64), mode) for h in range(g))
        sel = ba.select(score, int(nc[i]), b)
        assert entries[i, :len(sel)].tolist() == sel.tolist()
        e0 = entries[i, 0]
        if e0 >= 0:
            assert np.array_equal(sc[i, 0, :, 3], keys[16 * e0:16 * e0 + 16].astype(np.int64)
                                  @ q[i, 3])
    raw = out[:, ba.select_and_score_params(**p)["IDX_W"]:]
    assert np.array_equal(raw[:, :g], sc[:, 0, 0, :])  # the G scores of a token adjacent
    w = rng.integers(0, ba.WMAX + 1, sc.shape) * (entries[..., None, None] >= 0)
    xw = ba.pack_weights(entries, w)
    values = rng.integers(-127, 128, (nb * 16, 64)).astype(np.int8)
    acc = ba.weighted_gather(xw, values, **p)
    assert acc.shape == (f, g * 64)
    assert np.array_equal(acc, ba.weighted_gather_torch(torch.from_numpy(xw),
                                                        torch.from_numpy(values), **p).numpy())
    i = 0
    live = entries[i] >= 0
    ref = np.einsum("es,esd->d", w[i, live, :, 5],
                    values.reshape(nb, 16, 64)[entries[i, live]].astype(np.int64))
    assert np.array_equal(acc[i, 5 * 64:6 * 64], ref)
    # G = 1 frames are unchanged by the G parameter
    x1 = ba.pack_queries(q[:, 0], nc, nd)
    assert np.array_equal(ba.select_and_score(x1, meta, keys, B=b, MODE=mode),
                          ba.select_and_score(x1, meta, keys, B=b, MODE=mode, G=1))


@pytest.mark.parametrize("g", [1, 8])
@pytest.mark.parametrize("mode", [0, 1])
def test_sink_block_is_always_attended_and_never_a_candidate(mode: int, g: int) -> None:
    """A4: blocks [0, n_sink) always attended, candidates [n_sink, n_cand); entries sink,
    selected ascending, dense, filler."""
    rng = np.random.default_rng(11 + mode + g)
    nb, b = 30, 4
    keys = rng.integers(-127, 128, (nb * 16, 64)).astype(np.int8)
    meta = page_meta(keys) if mode == 0 else rng.integers(-9, 10, (nb, 64)).astype(np.int8)
    meta[0] = 127 if mode == 1 else meta[0]  # block 0 would win every selection
    f = 10
    q = rng.integers(1, 128, (f, g, 64)) if g > 1 else rng.integers(1, 128, (f, 64))
    nc = rng.integers(2, nb - 4, f)
    nd = np.ones(f, dtype=int)
    ns = np.ones(f, dtype=int)
    ns[0] = 0
    p = {"B": b, "MODE": mode, "G": g}
    x = ba.pack_queries(q, nc, nd, ns)
    assert ba.descriptor(x, sink=True)[2].tolist() == ns.tolist()
    out = ba.select_and_score(x, meta, keys, **p)
    assert np.array_equal(out, ba.select_and_score_torch(*map(torch.from_numpy,
                                                             (x, meta, keys)), **p).numpy())
    entries, sc = ba.split_scores(out, **p)
    assert entries.shape[1] == 1 + b + ba.DENSE_MAX[mode]
    qq = q.reshape(f, g, 64)
    for i in range(f):
        score = sum(ba.block_scores(qq[i, h], meta.astype(np.int64), mode) for h in range(g))
        sel = ba.select(score, int(nc[i]), b, int(ns[i]))
        assert 0 not in sel.tolist() or ns[i] == 0
        assert entries[i, 0] == (0 if ns[i] else -1)
        assert entries[i, 1:1 + len(sel)].tolist() == sel.tolist()
        assert entries[i, 1 + len(sel)] == nc[i]  # then the dense block
    w = rng.integers(0, ba.WMAX + 1, sc.shape) * (entries[..., None] >= 0).reshape(
        entries.shape + (1,) * (sc.ndim - 2))
    xw = ba.pack_weights(entries, w)
    values = rng.integers(-127, 128, (nb * 16, 64)).astype(np.int8)
    assert np.array_equal(ba.weighted_gather(xw, values, **p),
                          ba.weighted_gather_torch(torch.from_numpy(xw),
                                                   torch.from_numpy(values), **p).numpy())


@pytest.mark.parametrize("g", [1, 3])
@pytest.mark.parametrize("mode", [0, 1])
def test_head_dim_128(mode: int, g: int) -> None:
    """D = 128 (Llama-3.2-3B: 128-wide heads, G = 3): four query beats, 2 KiB blocks,
    page metadata 256 B; NumPy and torch agree; a mismatched D is refused."""
    d = 128
    rng = np.random.default_rng(31 + mode + g)
    nb, b = 24, 5
    p = {"B": b, "MODE": mode, "G": g, "D": d}
    sp, gp = ba.select_and_score_params(**p), ba.weighted_gather_params(**p)
    assert (sp["Q_W"], sp["MW"], gp["OUT_W"]) == (32 + d * g, 2 * d if mode == 0 else d, d * g)
    keys = rng.integers(-127, 128, (nb * 16, d)).astype(np.int8)
    kb = keys.reshape(nb, 16, d).astype(np.int64)
    meta = (np.concatenate([kb.min(1), kb.max(1)], 1).astype(np.int8) if mode == 0
            else rng.integers(-9, 10, (nb, d)).astype(np.int8))
    f = 9
    q = rng.integers(-127, 128, (f, g, d))
    dm = ba.DENSE_MAX[mode]
    nc = rng.integers(1, nb - dm + 1, f)
    x = ba.pack_queries(q, nc, np.full(f, dm), np.ones(f, dtype=int))
    assert x.shape == (f, sp["Q_W"])
    out = ba.select_and_score(x, meta, keys, **p)
    assert np.array_equal(out, ba.select_and_score_torch(*map(torch.from_numpy,
                                                             (x, meta, keys)), **p).numpy())
    entries, sc = ba.split_scores(out, **p)
    for i in range(f):  # the summed score over all 128 channels decides the selection
        score = sum(ba.block_scores(q[i, h], meta.astype(np.int64), mode) for h in range(g))
        sel = ba.select(score, int(nc[i]), b, 1)
        assert entries[i, 1:1 + len(sel)].tolist() == sel.tolist()
    e1 = entries[0, 1]
    s1 = sc[0, 1] if g == 1 else sc[0, 1, :, 0]
    assert np.array_equal(s1, kb[e1] @ q[0, 0])
    w = rng.integers(0, ba.WMAX + 1, sc.shape) * (entries[..., None] >= 0).reshape(
        entries.shape + (1,) * (sc.ndim - 2))
    values = rng.integers(-127, 128, (nb * 16, d)).astype(np.int8)
    xw = ba.pack_weights(entries, w)
    acc = ba.weighted_gather(xw, values, **p)
    assert acc.shape == (f, d * g)
    assert np.array_equal(acc, ba.weighted_gather_torch(torch.from_numpy(xw),
                                                        torch.from_numpy(values), **p).numpy())
    with pytest.raises(ValueError, match="expected"):  # 128-wide queries, the A1 default
        ba.select_and_score(x, meta, keys, B=b, MODE=mode, G=g)
    with pytest.raises(ValueError, match="D=64"):  # a 128-wide cache, the A1 default
        ba.weighted_gather(xw, values, B=b, MODE=mode, G=g)
    with pytest.raises(ValueError, match="channels per head"):
        ba.select_and_score_params(D=100)
