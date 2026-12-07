"""The fused-frame engine in the loop of ``scaled_page_attention`` (``engine=``, design
item b2): one runtime call per chunk with every KV head's image in one resident tensor,
the model's output unchanged when the engine agrees, every frame checked, refusals and
mismatches loud. The runtime here is an in-test stand-in computing ``attend_frame`` from
the bytes it is given (the real one, agentsparse's, is exercised by the study's run)."""

from __future__ import annotations

import sys
import types
from dataclasses import replace as dataclass_replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tmi_studies.scaled_page import ScaledPageAttention
from tmi_studies.units import spa_engine
from tmi_studies.units import spa_frame as sf

L = 300
MOD = SimpleNamespace(num_key_value_groups=4, training=False, layer_idx=2)
CFG = dict(mode="cluster", centroid="int8", prefill="dense", sparse_tail=40, q_chunk=32,
           cluster_at="prefill", softmax="frame", tiers="8:1,4:65536", budget=8,
           key_levels="page", repr="signmag", check_rows=1)
RT = "tmi_test_fake_frame_runtime"


class _Tensor:
    def __init__(self, a: np.ndarray) -> None:
        self.a, self.freed = a.copy(), False

    def write(self, b: np.ndarray, at: int = 0) -> _Tensor:
        self.a[at:at + len(b)] = b
        return self

    def free(self) -> None:
        self.freed = True


class _Session:
    def __init__(self, state: dict) -> None:
        self.state, self.last_timing, self.n = state, {}, 0
        self.engines = state.get("engines")

    def to(self, a, name=None, layout=None, channel=None):
        t = _Tensor(np.asarray(a))
        self.state["tensors"].append(t)
        return t

    def call(self, x, img, params=None):
        g = int(params["G"])
        self.n = len(x)
        big = self.state.get("max_img")
        if big and not isinstance(img, list) and len(img) > big:
            raise RuntimeError("op_spa: this call does not fit in the card backend's memory")
        imgs = img if isinstance(img, list) else [img]  # an engine array: one per engine
        imgs = [_Tensor(np.asarray(t)) if isinstance(t, np.ndarray) else t for t in imgs]
        self.state["calls"].append({"frames": len(x), "G": g,
                                    "img": [len(t.a) for t in imgs]})
        prm = sf.FrameParams(d=self.state["d"])
        rows = []
        for f, row in enumerate(np.asarray(x)):
            desc, q = sf.parse_frame(row.tobytes(), prm.d)
            desc.dense = desc.dense or bool((params or {}).get("DENSE"))
            r = sf.attend_frame(desc, q, imgs[f % len(imgs)].a.tobytes(), prm)
            rows.append(np.frombuffer(sf.out_words(r.acc, r.den, prm), dtype=np.uint8))
        y = np.stack(rows).copy()
        if self.state.get("corrupt"):
            y[0, 0] ^= 1
        if self.state.get("corrupt_dense") and (params or {}).get("DENSE"):
            y[-1, 0] ^= 1  # the dense call's last frame (dense_check compares first, last)
        self.last_timing = {"host_s": 0.001}
        return y

    def counters(self):
        out = {"counters": {"res_beats_delivered": 10, "res_requests": 2, "busy_cycles": 99}}
        sim = self.state.get("frames_simulated")  # a simulation runtime's own judgement
        if sim is not None:
            out["frames_simulated"] = list(range(self.n if sim == "all" else sim))
        return out

    def close(self) -> None:
        self.state["closed"] = True


#: the linked unit's limits as the study's contract gives them (its parameter table:
#: G_MAX 4, N_CAND_MAX 4096, KF_MIN -2); the fake runtime's ``unit_info`` reports them as
#: the real one reads them from the unit's descriptor
CONTRACT_LIMITS = {"G_MAX": 4, "N_CAND_MAX": 4096, "KF_MIN": -2}
#: the study's contract, amended 2026-11-23: on one card build an ``n_tail`` from 65,521 to
#: 65,535 hung the engine (a 16-bit tail counter wrapped), so 65,520 is the last tail the
#: host may send to it
LAST_SAFE_TAIL = 65520


def _runtime(state: dict) -> types.ModuleType:
    m = types.ModuleType(RT)
    m.open = lambda backend, unit, **o: _Session(state)
    m.unit_info = lambda unit, xclbin=None: {
        "params": dict(CONTRACT_LIMITS), "golden": state.get("golden")}
    sys.modules[RT] = m
    return m


@pytest.fixture(scope="module")
def qkv():
    g = torch.Generator().manual_seed(7)
    q = torch.randn(1, 8, L, 64, generator=g)
    k = torch.randn(1, 2, L, 64, generator=g) + 0.5 * torch.randn(1, 2, 1, 64, generator=g)
    v = torch.randn(1, 2, L, 64, generator=g)
    mask = torch.full((L, L), torch.finfo(torch.float32).min).triu(1)[None, None]
    return q, k, v, mask


def run(qkv, **cfg):
    q, k, v, mask = qkv
    p = ScaledPageAttention(**{**CFG, **cfg})
    p.prepare(MOD)
    try:
        out, _ = p.attention(MOD, q, k, v, mask, scaling=0.125)
        return out, p.stats()
    finally:
        p.restore(MOD)


def test_engine_in_the_loop_leaves_the_output_unchanged(qkv):
    state = {"tensors": [], "calls": [], "d": 64}
    _runtime(state)
    ref, _ = run(qkv)
    out, st = run(qkv, engine={"backend": "card", "runtime": RT, "check": "full"})
    assert torch.equal(out, ref)
    # 40 sparse rows in chunks of 32: two calls, each with both KV heads' frames
    assert [c["frames"] for c in state["calls"]] == [2 * 32, 2 * 8]
    assert {c["G"] for c in state["calls"]} == {4}
    assert st["engine_frames"] == 80 and st["engine_mismatches"] == 0
    assert st["engine_golden_checked"] == 80  # card: attend_frame on the host, per frame
    assert all(t.freed for t in state["tensors"]) and state["closed"]
    assert st["engine_bytes_read"] == 2 * 10 * 32 and st["engine_backend"] == "card"


@pytest.mark.parametrize("n", [2, 4])
def test_engine_array_spreads_a_layers_heads(qkv, n):
    """On an engine array the frames of one call are spread over the engines: with two
    KV heads and two engines each engine holds one head's image; with four engines the
    heads do not split evenly and every engine holds both."""
    state = {"tensors": [], "calls": [], "d": 64,
             "engines": {"n": n, "pcs": [8 + k for k in range(n)]}}
    _runtime(state)
    ref, _ = run(qkv)
    out, st = run(qkv, engine={"backend": "card", "runtime": RT})
    assert torch.equal(out, ref) and st["engine_mismatches"] == 0
    sizes = state["calls"][0]["img"]
    assert len(sizes) == n
    if n == 2:
        assert sizes[0] + sizes[1] == sum(len(t.a) for t in state["tensors"][:2])
        assert len({len(t.a) for t in state["tensors"][:2]}) >= 1
    else:
        assert len(set(sizes)) == 1  # replicated: every engine holds both heads


def test_engine_mismatch_and_refusal_are_loud(qkv):
    state = {"tensors": [], "calls": [], "d": 64, "corrupt": True}
    _runtime(state)
    with pytest.raises(spa_engine.EngineError, match="differs from the policy"):
        run(qkv, engine={"backend": "card", "runtime": RT})
    state["corrupt"] = False
    with pytest.raises(spa_engine.EngineError, match="refused on the host.*n_tail"):
        run(qkv, engine={"backend": "card", "runtime": RT, "max_tail": 10})


def test_engine_options_are_checked():
    with pytest.raises(ValueError, match="softmax='frame'"):
        ScaledPageAttention(mode="cluster", engine={"backend": "card"})
    with pytest.raises(ValueError, match="unknown keys"):
        spa_engine.FrameEngine({"backend": "card", "bogus": 1})
    with pytest.raises(ValueError, match="engine backend"):
        spa_engine.FrameEngine({"backend": "fake"})


def test_head_images_are_placed_apart_and_descriptors_moved():
    d = sf.FrameDesc(cent_base=0, hdr_base=4096, key_base=8192, val_base=12288,
                     sink_base=16384, tail_base=20480, page_first=1, n_cand=3, n_tail=5,
                     kappa_q=1, kf=8, g=4, tiers=((4, 4, 3),))
    m = spa_engine._shift(d, 1 << 20)
    assert (m.cent_base, m.tail_base, m.n_cand) == (1 << 20, 20480 + (1 << 20), 3)


@pytest.mark.parametrize("dev", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_image_writers_agree_on_the_policys_images(qkv, dev):
    """The torch image writer (the engine's default) and the NumPy reference give the same
    bytes for the images the policy builds (``image="both"`` compares every one), and the
    run reports its host time by phase."""
    state = {"tensors": [], "calls": [], "d": 64}
    _runtime(state)
    qkv_d = tuple(t.to(dev) for t in qkv)
    ref, _ = run(qkv_d)
    out, st = run(qkv_d, engine={"backend": "card", "runtime": RT, "image": "both"})
    assert torch.equal(out, ref) and st["engine_mismatches"] == 0
    assert st["engine_images_compared"] == 2  # one attention call: one image per KV head
    out_np, _ = run(qkv_d, engine={"backend": "card", "runtime": RT, "image": "numpy"})
    assert torch.equal(out_np, ref)
    for k in spa_engine.WALL:
        assert st[f"engine_wall_{k}_s"] >= 0.0
    assert st["engine_wall_image_s"] > 0 and st["engine_rt_host_s"] == pytest.approx(0.002)
    with pytest.raises(ValueError, match="engine image"):
        spa_engine.FrameEngine({"backend": "card", "image": "gpu"})


def test_pack_frames_is_pack_frame_row_by_row():
    """The batched packer gives ``spa_frame.pack_frame``'s bytes for every frame and
    refuses what it refuses."""
    rng = np.random.default_rng(5)
    for g, d in ((4, 128), (3, 32), (1, 8)):
        descs, qs = [], []
        for i in range(40):
            nt = int(rng.integers(1, sf.MAX_TIERS + 1))
            tiers = tuple((int(rng.choice(sf.BITS)), int(rng.choice(sf.BITS)),
                           int(rng.integers(0, 1 << 16))) for _ in range(nt))
            descs.append(sf.FrameDesc(
                *(int(v) for v in rng.integers(0, 1 << 32, 6, dtype=np.int64)),
                page_first=int(rng.integers(0, 2)), n_cand=int(rng.integers(0, 1 << 16)),
                n_tail=int(rng.integers(0, 1 << 16)), kappa_q=int(rng.integers(0, 1 << 16)),
                kf=int(rng.integers(-128, 128)), g=g, tiers=tiers, dense=bool(i % 2),
                sink=bool(i % 3), levels=bool(i % 5), repr=("twos", "signmag")[i % 2]))
            qs.append(rng.integers(-127, 128, (g, d)))
        x = spa_engine.pack_frames(descs, np.stack(qs))
        for f in range(len(descs)):
            assert x[f].tobytes() == sf.pack_frame(descs[f], qs[f]), (g, f)
    good = descs[0]
    for bad in (dict(kf=128), dict(n_tail=1 << 16), dict(tiers=((3, 8, 1),)), dict(tiers=())):
        dd = dataclass_replace(good, **bad)
        with pytest.raises(ValueError):
            sf.pack_frame(dd, qs[0])
        with pytest.raises(ValueError):
            spa_engine.pack_frames([dd], np.stack([qs[0]]))
    with pytest.raises(ValueError):
        spa_engine.pack_frames([good], np.stack([qs[0] * 0 + 128]))


def test_dense_layers_measure_the_same_frames_in_the_dense_mode(qkv):
    """``dense_layers``: each call of the layer runs once more with DENSE = 1 (counts kept
    apart, sampled frames checked against the dense attend_frame); the model's output is
    the sparse engine's, unchanged."""
    state = {"tensors": [], "calls": [], "d": 64}
    _runtime(state)
    ref, _ = run(qkv)
    out, st = run(qkv, engine={"backend": "card", "runtime": RT, "dense_layers": [2],
                               "dense_check": 3})
    assert torch.equal(out, ref)
    assert len(state["calls"]) == 4  # two chunks, each sparse then dense
    assert st["engine_dense_calls"] == 2 and st["engine_dense_frames"] == 80
    assert st["engine_dense_checked"] == 6 and st["engine_dense_mismatches"] == 0
    assert st["engine_dense_cycles"] == 2 * 99 and st["engine_dense_paired_cycles"] == 2 * 99
    _, st2 = run(qkv, engine={"backend": "card", "runtime": RT, "dense_layers": [5]})
    assert st2["engine_dense_calls"] == 0 and len(state["calls"]) == 6


def test_engine_identity_and_paired_requests_reach_the_stats(qkv, monkeypatch):
    """Push 2, A1/A2: the policy's statistics name what ran (``engine_identity``, read when
    the session opened, through ``agentsparse.bridge.engine_run.identity``) and the sparse
    call's requests on the dense layers' frames (``engine_dense_paired_requests``), so
    ``asp results import`` makes the engine's records from the document alone."""
    engine_run = pytest.importorskip("agentsparse.bridge.engine_run")
    seen = []

    def fake_identity(backend, unit, options):
        seen.append((backend, unit, dict(options)))
        return {"backend": backend, "engine_unit": unit, "xclbin_sha256": "ab" * 32,
                "clk_mhz": "300"}

    monkeypatch.setattr(engine_run, "identity", fake_identity)
    state = {"tensors": [], "calls": [], "d": 64}
    _runtime(state)
    _, st = run(qkv, engine={"backend": "card", "runtime": RT, "dense_layers": [2],
                             "options": {"xclbin": "/x/op_krnl.xclbin"}})
    assert seen == [("card", "op_spa", {"xclbin": "/x/op_krnl.xclbin"})]  # once, at open
    assert st["engine_identity"] == {"backend": "card", "engine_unit": "op_spa",
                                     "xclbin_sha256": "ab" * 32, "clk_mhz": "300",
                                     "engine_domain_check": "none"}  # the fake has none
    assert st["engine_dense_paired_requests"] == 2 * 2  # two calls, 2 requests each

    def broken(backend, unit, options):
        raise OSError("no such bitstream")

    monkeypatch.setattr(engine_run, "identity", broken)
    _, st = run(qkv, engine={"backend": "card", "runtime": RT})
    assert st["engine_identity"]["identity_error"] == "OSError: no such bitstream"
    assert st["engine_frames"] == 80  # provenance never stops the run


def test_identity_names_the_bitstream_the_runtime_took_from_its_environment(monkeypatch):
    """A review found: ``engine_run.identity`` reads only the options it is given (an
    import never reads the importer's ``ASP_OP_XCLBIN``), so the engine, whose runtime does
    fall back to it, names that bitstream in the options it passes."""
    from tmi_studies.units.spa_engine import FrameEngine

    monkeypatch.setenv("ASP_OP_XCLBIN", "/env/op_krnl.xclbin")
    card = FrameEngine({"backend": "card"})
    assert card.identity_options() == {"xclbin": "/env/op_krnl.xclbin"}
    named = FrameEngine({"backend": "card", "options": {"xclbin": "/given.xclbin"}})
    assert named.identity_options() == {"xclbin": "/given.xclbin"}
    assert FrameEngine({"backend": "fastsim"}).identity_options() == {}


def forward(qkv, layers, n_fwd=2, **cfg):
    """``n_fwd`` forwards of a model of ``layers`` layers, each layer its own policy (all
    sharing one engine, as an injected model's do); the outputs per forward and layer."""
    q, k, v, mask = qkv
    pols = []
    for layer in range(layers):
        mod = SimpleNamespace(num_key_value_groups=4, training=False, layer_idx=layer)
        p = ScaledPageAttention(**{**CFG, **cfg})
        p.prepare(mod)
        pols.append((mod, p))
    outs = []
    try:
        for i in range(n_fwd):
            for layer, (mod, p) in enumerate(pols):
                # every layer its own queries (layer l's depend on layer l-1's in a model)
                qq = q * (1 + 0.1 * layer) + 0.05 * i
                outs.append(p.attention(mod, qq, k, v, mask, scaling=0.125)[0])
        st = pols[0][1].stats()
    finally:
        for mod, p in pols:
            p.restore(mod)
    return outs, st, [p for _, p in pols]


def test_one_engine_call_per_forward(qkv):
    """``batch="forward"``: the frames of every layer of a forward in one unit call over
    one packed region; the same integers and model output as one call per policy call."""
    state = {"tensors": [], "calls": [], "d": 64}
    _runtime(state)
    ref, _, _ = forward(qkv, 2)
    eng = {"backend": "card", "runtime": RT, "check": "full"}
    per, st_l, _ = forward(qkv, 2, engine={**eng, "check": "policy"})
    n_layer_calls = len(state["calls"])
    assert n_layer_calls == 2 * 2 * 2  # two forwards, two layers, two chunks each
    state["calls"].clear()
    seen = []
    orig = spa_engine.FrameEngine._run

    def spy(self, layer, call, images, frames, groups, dense=False, layers=None):
        seen.append((dict(images), list(frames), layers))
        return orig(self, layer, call, images, frames, groups, dense, layers)

    spa_engine.FrameEngine._run = spy
    try:
        fwd, st_f, _ = forward(qkv, 2, engine={**eng, "batch": "forward"})
    finally:
        spa_engine.FrameEngine._run = orig
    assert all(torch.equal(a, b) for a, b in zip(ref, per, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(ref, fwd, strict=True))
    assert [c["frames"] for c in state["calls"]] == [2 * 80, 2 * 80]  # one call a forward
    assert st_f["engine_calls"] == 2 and st_l["engine_calls"] == 8
    assert st_f["engine_policy_calls"] == st_l["engine_policy_calls"] == 8
    assert st_f["engine_frames"] == st_l["engine_frames"] == 320
    assert st_f["engine_golden_checked"] == 320 and st_f["engine_mismatches"] == 0
    images, frames, layers = seen[0]
    assert layers == [0, 1] and {k[0] for k in images} == {0, 1}
    # the region sent is units.spa_pack's packing of the forward's images
    from tmi_studies.units import spa_pack as pk

    pack = pk.pack_kv_images(images)
    assert pk.check_packed(pack) == []
    assert state["calls"][0]["img"][0] >= pack.nbytes
    assert st_f["engine_image_bytes"] == 2 * sum(sf._up(len(i.data), 4096)
                                                 for i in images.values())


def test_a_full_region_falls_back_to_groups_of_layers(qkv):
    state = {"tensors": [], "calls": [], "d": 64}
    _runtime(state)
    ref, _, _ = forward(qkv, 3, n_fwd=1)
    _, _, pols = forward(qkv, 1, n_fwd=1, engine={"backend": "card", "runtime": RT,
                                                   "check": "policy"})
    one = state["calls"][0]["img"][0]  # one layer's images (both KV heads)
    state["calls"].clear()
    out, st, _ = forward(qkv, 3, n_fwd=2, engine={"backend": "card", "runtime": RT,
                                                  "batch": "forward", "capacity": 2 * one,
                                                  "check": "policy"})
    assert all(torch.equal(a, b) for a, b in zip(ref, out[:3], strict=True))
    # per forward: layers 0-1, then 2 (the forward's end), never across two forwards
    assert [c["frames"] for c in state["calls"]] == [2 * 80, 80, 2 * 80, 80]
    assert st["engine_calls"] == 4 and st["engine_mismatches"] == 0


def test_a_forward_mismatch_raises_at_the_end_of_the_forward(qkv):
    state = {"tensors": [], "calls": [], "d": 64, "corrupt": True}
    _runtime(state)
    with pytest.raises(spa_engine.EngineError, match="layer 0 call 1 KV head 0 row"):
        forward(qkv, 2, n_fwd=1, engine={"backend": "card", "runtime": RT, "batch": "forward"})
    assert len(state["calls"]) == 1
    with pytest.raises(ValueError, match="engine batch"):
        spa_engine.FrameEngine({"backend": "card", "batch": "token"})


def test_dense_layers_in_a_forward_call(qkv):
    state = {"tensors": [], "calls": [], "d": 64}
    _runtime(state)
    ref, _, _ = forward(qkv, 3, n_fwd=1)
    out, st, _ = forward(qkv, 3, n_fwd=1, engine={"backend": "card", "runtime": RT,
                                                  "batch": "forward", "dense_layers": [1],
                                                  "check": "policy"})
    assert all(torch.equal(a, b) for a, b in zip(ref, out, strict=True))
    assert [c["frames"] for c in state["calls"]] == [240, 80]  # the forward, layer 1 dense
    assert st["engine_dense_calls"] == 1 and st["engine_dense_frames"] == 80
    assert st["engine_dense_mismatches"] == 0
    # one call for every layer gives no sparse counts of layer 1's frames
    # alone: they are missing, never 0 (the dense side is known)
    assert not {k for k in st if k.startswith("engine_dense_paired_")}
    assert st["engine_dense_cycles"] == 99


def test_forward_boundaries_follow_the_injected_layers(qkv):
    """A forward ends when every layer whose policy was injected (``prepare``) has finished
    its call: a policy built but never injected (a spec validated) does not hold the call
    back, and a forward that does not reach every layer is sent when a layer starts its
    next call."""
    state = {"tensors": [], "calls": [], "d": 64}
    _runtime(state)
    eng = {"backend": "card", "runtime": RT, "batch": "forward", "check": "policy"}
    stray = ScaledPageAttention(**{**CFG, "engine": eng})  # built, never prepared
    assert stray._engine is None and spa_engine._POOL == {}  # validation holds no engine
    try:
        forward(qkv, 2, n_fwd=2, engine=eng)
        assert [c["frames"] for c in state["calls"]] == [160, 160]
        state["calls"].clear()
        q, k, v, mask = qkv
        pols = []
        for layer in range(2):
            mod = SimpleNamespace(num_key_value_groups=4, training=False, layer_idx=layer)
            p = ScaledPageAttention(**{**CFG, "engine": eng})
            p.prepare(mod)
            pols.append((mod, p))
        try:
            mod, p = pols[0]  # only layer 0 runs, twice
            p.attention(mod, q, k, v, mask, scaling=0.125)
            assert state["calls"] == []
            p.attention(mod, q, k, v, mask, scaling=0.125)
            assert [c["frames"] for c in state["calls"]] == [80]
        finally:
            for mod, p in pols:
                p.restore(mod)
        assert [c["frames"] for c in state["calls"]] == [80, 80]
    finally:
        spa_engine.release(stray._engine_key)


def test_a_region_the_runtime_refuses_goes_in_halves(qkv):
    """The runtime refuses a call whose memory does not fit (before staging anything): the
    forward's kept policy calls go in two halves, split between policy calls."""
    state = {"tensors": [], "calls": [], "d": 64}
    _runtime(state)
    ref, _, _ = forward(qkv, 3, n_fwd=1)
    forward(qkv, 1, n_fwd=1, engine={"backend": "card", "runtime": RT, "check": "policy"})
    one = state["calls"][0]["img"][0]
    state["calls"].clear()
    state["max_img"] = 2 * one
    out, st, _ = forward(qkv, 3, n_fwd=1, engine={"backend": "card", "runtime": RT,
                                                  "batch": "forward", "check": "policy"})
    assert all(torch.equal(a, b) for a, b in zip(ref, out, strict=True))
    assert [c["frames"] for c in state["calls"]] == [160, 80]  # layers 0-1, then 2
    assert st["engine_fit_splits"] == 1 and st["engine_calls"] == 2
    state["max_img"] = one // 2  # not even one layer fits: the refusal is raised
    with pytest.raises(spa_engine.EngineError, match="does not fit"):
        forward(qkv, 1, n_fwd=1, engine={"backend": "card", "runtime": RT, "batch": "forward",
                                         "check": "policy"})


# ------------------------------------------------ regression tests from an outside review
def test_a_validated_spec_holds_no_engine_and_each_run_counts_its_own_frames(qkv):
    """Validating a spec builds its policy; it must not keep the engine, or
    a later run of the process with the same engine table gets the same object and adds its
    counts to the earlier run's (80 frames, then 160). Expected: 40 sparse rows (the CFG's
    ``sparse_tail``) of 2 KV heads = 80 frames in each run, the pool empty afterwards."""
    from torch_model_injector.spec import parse_spec

    state = {"tensors": [], "calls": [], "d": 64}
    _runtime(state)
    eng = {"backend": "card", "runtime": RT, "check": "full"}
    for budget in (8, 12):  # a sweep validates every spec before the first run
        parse_spec({"policy": "scaled_page_attention",
                    "config": {**CFG, "budget": budget, "engine": eng}})
    assert spa_engine._POOL == {}
    _, st1 = run(qkv, engine=eng)
    _, st2 = run(qkv, engine=eng, budget=12)
    assert st1["engine_frames"] == st2["engine_frames"] == 80
    assert st1["engine_calls"] == st2["engine_calls"] == 2
    assert st1["engine_frames_sent"] == st2["engine_frames_sent"] == 80
    assert st1["engine_run_id"] != st2["engine_run_id"]
    assert spa_engine._POOL == {}


def test_a_failed_last_call_still_gives_the_engine_back(qkv):
    """A forward's kept frames are sent at ``restore``; when that call fails the policy
    still gives the engine back, so the next run does not inherit it."""
    state = {"tensors": [], "calls": [], "d": 64, "corrupt": True}
    _runtime(state)
    q, k, v, mask = qkv
    eng = {"backend": "card", "runtime": RT, "batch": "forward"}
    pols = []
    for layer in range(2):
        mod = SimpleNamespace(num_key_value_groups=4, training=False, layer_idx=layer)
        p = ScaledPageAttention(**{**CFG, "engine": eng})
        p.prepare(mod)
        pols.append((mod, p))
    pols[0][1].attention(pols[0][0], q, k, v, mask, scaling=0.125)  # kept, not sent
    with pytest.raises(spa_engine.EngineError, match="differs"):
        pols[0][1].restore(pols[0][0])
    pols[1][1].restore(pols[1][0])
    assert spa_engine._POOL == {} and state["closed"]


def test_an_engine_policy_used_before_prepare_refuses():
    """Its frames would silently not reach the engine: it raises instead."""
    q = torch.zeros(1, 8, 4, 64)
    k = v = torch.zeros(1, 2, 4, 64)
    p = ScaledPageAttention(**{**CFG, "engine": {"backend": "card", "runtime": RT}})
    with pytest.raises(RuntimeError, match="before prepare"):
        p.attention(MOD, q, k, v, None, scaling=0.125)


def _captured(qkv):
    """One policy call's images and frames (layer mode), as the engine receives them."""
    state = {"tensors": [], "calls": [], "d": 64}
    _runtime(state)
    seen = []
    orig = spa_engine.FrameEngine._run

    def spy(self, layer, call, images, frames, groups, dense=False, layers=None):
        seen.append((dict(images), list(frames), groups))
        return orig(self, layer, call, images, frames, groups, dense, layers)

    spa_engine.FrameEngine._run = spy
    try:
        run(qkv, engine={"backend": "card", "runtime": RT, "check": "policy"})
    finally:
        spa_engine.FrameEngine._run = orig
    return seen[0]


def _one(frame, **desc):
    """``frame`` with descriptor fields changed (``g``: queries of that many rows)."""
    d = dataclass_replace(frame.desc, **desc)
    q = frame.q if d.g == frame.q.shape[0] else np.zeros((d.g, frame.q.shape[1]), np.int64)
    return dataclass_replace(frame, desc=d, q=q)


@pytest.mark.parametrize(("change", "why"), [
    (dict(g=CONTRACT_LIMITS["G_MAX"] + 1), "G_MAX"),
    (dict(kf=CONTRACT_LIMITS["KF_MIN"] - 1), "KF_MIN"),
    (dict(n_cand=CONTRACT_LIMITS["N_CAND_MAX"] + 1, tiers=((8, 8, 1),), dense=False),
     "N_CAND_MAX"),
    (dict(n_tail=LAST_SAFE_TAIL + 1), "tail counter"),
])
def test_a_frame_outside_the_linked_units_domain_is_refused_before_the_call(qkv, change, why):
    """The host refusals that exist because legal descriptors hung the
    linked engines; each one at its contract limit + 1 stops the call before anything
    reaches the runtime."""
    images, frames, groups = _captured(qkv)
    state = {"tensors": [], "calls": [], "d": 64}
    _runtime(state)
    eng = spa_engine.FrameEngine({"backend": "card", "runtime": RT})
    bad = _one(frames[0], **change)
    with pytest.raises(spa_engine.EngineError, match=f"refused on the host.*{why}"):
        eng.run(0, 1, images, [bad], bad.desc.g)
    assert state["calls"] == []
    with pytest.raises(ValueError, match="g in 1..255"):  # g = 0 (it hung the engine):
        eng.run(0, 1, images, [_one(frames[0], g=0)], 0)  # the packer refuses it first
    assert state["calls"] == []


@pytest.mark.parametrize("change", [
    dict(g=CONTRACT_LIMITS["G_MAX"]), dict(kf=CONTRACT_LIMITS["KF_MIN"]),
    dict(n_cand=CONTRACT_LIMITS["N_CAND_MAX"], tiers=((8, 8, 1),), dense=False),
    dict(n_cand=CONTRACT_LIMITS["N_CAND_MAX"] + 1, dense=True),  # not ranked: any n_cand
    dict(n_tail=LAST_SAFE_TAIL),
])
def test_a_frame_at_the_contract_limit_is_accepted(qkv, change):
    images, frames, _ = _captured(qkv)
    eng = spa_engine.FrameEngine({"backend": "card", "runtime": RT})
    eng._open()
    assert eng.refusal(_one(frames[0], **change).desc, b"", 1 << 20) is None


def test_the_units_own_domain_check_refuses_on_the_host(qkv):
    """The descriptor module's ``frame_check`` (contract section 5: ``spa_check``) sees each
    frame's packed row and the image's bytes; its reason stops the call."""
    images, frames, groups = _captured(qkv)
    seen = []
    mod = types.ModuleType("tmi_test_spa_descriptor")
    mod.frame_check = lambda row, img_bytes: seen.append((len(row), img_bytes)) or "align"
    sys.modules[mod.__name__] = mod
    state = {"tensors": [], "calls": [], "d": 64, "golden": f"{mod.__name__}:golden"}
    _runtime(state)
    eng = spa_engine.FrameEngine({"backend": "card", "runtime": RT})
    with pytest.raises(spa_engine.EngineError, match="the unit's frame_check: align"):
        eng.run(0, 1, images, frames[:1], groups)
    assert state["calls"] == []
    img = sf._up(len(images[frames[0].kv_head].data), sf.REGION_ALIGN)
    assert seen == [(sf.DESC_BYTES + sf._up(groups * 64, sf.BEAT),
                     sum(sf._up(len(i.data), sf.REGION_ALIGN) for i in images.values()))]
    assert img > 0


@pytest.mark.parametrize(("sim", "ok"), [("all", True), (None, False), (3, False)])
def test_a_simulation_must_say_it_simulated_every_frame(qkv, sim, ok):
    """On sim/fastsim the runtime judges each simulated frame; the host
    counts them golden-checked only when the runtime names every frame of the call
    (``frames_simulated``); a runtime that names none or fewer did not judge them all."""
    state = {"tensors": [], "calls": [], "d": 64, "frames_simulated": sim}
    _runtime(state)
    if ok:
        _, st = run(qkv, engine={"backend": "fastsim", "runtime": RT, "check": "full"})
        assert st["engine_golden_checked"] == st["engine_frames"] == 80
    else:
        with pytest.raises(spa_engine.EngineError, match="simulated"):
            run(qkv, engine={"backend": "fastsim", "runtime": RT, "check": "full"})


def test_a_wrong_dense_mode_frame_raises(qkv):
    """The sampled dense frames are compared with attend_frame of the
    dense descriptor; a dense output that differs raises."""
    state = {"tensors": [], "calls": [], "d": 64, "corrupt_dense": True}
    _runtime(state)
    with pytest.raises(spa_engine.EngineError, match="dense card output differs"):
        run(qkv, engine={"backend": "card", "runtime": RT, "dense_layers": [2]})


def test_pack_frames_refuses_a_base_the_reference_refuses():
    """A base above 32 bits is refused as ``pack_frame`` refuses it (a
    ``<u4`` field would wrap it to another address)."""
    import struct

    d = sf.FrameDesc(cent_base=(1 << 32) + 4096, hdr_base=0, key_base=0, val_base=0,
                     sink_base=0, tail_base=0, page_first=0, n_cand=1, n_tail=1, kappa_q=1,
                     kf=0, g=1, tiers=((8, 8, 1),))
    q = np.zeros((1, 8), np.int64)
    with pytest.raises(struct.error):
        sf.pack_frame(d, q)
    with pytest.raises(ValueError, match="u32"):
        spa_engine.pack_frames([d], q[None])
    ok = dataclass_replace(d, cent_base=(1 << 32) - 32)
    assert spa_engine.pack_frames([ok], q[None])[0].tobytes() == sf.pack_frame(ok, q)
    with pytest.raises(ValueError, match="capacity"):
        spa_engine.FrameEngine({"backend": "card", "capacity": (1 << 32) + 4096})


def test_the_engine_region_is_spa_packs_layout(qkv):
    """The engine places the images at ``units.spa_pack``'s offsets (one
    layout), and the operand it sends holds the packed region byte for byte."""
    from tmi_studies.units import spa_pack as pk

    images, frames, _ = _captured(qkv)
    place = spa_engine.FrameEngine.placement(SimpleNamespace(), images, frames)
    pack = pk.pack_kv_images(images)
    assert place["offs"][0] == pack.offsets
    assert place["total"][0] == sf._up(pack.nbytes, sf.REGION_ALIGN)


def test_a_bare_unit_name_is_identified_by_the_study_the_runtime_resolved(qkv, monkeypatch,
                                                                          tmp_path):
    """``unit="op_spa"`` (the default) gave no unit study in the identity;
    when the runtime resolves it to a study's unit (``unit_info``'s ``study``), the identity
    is read for ``"<study>::op_spa"`` and still names the unit as the run gave it."""
    engine_run = pytest.importorskip("agentsparse.bridge.engine_run")
    seen = []
    monkeypatch.setattr(engine_run, "identity", lambda b, u, o: seen.append(u) or
                        {"backend": b, "engine_unit": u, "unit_study": "x"})
    state = {"tensors": [], "calls": [], "d": 64, "frames_simulated": "all"}
    m = _runtime(state)
    m.unit_info = lambda unit, xclbin=None: {"params": dict(CONTRACT_LIMITS), "golden": None,
                                             "study": str(tmp_path)}
    _, st = run(qkv, engine={"backend": "fastsim", "runtime": RT})
    assert seen == [f"{tmp_path}::op_spa"]
    assert st["engine_identity"]["engine_unit"] == "op_spa"
    seen.clear()
    run(qkv, engine={"backend": "card", "runtime": RT})  # the bitstream names its study
    assert seen == ["op_spa"]


def test_a_session_close_that_raises_still_gives_the_engine_back(qkv, monkeypatch):
    """Closing the engine's session at ``restore`` raises once; the pool
    entry is still released, and the next run of the process starts clean (its own 80
    frames, the guard satisfied)."""
    from torch_model_injector.eval.evaluator import engine_count_errors

    state = {"tensors": [], "calls": [], "d": 64}
    _runtime(state)
    orig, fails = _Session.close, {"n": 1}

    def bad_close(self):
        if fails["n"]:
            fails["n"] -= 1
            raise RuntimeError("close failed")
        orig(self)

    monkeypatch.setattr(_Session, "close", bad_close)
    eng = {"backend": "card", "runtime": RT, "check": "policy"}
    with pytest.raises(RuntimeError, match="close failed"):
        run(qkv, engine=eng)
    assert spa_engine._POOL == {}
    _, st = run(qkv, engine=eng)
    assert st["engine_frames"] == st["engine_frames_sent"] == 80
    assert engine_count_errors({"l": {"stats": st}}) == []
    assert spa_engine._POOL == {}


def test_a_policy_prepared_again_counts_only_its_new_run(qkv):
    """A policy object injected a second time (restore, then
    prepare) starts its own frame count with the new engine."""
    state = {"tensors": [], "calls": [], "d": 64}
    _runtime(state)
    q, k, v, mask = qkv
    p = ScaledPageAttention(**{**CFG, "engine": {"backend": "card", "runtime": RT}})
    for _ in range(2):
        p.prepare(MOD)
        try:
            p.attention(MOD, q, k, v, mask, scaling=0.125)
            st = p.stats()
        finally:
            p.restore(MOD)
        assert st["engine_frames"] == st["engine_frames_sent"] == 80


def test_two_clauses_with_different_engine_tables_are_two_engines_and_refused(qkv):
    """Two clauses whose engine tables differ get two engines; the
    document would name one (the bridge reads one engine per document), so the write-time
    check refuses it."""
    from torch_model_injector.eval.evaluator import engine_count_errors

    state = {"tensors": [], "calls": [], "d": 64}
    _runtime(state)
    q, k, v, mask = qkv
    pols = []
    for layer, check in enumerate(("policy", "full")):
        mod = SimpleNamespace(num_key_value_groups=4, training=False, layer_idx=layer)
        p = ScaledPageAttention(**{**CFG, "engine": {"backend": "card", "runtime": RT,
                                                       "check": check}})
        p.prepare(mod)
        pols.append((mod, p))
    try:
        for mod, p in pols:
            p.attention(mod, q, k, v, mask, scaling=0.125)
        per = {f"l{i}": {"stats": p.stats()} for i, (_, p) in enumerate(pols)}
    finally:
        for mod, p in pols:
            p.restore(mod)
    assert len({e["stats"]["engine_run_id"] for e in per.values()}) == 2
    (why,) = engine_count_errors(per)
    assert "one engine per document" in why


def test_a_forward_of_layers_with_different_g_goes_in_one_call_per_g(qkv):
    """``G`` is a per-call parameter of the unit, so a forward whose
    layers have different query heads per KV head is sent as one call per ``G``, never one
    call of mixed frames."""
    state = {"tensors": [], "calls": [], "d": 64}
    _runtime(state)
    q, k, v, mask = qkv
    eng = {"backend": "card", "runtime": RT, "batch": "forward", "check": "policy"}
    pols = []
    for layer, groups in enumerate((4, 2)):
        mod = SimpleNamespace(num_key_value_groups=groups, training=False, layer_idx=layer)
        p = ScaledPageAttention(**{**CFG, "engine": eng})
        p.prepare(mod)
        pols.append((mod, p, q[:, :2 * groups]))
    try:
        for mod, p, qq in pols:
            p.attention(mod, qq, k, v, mask, scaling=0.125)
    finally:
        for mod, p, _ in pols:
            p.restore(mod)
    assert [(c["frames"], c["G"]) for c in state["calls"]] == [(80, 4), (80, 2)]


def test_a_unit_without_its_domain_check_or_limits_is_recorded_and_warned(qkv, capsys):
    """When the unit has no ``frame_check`` or ``unit_info`` lacks the
    limits the host refuses frames by, the run records it (``engine_domain_check: none``,
    ``engine_limits_missing``) and says so."""
    state = {"tensors": [], "calls": [], "d": 64}
    m = _runtime(state)
    m.unit_info = lambda unit, xclbin=None: {"params": {"G_MAX": 4}, "golden": None}
    _, st = run(qkv, engine={"backend": "card", "runtime": RT})
    ident = st["engine_identity"]
    assert ident["engine_domain_check"] == "none"
    assert ident["engine_limits_missing"] == "N_CAND_MAX,KF_MIN"
    err = capsys.readouterr().err
    assert "without the unit's frame_check" in err and "N_CAND_MAX, KF_MIN" in err
    mod = types.ModuleType("tmi_test_spa_descriptor_ok")
    mod.frame_check = lambda row, img_bytes: None
    sys.modules[mod.__name__] = mod
    m.unit_info = lambda unit, xclbin=None: {"params": dict(CONTRACT_LIMITS),
                                             "golden": f"{mod.__name__}:golden"}
    _, st = run(qkv, engine={"backend": "card", "runtime": RT})
    assert st["engine_identity"]["engine_domain_check"] == "frame_check"
    assert "engine_limits_missing" not in st["engine_identity"]
    assert "without" not in capsys.readouterr().err
