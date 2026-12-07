"""Operator-frame captures written by scaled_page_attention (change request 27 of the
workspace notes, as built on the fused-frame seam): ``capture={"dir", "unit" | "operator",
"layers", "rows", "kv_heads"}`` writes one capture per layer and call, one group per KV
head (its resident KV image), the expected words from the policy's own integers."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tmi_studies import frames as fr
from tmi_studies.scaled_page import ScaledPageAttention
from tmi_studies.units import spa_frame as sf

opframes = pytest.importorskip("agentsparse.bridge.opframes",
                               reason="the capture writer needs agentsparse on PYTHONPATH")

L = 320
MOD = SimpleNamespace(num_key_value_groups=4, training=False, layer_idx=3)
CFG = dict(mode="cluster", centroid="int8", prefill="dense", sparse_tail=48, q_chunk=16,
           cluster_at="prefill", tiers="8:1,4:65536", budget=8, key_levels="page",
           repr="signmag", softmax="frame")


@pytest.fixture(scope="module")
def qkv():
    g = torch.Generator().manual_seed(7)
    q = torch.randn(1, 8, L, 64, generator=g)
    k = torch.randn(1, 2, L, 64, generator=g) + 0.5 * torch.randn(1, 2, 1, 64, generator=g)
    v = torch.randn(1, 2, L, 64, generator=g)
    mask = torch.full((L, L), torch.finfo(torch.float32).min).triu(1)[None, None]
    return q, k, v, mask


def _run(qkv, calls=1, **cfg):
    q, k, v, mask = qkv
    p = ScaledPageAttention(**{**CFG, **cfg})
    seen: list[sf.Frame] = []
    p.frame_hook = seen.append
    p.prepare(MOD)
    try:
        for _ in range(calls):
            p.attention(MOD, q, k, v, mask, scaling=0.125)
    finally:
        p.restore(MOD)
    return seen


def test_opframes_calls_carry_the_call_and_the_selection(qkv) -> None:
    seen = _run(qkv)
    calls = fr.opframes_calls(seen[:5])
    f0 = calls[0]["frames"][0]
    assert f0["call"] == 1 and f0["head"] == 0
    r = seen[0].run()
    assert f0["selected"] == [list(s) for s in r.selected]
    assert fr.params_of(seen)["PAD_PCT"] == 50


def test_capture_writes_one_file_per_layer_and_call(qkv, tmp_path) -> None:
    seen = _run(qkv, calls=2, capture={"dir": str(tmp_path), "unit": "eng", "rows": 5,
                                       "layers": [3]})
    files = sorted(p.name for p in tmp_path.glob("*.frames.json"))
    assert files == ["L03_c001.frames.json", "L03_c002.frames.json"]
    cap = opframes.read(tmp_path / "L03_c002")
    assert cap.unit == "eng" and len(cap.calls()) == 2  # one group per KV head
    assert cap.manifest["params"]["D"] == 64 and cap.manifest["params"]["PAD_PCT"] == 50
    # operator-frames 1.1: the stored representation and key levels are the frames' data,
    # not build parameters (a study parameter named REPR cannot collide); G per call
    assert cap.version == "1.1" and set(cap.frame_params) == {"REPR", "LEVELS"}
    assert "REPR" not in cap.build_params and "G" not in cap.build_params
    assert cap.call(0).params["G"] == 4
    assert cap.manifest["provenance"]["policy"] == "scaled_page_attention"
    by_key = {(f.kv_head, f.step, f.call): f for f in seen}
    rows = set()
    for k in range(len(cap.calls())):
        call = cap.call(k)
        img = call.operands[1]
        assert len(call.frames) == 5
        for j, meta in enumerate(call.frames):
            assert meta["layer"] == 3 and meta["call"] == 2
            f = by_key[(meta["head"], meta["step"], 2)]
            rows.add(meta["step"])
            # expected: the policy's integers, not a recomputation
            acc, den = sf.parse_out(call.expected[j].tobytes(), 4, f.image.params)
            assert np.array_equal(acc, f.acc) and np.array_equal(den, f.den)
            r = sf.attend_frame(*sf.parse_frame(call.operands[0][j].tobytes(), 64),
                                bytes(img), f.image.params)
            assert np.array_equal(r.acc, f.acc) and np.array_equal(r.den, f.den)
            # reads: the trace of the frame, summing to its bytes
            assert int(cap.reads(call.first + j)["bytes"].sum()) == r.bytes_read
            assert meta["requests"] == len(sf.requests(r.trace))
    assert max(rows) == L - 1  # the last row is always kept


def test_capture_filters_layers_and_heads(qkv, tmp_path) -> None:
    _run(qkv, capture={"dir": str(tmp_path), "unit": "eng", "layers": [5]})
    assert not list(tmp_path.glob("*"))
    _run(qkv, capture={"dir": str(tmp_path), "unit": "eng", "kv_heads": [1], "rows": 2})
    cap = opframes.read(tmp_path / "L03_c001")
    assert len(cap.calls()) == 1 and {f["head"] for f in cap.manifest["frames"]} == {1}


def test_capture_options_are_checked(tmp_path, monkeypatch) -> None:
    with pytest.raises(ValueError, match="softmax='frame'"):
        ScaledPageAttention(**{**CFG, "softmax": "float"}, capture={"dir": "x", "unit": "u"})
    with pytest.raises(ValueError, match="dir"):
        ScaledPageAttention(**CFG, capture={"unit": "u"})
    with pytest.raises(ValueError, match="unknown"):
        ScaledPageAttention(**CFG, capture={"dir": "x", "unit": "u", "frames": 3})
    # "operator": a study unit, resolved through the hardware framework's registry
    seen = {}

    def fake(ref):
        seen["ref"] = ref
        return "op_x", {"unit": "op_x", "golden": "m:f", "operands": [], "out": {}}

    monkeypatch.setattr(fr, "operator_unit", fake)
    p = ScaledPageAttention(**CFG, capture={"dir": str(tmp_path), "operator": "st::op_x"})
    assert seen["ref"] == "st::op_x" and p._capture.unit == "op_x"
