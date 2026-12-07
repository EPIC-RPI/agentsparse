"""scaled_page_attention with softmax="frame": the policy's integers are the fused frame's
(``units.spa_frame.attend_frame`` from the KV image alone), and the export seam."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tmi_studies.frames import clustered_frame_spec, collect_frames, opframes_calls, params_of
from tmi_studies.scaled_page import ScaledPageAttention
from tmi_studies.units import spa_frame as sf
from torch import nn

from torch_model_injector.attention import POLICY_ATTR

L = 480
MOD = SimpleNamespace(num_key_value_groups=4, training=False, layer_idx=3)
BASE = dict(mode="cluster", centroid="int8", prefill="dense", sparse_tail=80, q_chunk=32,
            cluster_at="prefill")
CFGS = [dict(tiers="8:1,4:65536", budget=8, key_levels="page", repr="signmag"),
        dict(tiers="4:65536", budget=6, key_levels="page"),
        dict(tiers="8:2,6:1,2:3", key_levels="page"),
        dict(tiers="8:2,4:4")]


@pytest.fixture(scope="module")
def qkv():
    g = torch.Generator().manual_seed(5)
    q = torch.randn(1, 8, L, 64, generator=g)
    k = torch.randn(1, 2, L, 64, generator=g) + 0.5 * torch.randn(1, 2, 1, 64, generator=g)
    v = torch.randn(1, 2, L, 64, generator=g)
    mask = torch.full((L, L), torch.finfo(torch.float32).min).triu(1)[None, None]
    return q, k, v, mask


def run(qkv, hook=None, **cfg):
    q, k, v, mask = qkv
    p = ScaledPageAttention(**{**BASE, **cfg})
    p.frame_hook = hook
    p.prepare(MOD)
    try:
        out, _ = p.attention(MOD, q, k, v, mask, scaling=0.125)
        return out, p.stats()
    finally:
        p.restore(MOD)


@pytest.mark.parametrize("cfg", CFGS)
def test_every_frame_is_attend_frame_from_the_image(qkv, cfg) -> None:
    frames: list[sf.Frame] = []
    out, st = run(qkv, frames.append, softmax="frame", check_rows=3, **cfg)
    assert st["checked_frames"] == 3 * 3 and st["check_mismatches"] == 0  # 3 chunks
    assert len(frames) == 80 * 2 and {f.layer for f in frames} == {3}
    res = [f.run() for f in frames]
    for f, r in zip(frames, res, strict=True):
        assert np.array_equal(r.acc, f.acc) and np.array_equal(r.den, f.den)
    # the selection did something: ranked rows, pages below 8 bits (tiers with them)
    assert all(r.ranked for r in res)
    assert all(any(kb < 8 for _, kb, _ in r.selected) for r in res)
    # bytes per frame from the traces are the policy's bytes per fetch
    assert np.mean([r.bytes_read for r in res]) == pytest.approx(st["bytes_per_fetch"])
    by = {}
    for r in res:
        for k, v in r.bytes_by().items():
            by[k] = by.get(k, 0) + v / len(res)
    assert by["cent"] == pytest.approx(st["meta_bytes_per_fetch"])
    # the output is the host's divide of the frame words
    f = frames[-1]
    o = f.acc / f.den[:, None] * f.sigma
    assert np.allclose(o, out[0, -1, list(f.heads)].numpy(), atol=1e-3)


def test_frame_softmax_is_close_to_the_float_softmax(qkv) -> None:
    cfg = CFGS[0]
    a, _ = run(qkv, softmax="frame", **cfg)
    b, sb = run(qkv, softmax="float", **cfg)
    assert sb["bytes_per_fetch"] > 0
    assert (a - b).abs().max() < 0.01 * b.abs().max()
    assert not torch.equal(a, b)


def test_frame_softmax_is_causal(qkv) -> None:
    q, k, v, mask = qkv
    cfg = dict(softmax="frame", **CFGS[0])
    out, _ = run(qkv, **cfg)
    t0 = L - 30
    k2, v2 = k.clone(), v.clone()
    k2[:, :, t0 + 1:] = -k2[:, :, t0 + 1:]
    v2[:, :, t0 + 1:] = -v2[:, :, t0 + 1:]
    out2, _ = run((q, k2, v2, mask), **cfg)
    assert torch.equal(out[:, :t0 + 1], out2[:, :t0 + 1])


def test_a_disagreeing_frame_stops_the_run(qkv, monkeypatch) -> None:
    orig = sf.Frame.run

    def wrong(self):
        r = orig(self)
        r.den = r.den + 1
        return r

    monkeypatch.setattr(sf.Frame, "run", wrong)
    with pytest.raises(RuntimeError, match="attend_frame"):
        run(qkv, softmax="frame", check_with="image", **CFGS[1])


def test_the_sampled_check_is_the_plain_tensor_golden(qkv, monkeypatch) -> None:
    """``check_with="torch"`` (the default): the sampled frames are recomputed by
    ``units.spa_golden_torch`` from the policy's tensors, no KV image is written for the
    check, and a disagreement stops the run."""
    from tmi_studies.units import spa_golden_torch as gt

    built = []
    orig_img = ScaledPageAttention._image

    def spy(self, g):
        built.append(g)
        return orig_img(self, g)

    monkeypatch.setattr(ScaledPageAttention, "_image", spy)
    out_t, st = run(qkv, softmax="frame", check_rows=4, **CFGS[0])
    assert st["checked_frames"] == 4 * 3 and st["check_mismatches"] == 0 and built == []
    out_i, st_i = run(qkv, softmax="frame", check_rows=4, check_with="image", **CFGS[0])
    assert torch.equal(out_t, out_i) and st_i["check_mismatches"] == 0 and built
    orig = gt.FrameHeads.attend

    def wrong(self, *a, **kw):
        o = orig(self, *a, **kw)
        o.den = o.den + 1
        return o

    monkeypatch.setattr(gt.FrameHeads, "attend", wrong)
    with pytest.raises(RuntimeError, match="spa_golden_torch"):
        run(qkv, softmax="frame", **CFGS[1])
    with pytest.raises(ValueError, match="check_with"):
        ScaledPageAttention(**{**BASE, "softmax": "frame", "check_with": "numpy"})


def test_frame_options_are_checked() -> None:
    for bad in (dict(mode="page"), dict(cluster_at="segment"), dict(centroid="float"),
                dict(gqa="per_head"), dict(zero_filter=True), dict(key_bits=4)):
        with pytest.raises(ValueError):
            ScaledPageAttention(**{**BASE, "softmax": "frame", **bad})
    p = ScaledPageAttention(**{**BASE, "softmax": "frame", "budget": 4})
    assert p.config["softmax"] == "frame" and p.config["exp_f"] == 6


class _Holder(nn.Module):
    def __init__(self, pol) -> None:
        super().__init__()
        self.attn = nn.Identity()
        setattr(self.attn, POLICY_ATTR, pol)


def test_collect_frames_and_the_capture_adapter(qkv) -> None:
    q, k, v, mask = qkv
    pol = ScaledPageAttention(**{**BASE, **CFGS[0], "softmax": "frame"})
    pol.prepare(MOD)
    model = _Holder(pol)
    try:
        with collect_frames(model, model_name="m", kv_heads={1}, limit=50) as frames:
            pol.attention(MOD, q, k, v, mask, scaling=0.125)
        assert pol.frame_hook is None
        with collect_frames(model, layers={7}) as none:
            pol.attention(MOD, q, k, v, mask, scaling=0.125)
    finally:
        pol.restore(MOD)
    assert len(frames) == 50 and {f.kv_head for f in frames} == {1} and not none
    assert frames[0].model == "m" and frames[0].heads == (4, 5, 6, 7)
    calls = opframes_calls(frames)
    assert len(calls) == 1  # one image per call and KV head
    assert sum(len(c["frames"]) for c in calls) == 50
    c = calls[0]
    assert c["stream"].dtype == np.uint8 and c["stream"].shape[1] == 64 + 4 * 64
    assert c["expected"].shape[1] == 4 * frames[0].image.params.out_bytes()
    img = c["resident"]["kv_image"]
    f0 = c["frames"][0]
    assert f0["layer"] == 3 and f0["head"] == 1 and f0["step"] == L - 80
    assert all(r["offset"] + r["bytes"] <= img.size for r in f0["reads"])
    desc, qq = sf.parse_frame(c["stream"][0].tobytes(), 64)
    assert np.array_equal(qq, frames[0].q) and desc == frames[0].desc
    acc, den = sf.parse_out(c["expected"][0].tobytes(), 4, frames[0].image.params)
    assert np.array_equal(acc, frames[0].acc) and np.array_equal(den, frames[0].den)
    assert params_of(frames) == {"T": 16, "D": 64, "G": 4, "EXP_W": 16, "EXP_F": 6,
                                 "PAD": 0.5, "PAD_PCT": 50, "REPR": "signmag", "LEVELS": 1}
    with pytest.raises(ValueError):
        collect_frames(nn.Linear(2, 2)).__enter__()


def test_spec_files_are_the_clustered_frame_spec() -> None:
    """``clustered_frame_spec`` against the frame specs the study ran (copied as the tests' own
    fixture, ``fixtures/frame_specs``, from the study's result directory; ``measured``:
    the measured cluster spec c016_u4lv), so the test does not read ``docs/results``."""
    d = Path(__file__).resolve().parent / "fixtures/frame_specs"
    want = {"f016_u4lv": (16, "u4lv"), "f016_t84lv": (16, "t84lv16"),
            "f032_u4lv": (32, "u4lv"), "f032_t84lv": (32, "t84lv32")}
    assert sorted(p.stem for p in d.glob("*.json")) == sorted(want)
    for name, (b, al) in want.items():
        assert json.loads((d / f"{name}.json").read_text()) == clustered_frame_spec(b, al)
    # the configuration is the measured c016_u4lv with the frame softmax (and nothing else)
    meas = json.loads((d / "measured/c016_u4lv.json").read_text())
    got = clustered_frame_spec(16, "u4lv")
    assert {k: v for k, v in got["config"].items() if k != "softmax"} == meas["config"]
    ScaledPageAttention(**{k: v for k, v in got["config"].items() if k != "calib"})


def test_packed_calls_put_a_tokens_layers_in_one_region(qkv) -> None:
    """``frames.packed_calls``: the frames of several layers over one packed region per
    call, descriptors moved to each image's offset, every frame attend_frame's from the
    region; a capacity below the whole splits into groups of consecutive images."""
    import dataclasses

    from tmi_studies.frames import packed_calls
    from tmi_studies.units import spa_pack as pk

    frames: list[sf.Frame] = []
    run(qkv, frames.append, softmax="frame", **CFGS[0])
    frames = [f for f in frames if f.step == frames[-1].step]  # one decode row: 2 heads
    frames += [dataclasses.replace(f, layer=f.layer + 1) for f in frames]  # a second layer
    calls = packed_calls(frames)
    assert len(calls) == 1 and len(calls[0]["stream"]) == 4
    reg = calls[0]["resident"]["kv_image"]
    offs = [fr["image_offset"] for fr in calls[0]["frames"]]
    assert offs[0] == 0 and offs == sorted(offs) and len(set(offs)) == 4
    for row, fr, f in zip(calls[0]["stream"], calls[0]["frames"],
                          sorted(frames, key=lambda f: (f.layer, f.kv_head)), strict=True):
        desc, q = sf.parse_frame(row.tobytes(), 64)
        assert desc == pk.shift_desc(f.desc, fr["image_offset"])
        r = sf.attend_frame(desc, q, reg.tobytes(), f.image.params)
        assert np.array_equal(r.acc, f.acc) and np.array_equal(r.den, f.den)
        o = fr["image_offset"]
        assert reg[o:o + len(f.image.data)].tobytes() == f.image.data
    one = -(-len(frames[0].image.data) // 4096) * 4096
    assert [len(c["stream"]) for c in packed_calls(frames, capacity=2 * one)] == [2, 2]
