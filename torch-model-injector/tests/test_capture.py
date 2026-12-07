"""``tmi capture``: arrays and manifest per bridge.md, on a config-built Llama (no network)."""

import json

import numpy as np
import pytest
import torch

from torch_model_injector.capture import (
    capture_tensors,
    sample_positions,
    size_check,
    write_captures,
)
from torch_model_injector.fixed_point import load_shared_spec
from torch_model_injector.inject import InjectedModule
from torch_model_injector.spec import SpecError, parse_spec

transformers = pytest.importorskip("transformers")

SPEC = {
    "format": 1,
    "params": {"K": 8},
    "quant": {
        "input": {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"},
        "weight": {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"},
    },
    "arithmetic": {"cell": "exact"},
}


def tiny_llama():
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = transformers.LlamaForCausalLM(cfg)
    model.eval()
    return model


def test_sample_positions_are_valid_and_seeded():
    pos = sample_positions([5, 3, 7], 6, seed=1)
    assert pos.shape == (6, 2) and pos.dtype == np.int64
    assert all(0 <= t < [5, 3, 7][d] for d, t in pos)
    assert len({tuple(p) for p in pos}) == 6
    assert np.array_equal(pos, sample_positions([5, 3, 7], 6, seed=1))
    with pytest.raises(SpecError, match="fewer than"):
        sample_positions([2], 3)


def test_size_guard_names_what_fits():
    shapes = [("model.layers.10.mlp.down_proj", 5632, 2048, False)]
    assert size_check(shapes, 50, 64, 256, 0, None) < 2**20 * 3
    # The full weight alone (46 MB) is over 10 MB: only fewer weight rows fit.
    with pytest.raises(SpecError, match=r"fits with --weight-rows 4\d\d, or raise"):
        size_check(shapes, 50, None, 10, 0, None)
    with pytest.raises(SpecError, match=r"--samples \d+ or --weight-rows \d+"):
        size_check(shapes, 800, 1024, 35, 0, None)


def test_capture_float_policy_and_manifest(tmp_path):
    model = tiny_llama()
    ref = {k: v.clone() for k, v in model.state_dict().items()}
    encoded = [torch.randint(0, 97, (1, 12)), torch.randint(0, 97, (1, 9))]
    pos = sample_positions([12, 9], 10, seed=0)
    names = ["model.layers.1.mlp.down_proj"]
    policy = parse_spec(
        {"policy": "topk_activation", "config": {"k": 8}, "include": ["*mlp.down_proj"]}
    )
    arrays, policies = capture_tensors(model, encoded, names, pos, parsed=policy, weight_rows=5)
    a = arrays[names[0]]
    assert a["input"].shape == (10, 64) and a["weight"].shape == (5, 64)
    assert a["output"].shape == (10, 5) and a["selected"].shape == (10, 8)
    assert (a["input"] != 0).sum(-1).min() > 8  # recorded before the policy masks
    # Output is the policy's: the top-8 columns only, through the first 5 weight rows.
    masked = np.zeros_like(a["input"])
    np.put_along_axis(masked, a["selected"], np.take_along_axis(a["input"], a["selected"], 1), 1)
    assert np.allclose(a["output"], masked @ a["weight"].T, atol=1e-5)
    assert policies[names[0]] == {"name": "topk_activation", "config": {"k": 8}}
    assert not any(isinstance(m, InjectedModule) for m in model.modules())  # restored
    assert all(torch.equal(v, ref[k]) for k, v in model.state_dict().items())
    manifests = write_captures(
        tmp_path,
        arrays,
        policies,
        model_id="cfg-llama",
        revision=None,
        source={"task": "synthetic", "limit": 2, "max_length": 12},
    )
    m = json.loads((tmp_path / f"{names[0]}.capture.json").read_text())
    assert m == manifests[0]
    assert m["format"] == 2 and m["module"] == names[0] and m["samples"] == 10
    assert m["arrays"]["input"] == {"shape": [10, 64], "dtype": "float32"}
    assert list(m["arrays"])[:4] == ["input", "weight", "output", "position"] or list(m["arrays"])[
        :3
    ] == ["input", "weight", "output"]
    assert m["policy"]["name"] == "topk_activation" and m["tool"]["name"] == "torch-model-injector"
    with np.load(tmp_path / f"{names[0]}.npz") as z:
        assert np.array_equal(z["input"], a["input"])


def test_capture_without_policy_and_fixed_point_integers(tmp_path):
    model = tiny_llama()
    f = tmp_path / "spec.json"
    f.write_text(json.dumps(SPEC))
    shared = load_shared_spec(f)
    encoded = [torch.randint(0, 97, (1, 16))]
    pos = sample_positions([16], 6, seed=2)
    names = ["model.layers.0.mlp.down_proj", "model.layers.0.mlp.up_proj"]
    arrays, policies = capture_tensors(model, encoded, names, pos, shared=shared)
    assert policies == {n: None for n in names}  # identity wrapper for capture only
    a = arrays["model.layers.0.mlp.down_proj"]
    assert a["input_int"].dtype == np.int8 and a["weight_int"].dtype == np.int8
    assert np.abs(a["input_int"]).max(-1).tolist() == [127] * 6
    # The integer accumulator is the exact matvec of the recorded integers ...
    acc = a["input_int"].astype(np.int64) @ a["weight_int"].astype(np.int64).T
    assert np.array_equal(a["output_int"], acc)
    # ... and the module's output is its dequantization.
    deq = acc * a["input_scale"][:, None] * a["weight_scale"][None, :]
    assert np.allclose(a["output"], deq, rtol=1e-5, atol=1e-6)
    # weight_int is the per-row quantization of the recorded float weight.
    w = a["weight"]
    s = np.abs(w).max(-1) / 127
    assert np.allclose(a["weight_scale"], s, rtol=1e-6)
    assert np.array_equal(a["weight_int"], np.clip(np.round(w / s[:, None]), -127, 127))
    # With a policy, the shared spec's K fills its k.
    policy = parse_spec(
        {"policy": "topk_activation", "config": {"k": 8}, "include": ["*down_proj"]}
    )
    arrays, _ = capture_tensors(model, encoded, names[:1], pos, parsed=policy, shared=shared)
    a = arrays[names[0]]
    sel = a["selected"]
    masked = np.zeros_like(a["input_int"], dtype=np.int64)
    np.put_along_axis(masked, sel, np.take_along_axis(a["input_int"], sel, 1).astype(np.int64), 1)
    assert np.array_equal(a["output_int"], masked @ a["weight_int"].astype(np.int64).T)


@pytest.mark.parametrize("scale", ["per_row_absmax", "per_tensor_absmax"])
def test_capture_stores_the_reciprocal_under_vllm(tmp_path, scale):
    """Capture format 2: under law ``vllm`` the input codes are ``x * r`` with the run's
    ``r = fl32(qmax / absmax)``; a capture stores it (``input_inverse``, one per sample),
    because for a per-tensor scale the reader cannot rebuild it from ``input_scale``
    exactly. Under ``div`` there is no reciprocal and none is stored."""
    from torch_model_injector import sharedspec

    model = tiny_llama()
    raw = json.loads(json.dumps(SPEC))
    raw["quant"]["input"]["scale"] = scale
    f = tmp_path / "spec.json"
    f.write_text(json.dumps(raw))
    shared = load_shared_spec(f)
    assert shared.law == "vllm"
    encoded = [torch.randint(0, 97, (1, 16)), torch.randint(0, 97, (1, 11))]
    pos = sample_positions([16, 11], 8, seed=3)
    name = "model.layers.0.mlp.down_proj"
    arrays, policies = capture_tensors(model, encoded, [name], pos, shared=shared)
    a = arrays[name]
    assert a["input_inverse"].dtype == np.float32 and a["input_inverse"].shape == (8,)
    # the codes are the float input times the stored reciprocal (the run's), clamped
    q = np.clip(np.round(a["input"] * a["input_inverse"][:, None]), -127, 127)
    assert np.array_equal(q, a["input_int"])
    if scale == "per_row_absmax":
        amax = np.abs(a["input"]).max(-1)
        assert np.array_equal(a["input_inverse"], sharedspec.inverse_of(amax, 127))
    else:  # one per forward call, the same for every sample of a document
        for d in (0, 1):
            assert len(set(a["input_inverse"][pos[:, 0] == d].tolist())) == 1
    write_captures(tmp_path, arrays, policies, model_id="cfg-llama", revision=None,
                   source={"task": "synthetic"}, shared=shared)
    m = json.loads((tmp_path / f"{name}.capture.json").read_text())
    assert m["format"] == 2 and m["arrays"]["input_inverse"]["dtype"] == "float32"
    # under div: no reciprocal
    raw["quant"]["law"] = "div"
    f.write_text(json.dumps(raw))
    arrays, _ = capture_tensors(model, encoded, [name], pos, shared=load_shared_spec(f))
    assert "input_inverse" not in arrays[name]


@pytest.mark.network
def test_capture_cli_on_tiny_hub_llama(tmp_path, capsys):
    from torch_model_injector.cli import main

    text = tmp_path / "docs.txt"
    text.write_text("The quick brown fox jumps over the lazy dog. " * 8 + "\n\nA second doc.")
    try:
        main(
            [
                "capture",
                "-m",
                "hf-internal-testing/tiny-random-LlamaForCausalLM",
                "--target",
                "model.layers.0.mlp.down_proj",
                "--samples",
                "5",
                "--weight-rows",
                "4",
                "--text-file",
                str(text),
                "--device",
                "cpu",
                "--dtype",
                "float32",
                "--out",
                str(tmp_path / "cap"),
                "--policy",
                '{"policy": "topk_activation", "config": {"k": 3}}',
            ]
        )
    except OSError as e:  # offline
        pytest.skip(f"hub unreachable: {e}")
    out = capsys.readouterr().out
    assert "wrote 1 capture(s)" in out
    m = json.loads((tmp_path / "cap" / "model.layers.0.mlp.down_proj.capture.json").read_text())
    assert m["samples"] == 5 and m["arrays"]["weight"]["shape"][0] == 4
    assert m["source"]["text_file"].endswith("docs.txt")
