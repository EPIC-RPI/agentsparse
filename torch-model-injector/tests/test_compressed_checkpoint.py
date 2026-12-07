"""A published W8A8 checkpoint's stored codes on the fixed-point path (compressed_checkpoint).

The tests write a tiny synthetic checkpoint in the format of
``neuralmagic/Meta-Llama-3.1-8B-Instruct-quantized.w8a8`` (compressed-tensors
``int-quantized``: int8 ``weight`` and bf16 ``weight_scale`` of shape (out, 1) per Linear,
``lm_head`` ignored, two shards and an index) and check that the codes reach the integer
matmul as stored, including -128 and codes that re-quantizing the float view would not
give back."""

import copy
import json

import numpy as np
import pytest
import torch
from torch import nn

from torch_model_injector import compressed_checkpoint as ckpt
from torch_model_injector import inject, uninject
from torch_model_injector.fixed_point import (
    attach_fixed_point,
    detach_fixed_point,
    load_shared_spec,
    quantize,
)
from torch_model_injector.policy import Policy
from torch_model_injector.spec import SpecError

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

INT8_ROW = {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}

#: the published checkpoint's quantization_config (config.json), as fetched
QUANT_CONFIG = {
    "config_groups": {
        "group_0": {
            "input_activations": {
                "block_structure": None, "dynamic": True, "group_size": None, "num_bits": 8,
                "observer": "memoryless", "observer_kwargs": {}, "strategy": "token",
                "symmetric": True, "type": "int",
            },
            "output_activations": None,
            "targets": ["Linear"],
            "weights": {
                "block_structure": None, "dynamic": False, "group_size": None, "num_bits": 8,
                "observer": "minmax", "observer_kwargs": {}, "strategy": "channel",
                "symmetric": True, "type": "int",
            },
        }
    },
    "format": "int-quantized",
    "global_compression_ratio": 1.24,
    "ignore": ["lm_head"],
    "kv_cache_scheme": None,
    "quant_method": "compressed-tensors",
    "quantization_status": "compressed",
    "sparsity_config": {},
}


def shared(weight=INT8_ROW, inp=INT8_ROW, cell="exact", law=None):
    quant = {"input": inp, "weight": weight} | ({"law": law} if law else {})
    return load_shared_spec({"format": 1, "quant": quant, "arithmetic": {"cell": cell}})


def tiny_config():
    from transformers import LlamaConfig

    return LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=48,
                       num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                       max_position_embeddings=128, tie_word_embeddings=False)


def write_checkpoint(root, quant_config=QUANT_CONFIG, *, zero_point=False, seed=0):
    """A float tiny Llama quantized the way the checkpoint was (minmax per row, divisor
    127.5, scale in bf16, codes clamped to [-128, 127]), then a few codes moved by one as
    GPTQ moves them, saved in two shards. Returns ``(float model, {linear: (codes, scale)})``."""
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    cfg = tiny_config()
    model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32).eval()
    g = torch.Generator().manual_seed(seed + 1)
    tensors, stored = {}, {}
    for name, p in model.state_dict().items():
        base = name.rsplit(".", 1)[0]
        mod = model.get_submodule(base) if name.endswith(".weight") else None
        if isinstance(mod, nn.Linear) and not base.endswith("lm_head"):
            w = p.float()
            scale = (w.abs().amax(1, keepdim=True) / 127.5).to(torch.bfloat16)
            s = scale.float()
            codes = torch.clamp(torch.round(w / s), -128, 127)
            # the row minimum lands on -128 (x / s = -127.5 rounds to even): force one per row
            codes[torch.arange(w.shape[0]), w.argmin(1)] = -128
            moved = torch.rand(codes.shape, generator=g) < 0.15  # GPTQ-like moves by one
            step = torch.where(codes > 0, -1.0, 1.0)
            codes = torch.where(moved & (codes.abs() < 120), codes + step, codes)
            codes = codes.to(torch.int8)
            tensors[name] = codes
            tensors[base + ".weight_scale"] = scale
            if zero_point:
                tensors[base + ".weight_zero_point"] = torch.ones(w.shape[0], 1, dtype=torch.int8)
            stored[base] = (codes, s)
        else:
            tensors[name] = p.to(torch.bfloat16)
    names = sorted(tensors)
    half = len(names) // 2
    shards = {"model-00001-of-00002.safetensors": names[:half],
              "model-00002-of-00002.safetensors": names[half:]}
    weight_map = {}
    for shard, keys in shards.items():
        save_file({k: tensors[k].contiguous() for k in keys}, str(root / shard),
                  metadata={"format": "pt"})
        weight_map.update({k: shard for k in keys})
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 0}, "weight_map": weight_map}))
    raw = cfg.to_dict()
    if quant_config is not None:
        raw["quantization_config"] = quant_config
    (root / "config.json").write_text(json.dumps(raw))
    return model, stored


@pytest.fixture
def checkpoint(tmp_path):
    model, stored = write_checkpoint(tmp_path)
    return tmp_path, model, stored


# --------------------------------------------------------------------------- scheme
def test_read_scheme_accepts_the_published_config():
    s = ckpt.read_scheme({"quantization_config": QUANT_CONFIG})
    assert (s.weight_bits, s.activation_bits, s.ignore) == (8, 8, ("lm_head",))
    assert "per output channel" in s.describe()["weights"]


def _mutate(path, value):
    qc = copy.deepcopy(QUANT_CONFIG)
    node = qc
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    return qc


G = ("config_groups", "group_0")


@pytest.mark.parametrize("path,value,match", [
    (("format",), "pack-quantized", "format"),
    (("quant_method",), "gptq", "quant_method"),
    ((*G, "weights", "num_bits"), 4, "int8"),
    ((*G, "weights", "symmetric"), False, "symmetric"),
    ((*G, "weights", "strategy"), "group", "strategy"),
    ((*G, "weights", "group_size"), 128, "groups"),
    ((*G, "weights", "actorder"), "group", "activation order"),
    ((*G, "input_activations", "strategy"), "tensor", "strategy"),
    ((*G, "input_activations", "dynamic"), False, "static"),
    ((*G, "input_activations", "symmetric"), False, "symmetric"),
    ((*G, "output_activations"), {"num_bits": 8}, "output"),
    (("kv_cache_scheme",), {"num_bits": 8}, "kv_cache"),
    ((*G, "targets"), ["Linear", "Embedding"], "targets"),
])
def test_read_scheme_refuses_what_it_does_not_implement(path, value, match):
    with pytest.raises(SpecError, match=match):
        ckpt.read_scheme({"quantization_config": _mutate(path, value)})


def test_weight_only_checkpoint_is_read_as_such():
    s = ckpt.read_scheme({"quantization_config": _mutate((*G, "input_activations"), None)})
    assert s.activation_bits is None


def test_compressed_config_only_for_local_compressed_checkpoints(tmp_path, checkpoint):
    root, _, _ = checkpoint
    assert ckpt.compressed_config(str(root))["format"] == "int-quantized"
    plain = tmp_path / "plain"
    plain.mkdir()
    write_checkpoint(plain, quant_config=None)
    assert ckpt.compressed_config(str(plain)) is None
    assert ckpt.compressed_config("no-such-org/no-such-model") is None
    assert ckpt.compressed_config("m") is None


# --------------------------------------------------------------------------- loading
def test_load_model_keeps_codes_scales_and_float_tensors_as_stored(checkpoint):
    from safetensors.torch import load_file

    root, ref, stored = checkpoint
    model = ckpt.load_model(str(root), dtype="float32")
    files = {}
    for f in root.glob("*.safetensors"):
        files.update(load_file(str(f)))
    n = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        sw = getattr(mod, ckpt.STORED_ATTR, None)
        if name == "lm_head":
            assert sw is None
            assert torch.equal(mod.weight, files["lm_head.weight"].float())
            continue
        codes, s = stored[name]
        assert sw.codes.dtype == torch.int8 and torch.equal(sw.codes, codes)
        assert torch.equal(sw.scale, s) and sw.scale_dtype == "bfloat16"
        assert torch.equal(mod.weight, codes.float() * s)  # the dequantized float view
        n += 1
    assert n == 14 and model.tmi_checkpoint["quantized_linears"] == 14
    assert model.tmi_checkpoint["float_linears"] == ["lm_head"]
    assert any(int(sw.min_code) == -128 for sw in (
        getattr(m, ckpt.STORED_ATTR) for m in model.modules() if hasattr(m, ckpt.STORED_ATTR)))
    for key in ("model.embed_tokens.weight", "model.norm.weight",
                "model.layers.1.input_layernorm.weight"):
        assert torch.equal(model.get_parameter(key), files[key].float())
    # the rotary buffers are computed as from_pretrained computes them (CPU, float32)
    assert torch.equal(model.model.rotary_emb.inv_freq, ref.model.rotary_emb.inv_freq)
    assert not hasattr(model.config, "quantization_config")
    assert model.config._attn_implementation == "eager"


def test_load_model_refuses_nonzero_zero_points(tmp_path):
    write_checkpoint(tmp_path, zero_point=True)
    with pytest.raises(SpecError, match="zero_point"):
        ckpt.load_model(str(tmp_path), dtype="float32")


def test_load_model_refuses_a_layer_without_its_scale(tmp_path):
    from safetensors.torch import load_file, save_file

    write_checkpoint(tmp_path)
    for f in tmp_path.glob("*.safetensors"):
        t = load_file(str(f))
        t.pop("model.layers.0.mlp.up_proj.weight_scale", None)
        save_file(t, str(f))
    with pytest.raises(SpecError, match="without codes or scales"):
        ckpt.load_model(str(tmp_path), dtype="float32")


def test_inventory_counts_codes(checkpoint):
    root, _, stored = checkpoint
    inv = ckpt.inventory(root)
    k = inv["tensors"]["mlp.down_proj.weight"]
    codes = [stored[f"model.layers.{i}.mlp.down_proj"][0] for i in (0, 1)]
    assert k["count"] == 2 and k["dtype"] == "int8"
    assert k["codes_eq_-128"] == sum(int((c == -128).sum()) for c in codes)
    assert k["rows_reaching_127_or_128"] == k["rows"]  # every row has a -128
    assert inv["tensors"]["mlp.down_proj.weight_scale"]["dtype"] == "bfloat16"
    table = ckpt.inventory_markdown(inv)
    assert "`lm_head.weight`" in table and "-128:" in table


# --------------------------------------------------------------------------- fixed point
def _golden(x, codes, s_w, qmax=127, law="vllm"):
    """The injector's integer laws in NumPy, written out (not through sharedspec): per-token
    s_x = absmax/127 (float32 division); law vllm: codes round_half_even(x * fl32(127 /
    absmax)), clamp +-127, exact int64 products, then s_x * fl32(s_w * fl32(acc)); law div:
    codes round_half_even(x / s_x), then fl32(acc) * fl32(s_x * s_w)."""
    x = x.astype(np.float32)
    amax = np.abs(x).max(-1, keepdims=True)
    s_x = np.where(amax > 0, amax / np.float32(qmax), np.float32(1)).astype(np.float32)
    if law == "vllm":
        r = np.where(amax > 0, np.float32(qmax) / np.where(amax > 0, amax, 1), 0)
        q = np.clip(np.round(x * r.astype(np.float32)), -qmax, qmax).astype(np.int64)
    else:
        q = np.clip(np.round(x / s_x), -qmax, qmax).astype(np.int64)
    acc = q @ codes.astype(np.int64).T
    a = acc.astype(np.float32)
    if law == "vllm":
        return s_x * (s_w.reshape(1, -1) * a).astype(np.float32), acc
    return a * (s_x * s_w.reshape(1, -1)).astype(np.float32), acc


@pytest.mark.parametrize("law", ["vllm", "div"])
def test_fixed_point_multiplies_the_stored_codes_not_requantized_ones(checkpoint, law):
    root, _, stored = checkpoint
    model = ckpt.load_model(str(root), dtype="float32")
    inject(model, Policy, include=["model.layers.*"])
    attach_fixed_point(model, shared(law=law if law != "vllm" else None))  # vllm: default
    target = "model.layers.1.mlp.down_proj"
    wrapper = model.get_submodule(target)
    fx = wrapper.numerics
    codes, s = stored[target]
    assert torch.equal(fx.w_int, codes) and torch.equal(fx.w_scale, s)
    requant, _ = quantize(wrapper.wrapped.weight, shared().weight)
    assert not torch.equal(requant.to(torch.int8), codes)  # re-quantizing would not give them
    assert fx.describe()["weight_source"]["weights"].startswith("stored codes")
    x = torch.randn(5, codes.shape[1], generator=torch.Generator().manual_seed(3))
    y = wrapper(x)
    want, _ = _golden(x.numpy(), codes.numpy(), s.numpy(), law=law)
    assert np.array_equal(y.detach().numpy(), want)
    assert fx.describe()["law"] == law  # where the laws differ: tests/test_w8a8_law.py
    timing = detach_fixed_point(model)
    assert timing[target]["checked_rows"] > 0
    uninject(model)
    assert isinstance(model.get_submodule(target), nn.Linear)


def test_whole_model_runs_on_stored_codes(checkpoint):
    root, _, _ = checkpoint
    model = ckpt.load_model(str(root), dtype="float32")
    ids = torch.arange(12).reshape(1, 12) % 64
    with torch.no_grad():
        float_logits = model(ids).logits
        inject(model, Policy, include=["model.layers.*"])
        attach_fixed_point(model, shared())
        int_logits = model(ids).logits
        detach_fixed_point(model)
        uninject(model)
        again = model(ids).logits
    assert torch.isfinite(int_logits).all()
    assert not torch.equal(int_logits, float_logits)  # activations are quantized
    assert torch.equal(again, float_logits)  # restore is exact


def test_without_float_weights_the_integer_run_is_the_same_and_a_float_run_is_refused(
        checkpoint):
    root, _, _ = checkpoint
    ids = torch.arange(12).reshape(1, 12) % 64
    logits = []
    for float_weights in (True, False):
        model = ckpt.load_model(str(root), dtype="float32", float_weights=float_weights)
        q = model.model.layers[0].self_attn.q_proj
        assert q.weight.is_meta is (not float_weights)
        assert not model.lm_head.weight.is_meta  # the ignored layer stays float
        with torch.no_grad():
            inject(model, Policy, include=["model.layers.*"])
            attach_fixed_point(model, shared())
            logits.append(model(ids).logits)
            detach_fixed_point(model)
            uninject(model)
            if not float_weights:
                with pytest.raises(SpecError, match="without float weights"):
                    model(ids)
    assert torch.equal(logits[0], logits[1])


def test_a_weight_only_checkpoint_takes_the_specs_input_rule(tmp_path):
    """A weight-only checkpoint (no input_activations, which read_scheme accepts) states no
    activation rule, so the shared spec's input quantization is the study's to choose:
    int16 per row runs on the stored weight codes (expected: ``_golden`` written out).
    Before: refused with "the checkpoint's activations are int8 symmetric per token". A
    W8A8 checkpoint still refuses it (test above)."""
    qc = json.loads(json.dumps(QUANT_CONFIG))
    qc["config_groups"]["group_0"]["input_activations"] = None
    _, stored = write_checkpoint(tmp_path, qc)
    model = ckpt.load_model(str(tmp_path), dtype="float32")
    inject(model, Policy, include=["model.layers.*"])
    i16 = {"dtype": "int16", "scheme": "symmetric", "scale": "per_row_absmax"}
    attach_fixed_point(model, shared(inp=i16))
    target = "model.layers.0.mlp.down_proj"
    wrapper = model.get_submodule(target)
    codes, s = stored[target]
    assert torch.equal(wrapper.numerics.w_int, codes)
    x = torch.randn(3, codes.shape[1], generator=torch.Generator().manual_seed(5))
    want, _ = _golden(x.numpy(), codes.numpy(), s.numpy(), qmax=32767)
    assert np.array_equal(wrapper(x).detach().numpy(), want)
    detach_fixed_point(model)
    uninject(model)


@pytest.mark.parametrize("mode", ["gather", "table"])
def test_a_cell_table_runs_on_a_checkpoint_loaded_without_float_weights(
        checkpoint, tmp_path, monkeypatch, mode):
    """float_weights=False leaves the linears' float weight on the meta device; the cell
    table must live where the codes are (before: ``.to(weight.device)`` put it on meta and
    the gather forward raised "Cannot copy out of meta tensor"; table mode runs off its
    residual plan and so ran, but its table sat on meta too). An exact-product cell in
    table form gives the exact path's logits (the expected value: no cell at all)."""
    root, _, _ = checkpoint
    (tmp_path / "cells_mx.py").write_text("def mul(a, b):\n    return a * b\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    ids = torch.arange(12).reshape(1, 12) % 64
    out = {}
    for cell, float_weights in (("exact", True), ("cells_mx:mul", False)):
        model = ckpt.load_model(str(root), dtype="float32", float_weights=float_weights)
        for m in model.modules():  # a cell takes +-127 only; -128 is the fixture's
            sw = getattr(m, ckpt.STORED_ATTR, None)
            if sw is not None:
                sw.codes = sw.codes.clamp(-127, 127)
        with torch.no_grad():
            inject(model, Policy, include=["model.layers.*"])
            attach_fixed_point(model, shared(cell=cell), cell_mode=mode)
            if cell != "exact":  # the table lives where the codes are, in both modes
                fxs = [m.numerics for m in model.modules() if getattr(m, "numerics", None)]
                assert fxs and all(f._table.device == f.w_int.device for f in fxs)
            out[cell] = model(ids).logits
            detach_fixed_point(model)
            uninject(model)
    assert torch.isfinite(out["cells_mx:mul"]).all()
    assert torch.equal(out["cells_mx:mul"], out["exact"])


@pytest.mark.parametrize("weight,inp,match", [
    ({"dtype": "int4", "scheme": "symmetric", "scale": "per_row_absmax"}, INT8_ROW, "weight"),
    ({"dtype": "int8", "scheme": "symmetric", "scale": "per_tensor_absmax"}, INT8_ROW, "weight"),
    (INT8_ROW, {"dtype": "int8", "scheme": "symmetric", "scale": "per_tensor_absmax"}, "input"),
    (INT8_ROW, {"dtype": "int16", "scheme": "symmetric", "scale": "per_row_absmax"}, "input"),
])
def test_a_shared_spec_that_does_not_describe_the_codes_is_refused(checkpoint, weight, inp,
                                                                   match):
    root, _, _ = checkpoint
    model = ckpt.load_model(str(root), dtype="float32")
    inject(model, Policy, include=["model.layers.*"])
    with pytest.raises(SpecError, match=match):
        attach_fixed_point(model, shared(weight=weight, inp=inp))
    uninject(model)


def test_a_cell_is_refused_when_codes_use_minus_128(checkpoint, tmp_path, monkeypatch):
    root, _, _ = checkpoint
    (tmp_path / "cells_g3.py").write_text("def mul(a, b):\n    return a * b\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    model = ckpt.load_model(str(root), dtype="float32")
    inject(model, Policy, include=["model.layers.*"])
    with pytest.raises(SpecError, match="-128"):
        attach_fixed_point(model, shared(cell="cells_g3:mul"))
    uninject(model)


# --------------------------------------------------------------------------- evaluator
def test_evaluator_loads_a_compressed_checkpoint_through_the_loader(checkpoint, monkeypatch):
    import lm_eval.models.huggingface as hf

    from torch_model_injector.eval.evaluator import Evaluator

    root, _, _ = checkpoint
    seen = {}

    class FakeHFLM:
        def __init__(self, pretrained, **kwargs):
            seen.update(kwargs, pretrained=pretrained)
            self.model = pretrained
            self.softmax_dtype = torch.float32

    monkeypatch.setattr(hf, "HFLM", FakeHFLM)
    ev = Evaluator(str(root), device="cpu", dtype="float32")
    ev.lm  # noqa: B018
    assert isinstance(seen["pretrained"], nn.Module)
    assert seen["tokenizer"] == str(root)
    q = seen["pretrained"].model.layers[0].self_attn.q_proj
    assert hasattr(q, ckpt.STORED_ATTR) and q.weight.is_meta  # integer path only
    assert ev._protocol_meta()["compressed_checkpoint"]["quantized_linears"] == 14
    plain = Evaluator("m", device="cpu")
    plain.lm  # noqa: B018
    assert seen["pretrained"] == "m" and "compressed_checkpoint" not in plain._protocol_meta()


def test_record_names_stored_codes():
    from torch_model_injector.eval.evaluator import record_fields

    row = {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}
    content = {"format": 1, "quant": {"input": row, "weight": row},
               "arithmetic": {"cell": "exact"}}
    doc = {"injector": {"spec": {"policy": "identity"}, "injected_targets": ["a"],
                        "shared_spec": {"fixed_point": True, "content": content,
                                        "targets": ["a"], "cell_targets": []}},
           "_run_meta": {"model": "m", "tasks": ["t"]}, "results": {}}
    plain = record_fields(doc)
    assert plain["variant"] == "identity+fxp-int8row+exact"
    doc["_run_meta"]["compressed_checkpoint"] = {"path": "/ckpt"}
    rec = record_fields(doc)
    assert rec["variant"] == "identity+fxp-int8row+exact+stored-codes"
    assert "stored int8 codes and scales of /ckpt" in rec["note"]


# --------------------------------------------------------------------------- capture
def test_tmi_capture_loads_a_compressed_checkpoint_through_the_loader(checkpoint, tmp_path,
                                                                      monkeypatch):
    """``tmi capture`` on a compressed-tensors checkpoint: before, it called
    ``from_pretrained``, which needs the compressed-tensors package and its quantizer
    (ImportError here). Now it loads as ``tmi eval`` does, and with a shared spec the
    capture's weight integers are the stored codes (the expected value: the fixture's own
    codes), its float weight their dequantized view; the manifest says so."""
    import transformers

    from torch_model_injector.capture import capture

    root, _, stored = checkpoint

    class Tok:  # no tokenizer in the fixture; ids from the text, no download
        def __call__(self, text, return_tensors=None, truncation=True, max_length=None):
            ids = [1 + (ord(c) % 60) for c in text][:max_length]
            return {"input_ids": torch.tensor([ids])}

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        staticmethod(lambda *a, **k: Tok()))
    text = tmp_path / "docs.txt"
    text.write_text("the quick brown fox jumps over the lazy dog " * 4)
    target = "model.layers.1.mlp.down_proj"
    out = tmp_path / "cap"
    (man,) = capture(str(root), [target], 6, out, shared=shared(), task=None, limit=None,
                     text_file=str(text), max_length=64, weight_rows=5, device="cpu",
                     dtype="float32")
    arrays = np.load(out / f"{target}.npz")
    codes, s = stored[target]
    assert np.array_equal(arrays["weight_int"], codes[:5].numpy())
    assert np.array_equal(arrays["weight_scale"], s[:5].reshape(-1).numpy())
    assert np.array_equal(arrays["weight"], (codes[:5].float() * s[:5]).numpy())
    assert man["source"]["compressed_checkpoint"]["quantized_linears"] == 14
