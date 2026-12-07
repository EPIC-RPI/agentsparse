"""Fixed-point evaluation path: quantization, exact integer matmul, cells, shared specs."""

import json
import sys

import numpy as np
import pytest
import torch
from torch import nn

from torch_model_injector import inject, uninject
from torch_model_injector.eval.evaluator import label_for, record_fields
from torch_model_injector.fixed_point import (
    FixedPointLinear,
    QuantSpec,
    apply_params,
    attach_fixed_point,
    cell_table,
    detach_fixed_point,
    exact_int_matmul,
    is_shared_spec,
    load_shared_spec,
    quantize,
)
from torch_model_injector.policies import TopKActivation
from torch_model_injector.policy import Policy
from torch_model_injector.spec import SpecError, parse_spec

INT8_ROW = {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}
INT8_TENSOR = {"dtype": "int8", "scheme": "symmetric", "scale": "per_tensor_absmax"}


def shared(input_q=INT8_ROW, weight_q=INT8_ROW, cell="exact", params=None, tmp_path=None):
    raw = {
        "format": 1,
        "params": params or {},
        "quant": {"input": input_q, "weight": weight_q},
        "arithmetic": {"cell": cell},
    }
    if tmp_path is None:
        return load_shared_spec(raw)
    f = tmp_path / "spec.json"
    f.write_text(json.dumps(raw))
    return load_shared_spec(f)


def np_quant(x, per_row, qmax=127):
    amax = np.abs(x).max(axis=-1, keepdims=True) if per_row else np.abs(x).max()
    s = np.where(amax > 0, amax / qmax, 1.0).astype(np.float32)
    return np.clip(np.round(x / s), -qmax, qmax).astype(np.int64), s


def test_quantize_per_tensor_and_per_row():
    x = torch.tensor([[1.0, -2.0, 0.5], [0.0, 0.0, 0.0], [4.0, 1.0, -1.0]])
    q, s = quantize(x, QuantSpec("int8", "symmetric", "per_row_absmax"))
    assert s.shape == (3, 1) and s[1, 0] == 1.0  # all-zero row: scale 1, values 0
    assert q.abs().amax(dim=-1).tolist() == [127.0, 0.0, 127.0]
    q, s = quantize(x, QuantSpec("int8", "symmetric", "per_tensor_absmax"))
    assert s.numel() == 1 and float(s) == pytest.approx(4.0 / 127)
    assert q[2, 0] == 127 and q[0, 1] == -64  # round(-2 / (4/127)) = round(-63.5) = -64 (even)
    q, _ = quantize(x, QuantSpec("int4", "symmetric", "per_row_absmax"))
    assert q.abs().max() == 7


def test_exact_int_matmul_worst_case_beats_plain_fp32():
    n = 5632
    x = torch.full((4, n), 127.0)
    w = torch.full((3, n), 127.0)
    w[1] = -127
    w[2, ::2] = 127
    w[2, 1::2] = 126
    acc = exact_int_matmul(x, w, 127 * 127)
    ref = x.numpy().astype(np.int64) @ w.numpy().astype(np.int64).T
    assert np.array_equal(acc.numpy().astype(np.int64), ref)
    assert ref.max() > 2**24  # a single fp32 accumulation could not hold this exactly


def test_fixed_point_linear_matches_numpy_golden():
    torch.manual_seed(0)
    lin = nn.Linear(64, 16, bias=True)
    fx = FixedPointLinear(lin, shared())
    x = torch.randn(5, 64)
    y = fx(x)
    xq, xs = np_quant(x.numpy(), True)
    wq, ws = np_quant(lin.weight.detach().numpy(), True)
    acc = xq @ wq.T
    ref = acc.astype(np.float32) * (xs * ws.reshape(1, -1)) + lin.bias.detach().numpy()
    assert np.allclose(y.detach().numpy(), ref, rtol=1e-6, atol=1e-6)
    assert torch.allclose(y, lin(x), atol=0.05)  # int8 is close to float, not equal
    fx.record = True
    fx(x)
    assert np.array_equal(fx.last["acc"].numpy().astype(np.int64), acc)


def approx_cell(a, b):
    """A truncating multiplier: drops the 4 low bits of |a·b| (keeps sign); 0 maps to 0."""
    p = np.asarray(a, dtype=np.int64) * np.asarray(b, dtype=np.int64)
    return np.sign(p) * ((np.abs(p) >> 4) << 4)


def biased_cell(a, b):
    """Not zero-preserving: adds 1 to every product."""
    return np.asarray(a, dtype=np.int64) * np.asarray(b, dtype=np.int64) + 1


def test_cell_table_and_direct_agree_and_exact_cell_equals_exact_path(monkeypatch):
    torch.manual_seed(1)
    lin = nn.Linear(48, 8, bias=False)
    x = torch.randn(6, 48)
    x[:, ::3] = 0  # sparse enough for zero skipping
    spec = shared(cell="m:f")
    exact = FixedPointLinear(lin, shared())
    mul = FixedPointLinear(lin, spec, cell=lambda a, b: a * b)
    assert mul.mode == "table" and mul._zero_free
    assert torch.equal(
        mul.accumulate(quantize(x, spec.input)[0]), exact.accumulate(quantize(x, spec.input)[0])
    )
    q = quantize(x, spec.input)[0]
    for fn in (approx_cell, biased_cell):
        t = FixedPointLinear(lin, spec, cell=fn, cell_mode="table")
        d = FixedPointLinear(lin, spec, cell=fn, cell_mode="direct")
        assert t._zero_free == (fn is approx_cell) == d._zero_free
        ref = fn(
            q.numpy().astype(np.int64)[:, None, :], exact.w_int.numpy().astype(np.int64)[None]
        ).sum(-1)
        assert np.array_equal(t.accumulate(q).numpy().astype(np.int64), ref)
        assert np.array_equal(d.accumulate(q).numpy().astype(np.int64), ref)
    table = cell_table(approx_cell, 127, 127)
    assert table.shape == (255, 255) and table[127 + 3, 127 + 5] == 0  # 15 >> 4 << 4


def test_cell_must_return_integers():
    lin = nn.Linear(4, 2)
    with pytest.raises(SpecError, match="integers"):
        FixedPointLinear(lin, shared(cell="m:f"), cell=lambda a, b: a * b + 0.5)


def test_shared_spec_validation(tmp_path):
    assert is_shared_spec({"format": 1, "quant": {}}) and not is_shared_spec({"policy": "x"})
    assert not is_shared_spec([{"policy": "x"}])
    s = shared(tmp_path=tmp_path, params={"K": 4})
    assert s.fixed_point and s.path.endswith("spec.json") and len(s.sha256) == 64
    assert s.describe() == (
        "input int8 per_row_absmax, weight int8 per_row_absmax, cell exact, law vllm")
    assert s.law == "vllm" and s.input.codes == "multiply" and s.weight.codes == "divide"
    with pytest.raises(SpecError, match="unsupported keys"):
        load_shared_spec(
            {"format": 1, "quant": {"input": {**INT8_ROW, "zero_point": 3}, "weight": INT8_ROW}}
        )
    with pytest.raises(SpecError, match="scale"):
        load_shared_spec(
            {
                "format": 1,
                "quant": {"input": {**INT8_ROW, "scale": "per_channel"}, "weight": INT8_ROW},
            }
        )
    with pytest.raises(SpecError, match="both"):
        load_shared_spec({"format": 1, "quant": {"input": INT8_ROW}})
    with pytest.raises(SpecError, match="format"):
        load_shared_spec({"format": 2})
    params_only = load_shared_spec({"format": 1, "params": {"K": 8}})
    assert not params_only.fixed_point


def test_apply_params_fills_case_insensitively_and_refuses_conflicts():
    raw = {"policy": "topk_activation", "include": ["*down_proj"]}
    out, taken = apply_params(raw, {"K": 704, "N_IN": 5632})
    assert out["config"] == {"k": 704} and taken == {"k": 704}
    assert parse_spec(out).clauses[0].config == {"k": 704}
    same, _ = apply_params({**raw, "config": {"k": 704}}, {"K": 704})
    assert same["config"] == {"k": 704}
    with pytest.raises(SpecError, match="disagrees"):
        apply_params({**raw, "config": {"k": 1408}}, {"K": 704})
    composite, _ = apply_params([raw, {"policy": "identity"}], {"K": 3})
    assert composite[0]["config"] == {"k": 3} and composite[1]["config"] == {}


class TwoLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(32, 64)
        self.down = nn.Linear(64, 16, bias=False)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


def test_topk_policy_on_fixed_point_matches_integer_golden():
    torch.manual_seed(2)
    model = TwoLayer()
    x = torch.randn(3, 7, 32)
    h = torch.relu(model.up(x)).detach().reshape(-1, 64).numpy()
    inject(model, TopKActivation, {"k": 8}, include=["down"])
    spec = shared()
    info = attach_fixed_point(model, spec)
    assert info == {"targets": ["down"], "cell_targets": [], "unit_targets": []}
    y = model(x).detach().reshape(-1, 16).numpy()
    timing = detach_fixed_point(model)
    assert timing["down"]["calls"] == 1 and timing["down"]["mode"] == "exact"
    uninject(model)
    # Golden: quantize the vector the unit receives, keep the 8 largest |q|, integer matvec.
    hq, hs = np_quant(h, True)
    keep = np.argsort(-np.abs(hq), axis=-1, kind="stable")[:, :8]
    masked = np.zeros_like(hq)
    np.put_along_axis(masked, keep, np.take_along_axis(hq, keep, -1), -1)
    wq, ws = np_quant(model.down.weight.detach().numpy(), True)
    ref = (masked @ wq.T).astype(np.float32) * (hs * ws.reshape(1, -1))
    # Where the 8th and 9th largest |q| tie, the policy and this golden may keep different
    # columns (a tie the study's contract must state); every other row must agree.
    mags = -np.sort(-np.abs(hq), axis=-1)
    untied = mags[:, 7] != mags[:, 8]
    assert untied.sum() >= 10
    assert np.allclose(y[untied], ref[untied], rtol=1e-5, atol=1e-6)


def test_policy_that_bypasses_module_call_is_refused():
    class Bypass(Policy):
        name = "bypass_test"

        def forward(self, module, x):
            return torch.nn.functional.linear(x, module.weight)  # float, not module(x)

    model = nn.Sequential(nn.Linear(4, 4))
    inject(model, Bypass, include=["0"])
    attach_fixed_point(model, shared())
    with pytest.raises((RuntimeError, AttributeError)):
        model(torch.randn(2, 4))
    uninject(model)


def test_cell_targets_restrict_the_cell(tmp_path):
    (tmp_path / "cells.py").write_text(
        "import numpy as np\n"
        "def trunc(a, b):\n"
        "    p = a * b\n"
        "    return np.sign(p) * ((np.abs(p) >> 4) << 4)\n"
    )
    spec = shared(cell="cells:trunc", tmp_path=tmp_path)
    model = TwoLayer()
    inject(model, TopKActivation, {"k": 8})
    info = attach_fixed_point(model, spec, cell_targets=["down"])
    assert info["cell_targets"] == ["down"]
    model(torch.randn(2, 32))
    timing = detach_fixed_point(model)
    assert timing["down"]["cell"] == "cells:trunc" and timing["down"]["mode"] == "table"
    assert timing["up"]["cell"] == "exact"
    uninject(model)
    with pytest.raises(SpecError, match="match no"):
        model2 = TwoLayer()
        inject(model2, TopKActivation, {"k": 8})
        attach_fixed_point(model2, spec, cell_targets=["nothing*"])


def test_label_and_record_fields(tmp_path):
    spec = shared(tmp_path=tmp_path, params={"N_IN": 64})
    parsed = parse_spec({"policy": "topk_activation", "config": {"k": 8}})
    assert label_for(parsed, spec) == "topk_activation-k8-fxp-spec"
    assert label_for(parsed, load_shared_spec({"format": 1})) == "topk_activation-k8"
    doc = {
        "label": "topk_activation-k8-fxp-spec",
        "results": {
            "wikitext": {
                "word_perplexity,none": 17.0,
                "bits_per_byte,none": 0.7,
                "alias": "wikitext",
            }
        },
        "injector": {
            "spec": parsed.to_json(),
            "injected_targets": ["a", "b"],
            "summary": {
                "mean_achieved_activation_density": 0.25,
                "total_weight_bytes_read": 1000.0,
            },
            "shared_spec": {
                "path": spec.path,
                "content": spec.raw,
                "fixed_point": True,
                "numerics": spec.describe(),
                "targets": ["a", "b"],
                "cell_targets": [],
            },
        },
        "_run_meta": {
            "model": "m",
            "tasks": ["wikitext"],
            "limit": 8,
            "max_length": 2048,
            "torch_model_injector": "0.2.0.dev0",
        },
    }
    rec = record_fields(doc, tmp_path / "out.json")
    assert rec["link"] == "accuracy" and rec["tier"] == "eval" and rec["role"] == "candidate"
    assert rec["metrics"]["ppl"] == {"value": 17.0, "unit": "ppl"}
    assert rec["metrics"]["density"]["value"] == 0.25
    assert rec["metrics"]["bytes_read"]["unit"] == "bytes"
    assert rec["metrics"]["wikitext_bits_per_byte"]["value"] == 0.7
    assert rec["params"] == {"k": 8, "N_IN": 64}
    assert rec["artifacts"][0] == spec.path and "fixed point" in rec["note"]
    assert "2 of 2 targets" in rec["note"]


@pytest.mark.gpu
def test_gpu_exact_matmul_and_table_match_cpu():
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    torch.manual_seed(3)
    lin = nn.Linear(5632, 64, bias=False)
    x = torch.randn(40, 5632)
    x[:, 1000:] = 0
    spec = shared(cell="m:f")
    cpu = FixedPointLinear(lin, shared())
    gpu = FixedPointLinear(lin.cuda(), shared())
    table = FixedPointLinear(lin, spec, cell=approx_cell)
    q = quantize(x, spec.input)[0]
    ref = cpu.accumulate(q)
    assert torch.equal(gpu.accumulate(q.cuda()).cpu(), ref)
    worst = torch.full((20, 5632), 127.0, device="cuda")
    w127 = torch.full((64, 5632), 127.0, device="cuda")
    assert torch.equal(
        exact_int_matmul(worst, w127, 127 * 127).cpu(),
        torch.full((20, 64), 127.0 * 127 * 5632, dtype=torch.float64),
    )
    table_ref = approx_cell(
        q.numpy().astype(np.int64)[:, None, :], cpu.w_int.numpy().astype(np.int64)[None]
    ).sum(-1)
    assert np.array_equal(table.accumulate(q.cuda()).cpu().numpy().astype(np.int64), table_ref)


# --------------------------------------------------------------------------- cell params
CELLS_PY = (
    "import numpy as np\n"
    "CALLS = []\n"
    "def clear(a, b, K=0, CORR=0):\n"
    "    CALLS.append((K, CORR))\n"
    "    p = a * b\n"
    "    return np.sign(p) * ((np.abs(p) >> K) << K) + CORR * (p != 0)\n"
    "def plain(a, b):\n"
    "    return a * b\n"
)


def _cell_spec(tmp_path, arithmetic, name="spec.json"):
    raw = {"format": 1, "quant": {"input": INT8_ROW, "weight": INT8_ROW}, "arithmetic": arithmetic}
    (tmp_path / "pcells.py").write_text(CELLS_PY)
    sys.modules.pop("pcells", None)  # fresh CALLS per test
    f = tmp_path / name
    f.write_text(json.dumps(raw))
    return load_shared_spec(f)


def test_cell_params_are_passed_as_keyword_arguments(tmp_path):
    spec = _cell_spec(tmp_path, {"cell": "pcells:clear", "params": {"K": 4, "CORR": 1}})
    assert spec.cell == "pcells:clear" and spec.cell_params == {"K": 4, "CORR": 1}
    assert spec.cell_label == "pcells:clear[CORR=1,K=4]"  # sorted by name
    assert "cell pcells:clear[CORR=1,K=4]" in spec.describe()
    model = TwoLayer()
    inject(model, TopKActivation, {"k": 8})
    attach_fixed_point(model, spec)
    import pcells  # imported from the spec's directory by load_cell

    assert set(pcells.CALLS) == {(4, 1)}
    assert len(pcells.CALLS) == 1  # one table for both int8 targets (cache)
    x = torch.randn(3, 32)
    model(x)
    timing = detach_fixed_point(model)
    assert timing["down"]["cell"] == "pcells:clear[CORR=1,K=4]"
    uninject(model)
    # The table is the cell at these parameters, not at its defaults.
    fx = FixedPointLinear(nn.Linear(4, 2), spec, cell=load_cell_for(spec))
    a, b = 13, -7
    assert int(fx._table[(a + 127) * 255 + (b + 127)]) == -((91 >> 4) << 4) + 1


def load_cell_for(spec):
    from torch_model_injector.fixed_point import load_cell

    return load_cell(spec.cell, [], spec.cell_params)


def test_cell_table_cache_keys_on_params(tmp_path):
    k2 = _cell_spec(tmp_path, {"cell": "pcells:clear", "params": {"K": 2}}, "k2.json")
    k6 = _cell_spec(tmp_path, {"cell": "pcells:clear", "params": {"K": 6}}, "k6.json")
    cache: dict = {}
    lin = nn.Linear(4, 2)
    t2 = FixedPointLinear(lin, k2, cell=load_cell_for(k2), table_cache=cache)
    t6 = FixedPointLinear(lin, k6, cell=load_cell_for(k6), table_cache=cache)
    assert len(cache) == 2 and not torch.equal(t2._table, t6._table)
    again = FixedPointLinear(lin, k2, cell=load_cell_for(k2), table_cache=cache)
    assert len(cache) == 2 and torch.equal(again._table, t2._table)


def test_without_params_behaviour_is_unchanged(tmp_path):
    spec = _cell_spec(tmp_path, {"cell": "pcells:plain"})
    assert spec.cell_params == {} and spec.cell_label == "pcells:plain"
    fn = load_cell_for(spec)
    assert fn.__name__ == "plain"  # the function itself, not a partial


@pytest.mark.parametrize(
    "params, match",
    [
        ([4], "object of keyword arguments"),
        ({"K": [1, 2]}, "JSON scalar"),
        ({"K": None}, "JSON scalar"),
        ({"K": {"x": 1}}, "JSON scalar"),
        ({"K": float("nan")}, "JSON scalar"),
        ({"not-an-id": 1}, "keyword argument name"),
        ({"a": 1}, "keyword argument name"),
    ],
)
def test_cell_params_validation(params, match):
    raw = {
        "format": 1,
        "quant": {"input": INT8_ROW, "weight": INT8_ROW},
        "arithmetic": {"cell": "m:f", "params": params},
    }
    with pytest.raises(SpecError, match=match):
        load_shared_spec(raw)


def test_cell_params_need_a_cell_and_a_twin_that_takes_them(tmp_path):
    raw = {"format": 1, "quant": {"input": INT8_ROW, "weight": INT8_ROW}}
    with pytest.raises(SpecError, match="needs a module:function cell"):
        load_shared_spec({**raw, "arithmetic": {"cell": "exact", "params": {"K": 1}}})
    with pytest.raises(SpecError, match="takes 'cell' and 'params' only"):
        load_shared_spec({**raw, "arithmetic": {"cell": "m:f", "k": 1}})
    spec = _cell_spec(tmp_path, {"cell": "pcells:plain", "params": {"K": 4}})
    model = TwoLayer()
    inject(model, TopKActivation, {"k": 8})
    with pytest.raises(SpecError, match=r"pcells:plain\[K=4\]: the twin does not take"):
        attach_fixed_point(model, spec)
    uninject(model)
    spec = _cell_spec(tmp_path, {"cell": "pcells:clear", "params": {"K": 2, "flag": True}})
    assert spec.cell_label == "pcells:clear[K=2,flag=true]"


# --------------------------------------------------------------------------- record role
def _doc(spec_raw=None, policy=None, cell_targets=None, targets=("a", "b"), ref=None, meta=None,
         law=False):
    """A result document; ``law=True`` records the law as the evaluator writes it now, else
    the document is one written before laws were named (computed with ``div``)."""
    shared = None
    if spec_raw is not None:
        parsed = load_shared_spec(spec_raw)
        cell_on = list(targets) if cell_targets is None else list(cell_targets)
        shared = {
            "path": "/s/spec.json",
            "content": spec_raw,
            "fixed_point": parsed.fixed_point,
            "numerics": parsed.describe(),
            "targets": list(targets) if parsed.fixed_point else [],
            "cell_targets": cell_on if parsed.cell != "exact" else [],
        }
        if law:
            shared["law"] = parsed.law if parsed.fixed_point else None
    return {
        "label": "lbl",
        "results": {"wikitext": {"word_perplexity,none": 14.86}},
        "injector": {
            "spec": policy,
            "injected_targets": list(targets) if policy else [],
            "summary": {},
            "shared_spec": shared,
            "reference_spec": ref,
        },
        "_run_meta": {"model": "m", "tasks": ["wikitext"], "limit": 8, "max_length": 2048}
        | (meta or {}),
    }


IDENTITY = {"policy": "identity", "config": {}, "include": ["*mlp.down_proj"]}
FXP = {"format": 1, "quant": {"input": INT8_ROW, "weight": INT8_ROW}}
OR_K4 = {**FXP, "arithmetic": {"cell": "or_cells:mul_or_sm", "params": {"K": 4, "CORR": 0}}}


def test_record_role_and_variant_follow_the_design():
    float_dense = record_fields(_doc())
    assert (float_dense["role"], float_dense["variant"]) == ("baseline", "dense")
    exact = record_fields(_doc({**FXP, "arithmetic": {"cell": "exact"}}, IDENTITY))
    assert exact["role"] == "baseline"
    assert exact["variant"] == "identity+fxp-int8row+exact"
    approx = record_fields(_doc(OR_K4, IDENTITY))  # identity policy, approximate cell
    assert approx["role"] == "candidate"
    assert approx["variant"] == "identity+fxp-int8row+or_cells:mul_or_sm[CORR=0,K=4]"
    assert approx["params"] == {"K": 4, "CORR": 0}
    one = record_fields(
        _doc(
            OR_K4,
            IDENTITY,
            cell_targets=["model.layers.10.mlp.down_proj"],
            targets=("model.layers.9.mlp.down_proj", "model.layers.10.mlp.down_proj"),
        )
    )
    assert one["variant"].endswith("[CORR=0,K=4]@model.layers.10.mlp.down_proj")
    assert one["role"] == "candidate"
    topk = {"policy": "topk_activation", "config": {"k": 704, "tie": "low_index"}}
    sparse = record_fields(_doc({**FXP, "arithmetic": {"cell": "exact"}}, topk))
    assert sparse["role"] == "candidate"
    assert sparse["variant"] == "topk_activation-k704-tielow_index+fxp-int8row+exact"
    float_pol = record_fields(_doc(None, topk))
    assert (float_pol["role"], float_pol["variant"]) == (
        "candidate",
        "topk_activation-k704-tielow_index",
    )
    mixed = {"input": INT8_ROW, "weight": {**INT8_ROW, "dtype": "int4"}}
    m = record_fields(_doc({"format": 1, "quant": mixed}, IDENTITY))
    assert m["variant"] == "identity+fxp-int8row-int4row+exact" and m["role"] == "baseline"


def test_record_role_with_a_reference_spec():
    from torch_model_injector.eval.evaluator import reference_block

    ref = reference_block(load_shared_spec({**FXP, "arithmetic": {"cell": "exact"}}))
    assert ref["quant"] == {"input": INT8_ROW, "weight": INT8_ROW} and ref["law"] == "vllm"
    # a document written before laws (div) against today's reference (vllm): another design
    assert record_fields(_doc(FXP, IDENTITY, ref=ref))["role"] == "candidate"
    old_ref = {k: v for k, v in ref.items() if k != "law"}  # a reference block of that time
    assert record_fields(_doc(FXP, IDENTITY, ref=old_ref))["role"] == "baseline"
    same = {
        "format": 1,
        "quant": {
            "input": {"scale": "per_row_absmax"},  # defaults fill in
            "weight": INT8_ROW,
        },
    }
    assert record_fields(_doc(same, IDENTITY, ref=ref, law=True))["role"] == "baseline"
    int4 = {"format": 1, "quant": {"input": INT8_ROW, "weight": {**INT8_ROW, "dtype": "int4"}}}
    assert record_fields(_doc(int4, IDENTITY))["role"] == "baseline"  # no reference: any quant
    assert record_fields(_doc(int4, IDENTITY, ref=ref, law=True))["role"] == "candidate"
    assert record_fields(_doc(None, None, ref=ref))["role"] == "candidate"  # float != int8 ref
    div = {**FXP, "quant": {**FXP["quant"], "law": "div"}}
    assert record_fields(_doc(div, IDENTITY, ref=ref, law=True))["role"] == "candidate"
    rec = record_fields(_doc(OR_K4, IDENTITY, ref=ref, law=True))
    assert rec["role"] == "candidate" and "reference spec" in rec["note"]
    with pytest.raises(SpecError, match="exact arithmetic"):
        reference_block(load_shared_spec(OR_K4))


def test_record_params_cell_name_clash_and_workload():
    spec = {**OR_K4, "params": {"K": 704}}
    rec = record_fields(_doc(spec, IDENTITY, meta={"softmax_dtype": "float32"}))
    assert rec["params"] == {"K": 704, "cell_K": 4, "CORR": 0}
    assert rec["workload"] == "m:wikitext:limit=8:max_length=2048:logprob=float32"
    old = record_fields(_doc(spec, IDENTITY, meta={"softmax_dtype": "model"}))
    assert old["workload"] == "m:wikitext:limit=8:max_length=2048"


def test_old_documents_still_give_a_record():
    """A document written before cell params and the reference spec (approx-mul study)."""
    doc = _doc(
        {**FXP, "arithmetic": {"cell": "or_cells:mul_or_sm_k4"}}, IDENTITY, cell_targets=["b"]
    )
    del doc["injector"]["reference_spec"]
    rec = record_fields(doc)
    assert rec["role"] == "candidate"
    assert rec["variant"] == "identity+fxp-int8row+or_cells:mul_or_sm_k4@b"
    assert rec["params"] == {} and rec["workload"] == "m:wikitext:limit=8:max_length=2048"
