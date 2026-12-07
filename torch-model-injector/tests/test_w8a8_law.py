"""The int8row linear laws (decided 2026-11-24, ``docs/W8A8_CHECKPOINT.md``).

``vllm`` (the default): input codes ``round_half_even(x * fl32(qmax / absmax))`` (one
reciprocal per token, a multiply per element), output ``s_x * fl32(s_w * fl32(acc))``.
``div`` (the law before, selectable by name): codes ``round_half_even(x / s_x)``, output
``fl32(acc) * fl32(s_x * s_w)``. Both: ``s_x = fl32(absmax / qmax)``, clamp to +-qmax.

The last test replays the per-layer captures of the published W8A8 checkpoint against the
reference runtime's own outputs; it runs when ``TMI_W8A8_OPS`` names the directory holding
``inputs.pt`` (real inputs, stored codes and scales) and ``vllm.pt`` (vLLM 0.8.4's codes,
scales and outputs on them), and is skipped otherwise.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from torch_model_injector.eval.evaluator import record_fields
from torch_model_injector.fixed_point import FixedPointLinear, quantize
from torch_model_injector.sharedspec import (
    DEFAULT_LAW,
    LAWS,
    SpecError,
    dequantize_array,
    inverse_of,
    load_shared_spec,
    quantize_array,
)

ROW = {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}


def spec(law=None, inp=ROW, weight=ROW):
    quant = {"input": inp, "weight": weight} | ({"law": law} if law else {})
    return load_shared_spec({"format": 1, "quant": quant, "arithmetic": {"cell": "exact"}})


def written_out(x, w_int, s_w, law, qmax=127):
    """Both laws written out in NumPy float32, independently of ``sharedspec``."""
    x = np.asarray(x, np.float32)
    amax = np.abs(x).max(-1, keepdims=True)
    s_x = np.where(amax > 0, amax / np.float32(qmax), np.float32(1)).astype(np.float32)
    if law == "vllm":
        r = (np.float32(qmax) / np.where(amax > 0, amax, np.float32(1))).astype(np.float32)
        r = np.where(amax > 0, r, np.float32(0)).astype(np.float32)
        q = np.clip(np.round((x * r).astype(np.float32)), -qmax, qmax)
    else:
        q = np.clip(np.round((x / s_x).astype(np.float32)), -qmax, qmax)
    acc = q.astype(np.int64) @ np.asarray(w_int, np.int64).T
    a = acc.astype(np.float32)
    s_w = np.asarray(s_w, np.float32).reshape(1, -1)
    if law == "vllm":
        y = (s_x * (s_w * a).astype(np.float32)).astype(np.float32)
    else:
        y = (a * (s_x * s_w).astype(np.float32)).astype(np.float32)
    return q.astype(np.int64), s_x, acc, y


# --------------------------------------------------------------------------- the spec
def test_the_default_law_is_vllm_and_div_stays_selectable():
    assert LAWS == ("vllm", "div") and DEFAULT_LAW == "vllm"
    new, old = spec(), spec("div")
    assert (new.law, new.input.codes, new.weight.codes) == ("vllm", "multiply", "divide")
    assert (old.law, old.input.codes, old.weight.codes) == ("div", "divide", "divide")
    assert spec("vllm").input == new.input and new.input != old.input
    # the div law's line is the one written before laws were named
    assert old.describe() == "input int8 per_row_absmax, weight int8 per_row_absmax, cell exact"
    assert new.describe().endswith(", cell exact, law vllm")
    assert new.quant_json() == old.quant_json() == {"input": ROW, "weight": ROW}
    with pytest.raises(SpecError, match="quant.law 'round'"):
        spec("round")
    with pytest.raises(SpecError, match="'input' and 'weight', exactly"):
        load_shared_spec({"format": 1, "quant": {"input": ROW, "weight": ROW, "rule": "x"}})


# --------------------------------------------------------------------------- by hand
def test_a_tie_by_hand_the_two_laws_round_differently():
    # absmax 9/64, x = absmax / 2: x * 127 / absmax is 63.5 exactly in real arithmetic.
    # div: s = fl32(0.140625 / 127) = 0.00110728351..., x / s = fl32(63.4999961...) -> 63.
    # vllm: r = fl32(127 / 0.140625) = 903.111083984375, x * r = fl32(63.49999...) = 63.5,
    #       round half to even -> 64.
    x = np.float32([[0.140625, 0.0703125]])
    new, _ = quantize_array(x, spec().input)
    old, _ = quantize_array(x, spec("div").input)
    assert new.tolist() == [[127, 64]] and old.tolist() == [[127, 63]]
    for law, want in (("vllm", 64), ("div", 63)):
        q, _ = quantize(torch.from_numpy(x), spec(law).input)
        assert q.tolist() == [[127.0, want]]


def test_the_epilogue_order_by_hand():
    # acc 850, s_x = 41/1024, s_w = fl32(1/21): the two orders differ by one float32 ulp.
    acc = np.array([[850]])
    s_x, s_w = np.float32([0.0400390625]), np.float32([1]) / np.float32([21])
    new = dequantize_array(acc, s_x, s_w, "vllm")
    old = dequantize_array(acc, s_x, s_w, "div")
    assert float(new[0, 0]) == 1.620628833770752  # s_x * fl32(s_w * 850)
    assert float(old[0, 0]) == 1.6206287145614624  # 850 * fl32(s_x * s_w)
    with pytest.raises(SpecError, match="law 'x'"):
        dequantize_array(acc, s_x, s_w, "x")


def test_saturation_zero_rows_and_no_minus_128():
    x = np.float32([[0.0, 0.0, 0.0], [-3.0, 3.0, 1.0], [-2.5, 1.0, 0.0]])
    q, s = quantize_array(x, spec().input)
    assert q[0].tolist() == [0, 0, 0] and s[0, 0] == 1  # all zero: codes 0, scale 1
    assert q.min() == -127 and q.max() == 127
    assert inverse_of(np.float32([0.0, 2.0]), 127).tolist() == [0.0, 63.5]
    qt, st = quantize(torch.from_numpy(x), spec().input)
    assert np.array_equal(qt.numpy(), q) and np.array_equal(st.numpy(), s)


# --------------------------------------------------------------------------- golden
@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("bits", [8, 4])
def test_numpy_golden_torch_and_written_out_agree(law, bits):
    rng = np.random.default_rng(bits)
    # heavy-tailed rows with exact ties: x = absmax * k / (2 qmax) for odd k
    x = (rng.standard_t(3, size=(64, 96)) * 0.37).astype(np.float32)
    qmax = 2 ** (bits - 1) - 1
    amax = np.abs(x).max(-1, keepdims=True)
    x[:, :8] = (amax * (np.arange(1, 16, 2)[:8] / np.float32(2 * qmax))).astype(np.float32)
    w = rng.integers(-qmax, qmax + 1, size=(24, 96))
    s_w = (rng.random(24) * 1e-2 + 1e-4).astype(np.float32)
    dt = f"int{bits}"
    sp = spec(law, inp={**ROW, "dtype": dt}, weight={**ROW, "dtype": dt})
    q_ref, s_ref, acc_ref, y_ref = written_out(x, w, s_w, law, qmax)
    q_np, s_np = quantize_array(x, sp.input)
    assert np.array_equal(q_np, q_ref) and np.array_equal(s_np, s_ref)
    assert np.array_equal(dequantize_array(acc_ref, s_np, s_w, law), y_ref)
    q_t, s_t = quantize(torch.from_numpy(x), sp.input)
    assert np.array_equal(q_t.numpy(), q_ref) and np.array_equal(s_t.numpy(), s_ref)
    other = written_out(x, w, s_w, "div" if law == "vllm" else "vllm", qmax)[0]
    if bits == 8:
        assert not np.array_equal(other, q_ref)  # the ties make the laws differ here
    # the linear itself, through FixedPointLinear with these weight codes
    lin = nn.Linear(96, 24, bias=False)
    fx = FixedPointLinear(lin, sp)
    fx.w_int = torch.from_numpy(w).to(torch.int8)
    fx.w_scale = torch.from_numpy(s_w).reshape(-1, 1)
    fx._dtype = torch.float32
    y = fx(torch.from_numpy(x))
    assert np.array_equal(y.numpy(), y_ref)


def test_reentry_keeps_the_codes_under_vllm():
    """entry() hands the policy fl32(q * s); __call__ quantizes that again and must find the
    same codes and scale (amax-preserving policies; FixedPointLinear's note)."""
    rng = np.random.default_rng(7)
    x = torch.from_numpy((rng.standard_normal((512, 256)) * 3).astype(np.float32))
    q1, s1 = quantize(x, spec().input)
    q2, s2 = quantize(q1 * s1, spec().input)
    assert torch.equal(q1, q2) and torch.equal(s1, s2)


@pytest.mark.parametrize("dt, amax", [("int8", 3.0e-37), ("int16", 9.0e-35)])
def test_the_degenerate_range_follows_the_reference_runtime(dt, amax):
    """``0 < absmax < qmax / FLT_MAX`` (normal float32): ``fl32(qmax / absmax)`` is +inf.
    vLLM's ``cvt.rni.sat.s8(x * r)`` saturates +-inf to +-qmax and converts the NaN of
    ``0 * inf`` to 0 (``docs/W8A8_CHECKPOINT.md``, zero-vector row), so the codes are the
    signs: written out by hand here, not by the code under test. Before the fix the torch
    path gave NaN codes (then garbage outputs) and NumPy warned and cast NaN to 0."""
    qmax = 2 ** (int(dt[3:]) - 1) - 1
    a = np.float32(amax)
    with np.errstate(over="ignore"):
        assert a >= np.finfo(np.float32).tiny and np.isinf(np.float32(qmax) / a)
    x = np.float32([[amax, amax / 2, 0.0, -amax / 4]])
    want = [qmax, qmax, 0, -qmax]
    sp = spec("vllm", inp={**ROW, "dtype": dt}, weight={**ROW, "dtype": dt})
    with np.errstate(over="raise", invalid="raise"):  # no inf/NaN warning on the way
        q_np, s_np = quantize_array(x, sp.input)
        r = inverse_of(np.float32([amax]), qmax)
    assert q_np.tolist() == [want] and float(s_np[0, 0]) == float(a / np.float32(qmax))
    assert np.isinf(r[0]) and r[0] > 0
    q_t, s_t = quantize(torch.from_numpy(x), sp.input)
    assert q_t.tolist() == [[float(v) for v in want]] and np.array_equal(s_t.numpy(), s_np)
    # with the run's (infinite) reciprocal and the scale given, as a capture is checked
    again, _ = quantize_array(x, sp.input, scale=s_np, inverse=r)
    assert again.tolist() == [want]
    # the linear: finite, and the product of these codes (not NaN, not INT64_MIN garbage)
    lin = nn.Linear(4, 2, bias=False)
    fx = FixedPointLinear(lin, sp)
    fx.w_int = torch.ones(2, 4, dtype=torch.int8 if qmax == 127 else torch.int16)
    fx.w_scale = torch.ones(2, 1)
    fx._dtype = torch.float32
    y = fx(torch.from_numpy(x))
    acc = qmax + qmax + 0 - qmax  # sum of the codes times weight codes 1
    y_ref = np.float32(s_np[0, 0]) * np.float32(acc)  # s_x * fl32(s_w * fl32(acc)), s_w = 1
    assert torch.isfinite(y).all() and y.tolist() == [[float(y_ref)] * 2]
    # the law div on the same row stays the plain proportional codes
    q_div, _ = quantize_array(x, spec("div", inp={**ROW, "dtype": dt}).input)
    assert q_div[0, 0] == qmax and abs(int(q_div[0, 1]) - qmax / 2) <= 0.5
    assert q_div[0, 2] == 0 and q_div[0, 3] == round(-qmax / 4)


def test_a_given_scale_takes_the_runs_inverse():
    x = np.float32([[0.140625, 0.0703125, -0.01]])
    q, s = quantize_array(x, spec().input)
    r = inverse_of(np.abs(x).max(-1, keepdims=True), 127)
    again, _ = quantize_array(x, spec().input, scale=s, inverse=r)
    assert np.array_equal(again, q)


# --------------------------------------------------------------------------- records
def _doc(raw, law):
    parsed = load_shared_spec(raw)
    shared = {"path": "/s/spec.json", "content": raw, "fixed_point": True,
              "numerics": parsed.describe(), "targets": ["a"], "cell_targets": []}
    if law:
        shared["law"] = parsed.law
    return {"label": "l", "results": {"wikitext": {"word_perplexity,none": 9.0}},
            "injector": {"spec": {"policy": "identity", "config": {}}, "injected_targets": ["a"],
                         "summary": {}, "shared_spec": shared, "reference_spec": None},
            "_run_meta": {"model": "m", "tasks": ["wikitext"], "limit": 1, "max_length": 64}}


def test_records_name_the_law():
    raw = {"format": 1, "quant": {"input": ROW, "weight": ROW}}
    new = record_fields(_doc(raw, law=True))
    assert new["variant"] == "identity+fxp-int8row.vllm+exact"
    assert "linear law vllm" in new["note"] and "law vllm" in new["note"]
    div = record_fields(_doc({**raw, "quant": {**raw["quant"], "law": "div"}}, law=True))
    assert div["variant"] == "identity+fxp-int8row+exact"  # the variant of before
    assert "linear law div" in div["note"] and "before laws" not in div["note"]
    # a document written before laws: its spec re-parses to today's default, but it ran div
    old = record_fields(_doc(raw, law=False))
    assert old["variant"] == "identity+fxp-int8row+exact"
    assert "linear law div" in old["note"] and "written before laws were named" in old["note"]


# --------------------------------------------------------------------------- captures
OPS = os.environ.get("TMI_W8A8_OPS")


@pytest.mark.skipif(not OPS, reason="TMI_W8A8_OPS (per-layer captures of the W8A8 "
                    "checkpoint and vLLM's outputs on them) not set")
def test_stored_codes_reproduce_the_reference_runtime_layer_by_layer():
    """Every activation code, scale and output of every captured layer equals vLLM 0.8.4's
    bit for bit under the default law (``TMI_W8A8_OPS_LAYERS``: a comma-separated subset)."""
    from torch_model_injector.compressed_checkpoint import STORED_ATTR, stored_weight

    root = Path(OPS)
    data = torch.load(root / "inputs.pt")
    ref = torch.load(root / "vllm.pt")
    only = os.environ.get("TMI_W8A8_OPS_LAYERS")
    names = [n for n in data if not only or n in only.split(",")]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert names
    report = {}
    for name in names:
        d, v = data[name], ref[name]
        x = d["x"].to(dev)
        lin = nn.Linear(d["codes"].shape[1], d["codes"].shape[0], bias=False, device=dev,
                        dtype=torch.bfloat16)
        setattr(lin, STORED_ATTR, stored_weight(d["codes"].to(dev), d["scale"].to(dev)))
        fx = FixedPointLinear(lin, spec(), name=name)
        fx._dtype = torch.bfloat16
        fx.record = True
        y = fx(x)
        q = fx.last["input_int"]
        assert torch.equal(fx.last["input_scale"].cpu(), v["x_s"].float().cpu()), name
        assert torch.equal(q.cpu(), v["x_q"].float().cpu()), name
        diff = int((y.cpu() != v["y"].cpu()).sum())
        report[name] = diff
        del fx, y, q, x
    assert report == dict.fromkeys(names, 0), report


def test_a_spec_file_without_a_law_warns(tmp_path):
    """A spec file with quant and no quant.law (all the result specs written before
    2026-11-24) is read under the default, vllm, loudly: the warning names the file and
    the law such a file meant. A file that states its law, a float spec and an inline
    object (made by code now) stay quiet."""
    import json
    import warnings

    raw = {"format": 1, "quant": {"input": ROW, "weight": ROW}}
    old = tmp_path / "old_spec.json"
    old.write_text(json.dumps(raw))
    with pytest.warns(UserWarning, match=r"old_spec\.json: no quant\.law; read under the "
                                         r"default law 'vllm'.*meant 'div'"):
        assert load_shared_spec(old).law == "vllm"
    stated = tmp_path / "stated.json"
    stated.write_text(json.dumps({**raw, "quant": {**raw["quant"], "law": "div"}}))
    floats = tmp_path / "float.json"
    floats.write_text(json.dumps({"format": 1, "params": {"K": 4}}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert load_shared_spec(stated).law == "div"
        load_shared_spec(floats)
        assert load_shared_spec(raw).law == "vllm"


def test_compare_rows_name_a_law_other_than_div():
    """``tmi compare`` of a div run and a vllm run of the same spec file: the spec column
    must tell them apart (before: both read "[fixed point: spec.json]"). It names any law
    but div, as the record's variant does, so rows of documents written before laws were
    named read as before."""
    from torch_model_injector.eval.compare import spec_short

    raw = {"format": 1, "quant": {"input": ROW, "weight": ROW}}
    old, new = _doc(raw, law=False), _doc(raw, law=True)  # new: the default, recorded
    assert spec_short(old) == "identity [fixed point: spec.json]"
    assert spec_short(new) == "identity [fixed point: spec.json, law vllm]"


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_non_finite_input_is_refused_under_both_laws_and_both_paths(law, bad):
    """A NaN or +-inf in an operand is an error (``ValueError``) under both laws, in NumPy
    and torch alike, never a silent code: before, under vllm the NaN-product step turned a
    NaN row into codes of 0 (an all-zero output row), under div torch gave NaN codes and
    NumPy cast them to 0. Only the 0 * inf of the degenerate range (x == 0) is code 0."""
    sp = spec(law)
    x = np.float32([[0.5, bad, 0.0, -0.25], [1.0, 0.5, 0.0, -1.0]])
    with pytest.raises(ValueError, match="not finite"):
        quantize_array(x, sp.input)
    with pytest.raises(ValueError, match="not finite"):  # a given scale: the run's check
        quantize_array(x, sp.input, scale=np.float32([1 / 127, 1 / 127]),
                       inverse=np.float32([127, 127]))
    with pytest.raises(ValueError, match="not finite"):
        quantize(torch.from_numpy(x), sp.input)
    lin = nn.Linear(4, 2, bias=False)
    fx = FixedPointLinear(lin, sp)
    with pytest.raises(ValueError, match="not finite"):
        fx(torch.from_numpy(x))
    ok, _ = quantize_array(x[1:], sp.input)  # the finite row alone is fine
    assert ok[0, [0, 2, 3]].tolist() == [127, 0, -127] and abs(int(ok[0, 1]) - 63.5) == 0.5
