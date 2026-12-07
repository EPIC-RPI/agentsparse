"""The clean-versus-approximate harness (``approx_check``) on a tiny Llama built from a
config (no download, CPU): its integer laws equal the hardware framework's goldens, the
replaced forwards in clean mode equal the untouched model bit for bit, the model is
restored afterwards, and a report has its fields. Needs ``agentsparse`` on the path (the
injector suite runs with it: ``PYTHONPATH=.:<agentsparse>``)."""

from __future__ import annotations

import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")
asp_silu = pytest.importorskip("agentsparse.harness.lib.model.asp_silu")
fx = pytest.importorskip("agentsparse.harness.lib.model.fable5_fx")

from torch_model_injector import approx_check as ac  # noqa: E402


@pytest.fixture(scope="module")
def tiny():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(hidden_size=64, intermediate_size=160, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, vocab_size=300,
                      max_position_embeddings=128, attn_implementation="eager")
    model = LlamaForCausalLM(cfg).to(torch.bfloat16).eval()
    with torch.no_grad():  # gate values well beyond +8, so the fx_silu rail is reached
        for lyr in model.model.layers:
            lyr.mlp.gate_proj.weight.mul_(40)
    r = random.Random(1)
    seqs = [[1, *(r.randrange(2, 300) for _ in range(31))] for _ in range(3)]
    return model, seqs


def test_vectorised_silu_laws_are_the_goldens():
    q = torch.arange(-(1 << 20), 1 << 20, dtype=torch.int64)
    got = ac.silu_law(q, list(asp_silu.knots()), clip16=False).numpy()
    assert (got == asp_silu.silu_np(q.numpy())).all()  # every 21-bit input
    r = random.Random(3)
    xs = [r.randrange(-(1 << 20), 1 << 20) for _ in range(20000)] + [0, 8 << 12, -(1 << 20)]
    got = ac.silu_law(torch.tensor(xs), list(fx.sigmoid_table()), clip16=True).tolist()
    assert got == [fx.silu_q(x) for x in xs]


def test_fp32_values_reach_the_cells_exactly():
    v = torch.tensor(np.random.default_rng(0).uniform(1e-7, 80, 5000), dtype=torch.float32)
    m, p = ac.to_mant_exp(v)
    assert (m < 1 << 24).all() and (m >= 1 << 23).all()
    assert all(mi * 2.0 ** -pi == vi for mi, pi, vi in zip(m.tolist(), p.tolist(),
                                                           v.double().tolist(), strict=True))
    got = ac.cell_apply(fx.rsqrt_q, v[:50])
    r, e = fx.rsqrt_q(int(m[7]), int(p[7]))
    assert float(got[7]) == r * 2.0 ** (e - 30)
    assert float((got * torch.sqrt(v[:50].double()) - 1).abs().max()) < 3e-9


def test_clean_mode_is_the_untouched_model_and_restore_is_complete(tiny):
    model, seqs = tiny
    assert ac.self_check(model, None, seqs, "cpu") == {
        "rsqrt_fx": True, "silu_asp": True, "untouched_twice": True}
    for op in ac.OPS:
        with ac.replaced(model, ac.Run(op)):
            pass
    for mod in model.modules():
        assert "forward" not in mod.__dict__
    assert all(type(lyr.mlp.act_fn).__name__ == "SiLUActivation"
               for lyr in model.model.layers)


@pytest.mark.parametrize("op", ac.OPS)
def test_report_of_each_operation(tiny, op):
    model, seqs = tiny
    rep = ac.check(model, None, op, seqs, "cpu")
    assert rep["sequences"] == 3 and rep["tokens_scored"] == 3 * 31
    lo, hi = rep["ci95_dll_per_token"]
    assert lo <= rep["mean_dll_per_token"] <= hi
    assert rep["passes"] == (lo >= -ac.PASS_NATS and hi <= ac.PASS_NATS)
    assert len(rep["per_layer_rel_rms_mean"]) == 3  # embeddings, 2 layers (last after norm)
    assert rep["per_layer_rel_rms_mean"][0] == 0.0  # the embeddings are not touched
    ops = rep["per_op"]
    assert ops["calls"] > 0 and ops["elements"] > 0
    if op.startswith("silu"):
        assert ops["spot_checked_against_scalar_golden"] > 0
    if op == "rsqrt_fx":
        assert ops["max_rel_vs_exact"] < 3e-9  # the cell, against 1/sqrt in float64
    if op == "actrecip_fx":
        assert ops["activation_codes"] > 0
        assert ops["max_rel_diff"] < 1e-7  # fx_recip within a float32 ulp of 127/absmax
    if op == "silu_fx":  # the rail: gate values above +8 come out as 7.99976
        assert ops["max_abs_diff"] > 1.0
    if op == "silu_asp":
        assert ops["max_abs_diff"] < 0.1


# --- the W8A8 law is the shared implementation (decision I8 follow-up) ---------------------


def _devices():
    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda:0")
    return devs


@pytest.mark.parametrize("device", _devices())
def test_w8a8_clean_is_the_shared_fixed_point_linear_bit_for_bit(device):
    """actrecip_fx's clean W8A8 projection is FixedPointLinear under the vllm law, and
    both equal the NumPy golden (sharedspec) bit for bit, on CPU and on CUDA. The copy it
    replaced computed ``amax / 127`` with a Python int, which on CUDA is ``absmax *
    fl(1/127)``: it differs from ``fl32(absmax / 127)`` on some rows (shown here)."""
    from torch_model_injector import sharedspec
    from torch_model_injector.fixed_point import FixedPointLinear

    g = torch.Generator().manual_seed(5)
    lin = torch.nn.Linear(256, 96, bias=False)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(96, 256, generator=g) * 0.05)
    lin = lin.to(device=device, dtype=torch.bfloat16)
    # many rows, so that some absmax / 127 roundings differ between the two rules
    x = (torch.randn(512, 256, generator=g) * torch.rand(512, 1, generator=g) * 9
         ).to(device=device, dtype=torch.bfloat16)
    x[3] = 0  # a zero row: codes 0, scale 1
    run = ac.Run("actrecip_fx")
    hw = ac._W8A8Linear(lin, run)
    y = hw(x)
    ref = FixedPointLinear(lin, ac.w8a8_spec(), check_rows=0)(x)
    assert torch.equal(y, ref)
    # the NumPy golden of the same law
    spec = ac.w8a8_spec()
    xn = x.float().cpu().numpy()
    wn = lin.weight.detach().float().cpu().numpy()
    qx, sx = sharedspec.quantize_array(xn, spec.input)
    qw, sw = sharedspec.quantize_array(wn, spec.weight)
    acc = qx.astype(np.int64) @ qw.astype(np.int64).T
    out = sharedspec.dequantize_array(acc, sx, sw, "vllm")
    gold = torch.from_numpy(out).to(torch.bfloat16)
    assert torch.equal(y.cpu(), gold)
    if device.startswith("cuda"):
        amax = x.float().abs().amax(dim=1, keepdim=True)
        old = torch.where(amax > 0, amax / 127, torch.ones_like(amax))  # the old copy
        assert not torch.equal(old.cpu().reshape(-1), torch.from_numpy(sx.reshape(-1)))


def test_second_mark_is_off_by_default_and_fails_the_control():
    rep = {"greedy_agreement": 0.9694525904203324, "passes": True,
           "per_layer_rel_rms_mean": [0.0, 0.01, 0.06859084311872721]}  # silu_fx, 8B
    sm = ac.second_mark(rep)
    assert sm["passes"] is False and sm["min_greedy_agreement"] == 0.970
    assert sm["max_last_layer_rel_rms"] == 0.068 and "silu_fx" in sm["from"]
    floor = {"greedy_agreement": 0.9883919843597263,  # rsqrt_fx, 8B: the bf16 floor
             "per_layer_rel_rms_mean": [0.0, 0.016690654447302222]}
    assert ac.second_mark(floor)["passes"] is True
    assert ac.second_mark(floor, {"min_greedy_agreement": 0.99,
                                  "max_last_layer_rel_rms": 0.1})["passes"] is False


def test_report_carries_the_second_mark_only_when_asked(tiny):
    model, seqs = tiny
    rep = ac.check(model, None, "silu_asp", seqs[:2], "cpu")
    assert "second_mark" not in rep and "passes_both_marks" not in rep
    rep = ac.check(model, None, "silu_asp", seqs[:2], "cpu", dict(ac.SECOND_MARK))
    assert rep["passes_both_marks"] == (rep["passes"] and rep["second_mark"]["passes"])
    assert rep["second_mark"]["last_layer_rel_rms"] == rep["per_layer_rel_rms_mean"][-1]


def test_tmi_subcommand():
    from torch_model_injector.cli import build_parser

    args = build_parser().parse_args(["approx-check", "-m", "x", "--out", "o",
                                      "--second-mark", "--min-greedy", "0.95"])
    assert args.func is ac.run and args.second_mark and args.min_greedy == 0.95
    assert args.max_last_layer == ac.SECOND_MARK["max_last_layer_rel_rms"]
    args = build_parser().parse_args(["approx-check", "-m", "x", "--out", "o"])
    assert not args.second_mark and args.ops == "rsqrt_fx,silu_asp,actrecip_fx"


# --- regression tests from an outside review: cell operands, t table, self check ---------------


@pytest.mark.parametrize("v", [2.0 ** 24, 2.0 ** 25, 3.0 * 2 ** 30, 1.5 * 2 ** 47])
def test_large_values_reach_the_cells_at_their_value(v):
    """v >= 2**24 has p < 0 after to_mant_exp; the cell takes p >= 0, so the operand must be
    re-expressed at the same value (m * 2**-p). Before: m >> -p, which divided the value by
    2**(2k) (recip 4x / 16x off) and _spot raised. Expected: 1/v and 1/sqrt(v) in float64."""
    t = torch.tensor([v], dtype=torch.float32)
    rec = float(ac.cell_apply(fx.recip_q, t)[0])
    rs = float(ac.cell_apply(fx.rsqrt_q, t)[0])
    assert abs(rec * v - 1) < 1e-8 and abs(rs * v ** 0.5 - 1) < 1e-8
    m, p = ac.to_mant_exp(t)
    vi, pi = ac.cell_operand(int(m), int(p))
    assert 0 <= pi <= fx.P_MAX and vi * 2.0 ** -pi == v


def test_values_outside_the_cells_range_are_refused_not_altered():
    # 2**48 needs v >= 2**48 at p = 0 (the cells take v < 2**48)
    with pytest.raises(ValueError, match="outside the cells' operand range"):
        ac.cell_apply(fx.recip_q, torch.tensor([2.0 ** 48], dtype=torch.float32))
    # below 2**-40: p > 63; exact when the low mantissa bits are zero (a bf16 value) ...
    small = torch.tensor([2.0 ** -50], dtype=torch.float32)
    assert float(ac.cell_apply(fx.recip_q, small)[0]) * 2.0 ** -50 == pytest.approx(1, 1e-8)
    # ... refused when they are not (before: p clamped to 63, a different value)
    odd = torch.tensor([(1 + 2.0 ** -23) * 2.0 ** -50], dtype=torch.float32)
    with pytest.raises(ValueError, match="outside the cells' operand range"):
        ac.cell_apply(fx.recip_q, odd)


# two-sided 95 % Student t quantiles from a printed table (not from the code under test)
T_TABLE = {1: 12.706, 5: 2.571, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
           25: 2.060, 28: 2.048, 30: 2.042, 35: 2.030, 40: 2.021, 50: 2.009, 60: 2.000,
           63: 1.998, 80: 1.990, 100: 1.984, 120: 1.980, 1000: 1.962}


@pytest.mark.parametrize("df", sorted(T_TABLE))
def test_t975_never_narrows_the_interval(df):
    """An unlisted df takes the critical value of a listed df at or below it (larger: a
    wider interval). Before: the next listed df above (df=21 gave 2.064, df=100 gave 1.96)."""
    assert ac.t975(df) >= T_TABLE[df] - 5e-4
    if df in ac.T975:
        assert ac.t975(df) == ac.T975[df]


def test_run_refuses_when_its_own_self_check_fails(tiny, tmp_path, monkeypatch, capsys):
    """The clean-mode self check is a precondition of every number the run reports: a
    failing one stops the run before any report is written (before: logged, then PASS)."""
    import argparse

    import transformers

    model, seqs = tiny
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained",
                        staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained",
                        staticmethod(lambda *a, **k: model))
    monkeypatch.setattr(ac, "text_set", lambda tok, n, length: seqs[:2])
    args = argparse.Namespace(model="tiny", ops="silu_asp", sequences=2, seq_len=31,
                              device="cpu", out=str(tmp_path / "out"), second_mark=False,
                              min_greedy=None, max_last_layer=None)
    assert ac.run(args) == 0 and (tmp_path / "out" / "tiny__silu_asp.json").is_file()
    monkeypatch.setattr(ac, "self_check", lambda *a, **k: {
        "rsqrt_fx": False, "silu_asp": True, "untouched_twice": True})
    with pytest.raises(SystemExit, match="self check failed: rsqrt_fx"):
        ac.run(argparse.Namespace(**{**vars(args), "out": str(tmp_path / "bad")}))
    assert not list((tmp_path / "bad").glob("*.json"))
