"""Fast twins (int8 matmul, residual table), unit in the loop, streaming statistics."""

import json
import sys

import numpy as np
import pytest
import torch
from torch import nn

from torch_model_injector import inject, uninject
from torch_model_injector.eval.evaluator import _policy_label, record_fields
from torch_model_injector.fixed_point import (
    FixedPointLinear,
    attach_fixed_point,
    cell_table,
    detach_fixed_point,
    load_shared_spec,
    quantize,
)
from torch_model_injector.intkernels import (
    INT32_SAFE_TERMS,
    int8_matmul,
    residual_table,
    table_matmul,
)
from torch_model_injector.policies import TopKActivation, get_policy
from torch_model_injector.policy import Identity
from torch_model_injector.spec import SpecError
from torch_model_injector.stream_stats import bits_signed, stats_path, write
from torch_model_injector.unit import UnitModel
from torch_model_injector.units import vector_matvec as vm

INT8_ROW = {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=[pytest.mark.gpu, CUDA])]
VM = "torch_model_injector.units.vector_matvec:matvec"


def shared(cell="exact", params=None, tmp_path=None, cell_params=None):
    raw = {"format": 1, "params": params or {}, "quant": {"input": INT8_ROW, "weight": INT8_ROW}}
    raw["arithmetic"] = {"cell": cell, **({"params": cell_params} if cell_params else {})}
    if tmp_path is None:
        return load_shared_spec(raw)
    f = tmp_path / "spec.json"
    f.write_text(json.dumps(raw))
    return load_shared_spec(f)


# ------------------------------------------------------------------ cells used here
def or_sm(a, b, K=6):  # noqa: N803
    """A sign-magnitude lower-OR multiplier (as the approx-mul study's): the K low
    partial-product columns of |a|·|b| are ORed, not summed; odd in a and in b."""
    a, b = np.broadcast_arrays(np.asarray(a, np.int64), np.asarray(b, np.int64))
    ma, mb = np.abs(a), np.abs(b)
    mask = (1 << K) - 1
    high = np.zeros_like(ma)
    low = np.zeros_like(ma)
    for j in range(8):
        row = (ma * ((mb >> j) & 1)) << j
        high += row & ~mask
        low |= row & mask
    mag = high + low
    return np.where((a < 0) ^ (b < 0), -mag, mag)


def biased(a, b):
    """Not zero-preserving and not odd: every product plus one."""
    return np.asarray(a, np.int64) * np.asarray(b, np.int64) + 1


def wide_error(a, b):
    """An error far beyond one int8 digit (three digits)."""
    p = np.asarray(a, np.int64) * np.asarray(b, np.int64)
    return p + 70001 * (np.asarray(a) % 3 == 1) - 5 * np.asarray(b)


def brute(fn, q, w):
    qn = q.detach().cpu().numpy().astype(np.int64)
    wn = w.detach().cpu().numpy().astype(np.int64)
    return fn(qn[:, None, :], wn[None]).sum(-1)


# ------------------------------------------------------------------ int8 matmul
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("m", [1, 17, 24, 40])
def test_int8_matmul_exact_on_awkward_shapes(device, m):
    g = torch.Generator().manual_seed(m)
    a = torch.randint(-127, 128, (m, 77), generator=g, dtype=torch.int8)
    b = torch.randint(-127, 128, (13, 77), generator=g, dtype=torch.int8)
    ref = a.long() @ b.long().T
    got = int8_matmul(a.to(device), b.to(device)).cpu()
    assert got.dtype == torch.int64 and torch.equal(got, ref)


@pytest.mark.gpu
@CUDA
def test_int8_matmul_splits_the_inner_dimension_before_int32_overflows():
    k = INT32_SAFE_TERMS + 40
    a = torch.full((32, k), -128, dtype=torch.int8, device="cuda")
    b = torch.full((8, k), -128, dtype=torch.int8, device="cuda")
    got = int8_matmul(a, b)
    assert int(got[0, 0]) == 128 * 128 * k > 2**31  # beyond int32


# ------------------------------------------------------------------ residual table
def test_residual_table_digits_reconstruct_the_error():
    for fn, odd in ((or_sm, True), (biased, False), (wide_error, False)):
        table = cell_table(fn, 127, 127)
        plan = residual_table(table, 127, 127)
        assert plan.odd is odd
        a = np.arange(-127, 128)[:, None]
        err = table - a * np.arange(-127, 128)[None]
        rebuilt = sum(plan.digits[d].astype(np.int64) * 256**d for d in range(plan.n_digits))
        assert np.array_equal(rebuilt, err)
    assert residual_table(cell_table(wide_error, 127, 127), 127, 127).n_digits == 3
    exact = residual_table(cell_table(lambda a, b: a * b, 127, 127), 127, 127)
    assert exact.values == [] and exact.n_digits == 0
    sm = residual_table(cell_table(or_sm, 127, 127), 127, 127)
    assert 0 not in sm.values and all(v > 0 for v in sm.values)  # magnitudes
    assert 1 not in sm.values and 64 not in sm.values  # one partial-product row: no error


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fn", [or_sm, biased, wide_error])
def test_table_matmul_equals_brute_force(device, fn):
    g = torch.Generator().manual_seed(7)
    q = torch.randint(-127, 128, (37, 200), generator=g).float()
    q[:, ::4] = 0
    w = torch.randint(-127, 128, (24, 200), generator=g, dtype=torch.int8)
    plan = residual_table(cell_table(fn, 127, 127), 127, 127)
    got = table_matmul(q.to(device), w.to(device), plan).cpu().numpy()
    assert np.array_equal(got, brute(fn, q, w))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("restrict", [0.0, 0.5, 1.0])
def test_table_matmul_row_and_column_restriction_is_exact(device, restrict):
    g = torch.Generator().manual_seed(9)
    q = torch.randint(-6, 7, (50, 120), generator=g).float()
    q[3, 7], q[40, 7], q[11, 90] = 101, -101, 77  # rare values in few rows and columns
    w = torch.randint(-127, 128, (40, 120), generator=g, dtype=torch.int8)
    for fn in (or_sm, biased):
        plan = residual_table(cell_table(fn, 127, 127), 127, 127)
        got = table_matmul(q.to(device), w.to(device), plan, restrict=restrict).cpu().numpy()
        assert np.array_equal(got, brute(fn, q, w))


@pytest.mark.parametrize("device", DEVICES)
def test_fixed_point_modes_agree_and_every_call_is_checked(device):
    torch.manual_seed(2)
    lin = nn.Linear(96, 16, bias=False).to(device)
    x = torch.randn(9, 96, device=device)
    spec = shared(cell="m:f")
    q = quantize(x, spec.input)[0]
    outs = {}
    for mode in ("table", "gather", "direct"):
        fx = FixedPointLinear(lin, spec, cell=or_sm, cell_mode=mode, name="t")
        outs[mode] = fx.accumulate(q).cpu()
        fx(x)
        assert fx.checked_rows == 2 and fx.checked_products == 2 * 16 * 96
        assert fx.describe()["mode"] == mode
    assert torch.equal(outs["table"], outs["gather"]) and torch.equal(outs["table"], outs["direct"])
    assert np.array_equal(outs["table"].numpy().astype(np.int64), brute(or_sm, q, fx.w_int))
    assert FixedPointLinear(lin, spec, cell=or_sm).mode == "table"  # auto


def test_check_catches_a_fast_path_that_disagrees_with_the_twin():
    lin = nn.Linear(32, 8, bias=False)
    fx = FixedPointLinear(lin, shared(cell="m:f"), cell=or_sm, check_rows=4, name="layer")
    fx._plan.digits[0] = 0  # corrupt the error table the fast path uses
    fx._dev.clear()
    with pytest.raises(RuntimeError, match="table path disagrees with the cell twin"):
        fx(torch.randn(5, 32))
    off = FixedPointLinear(lin, shared(cell="m:f"), cell=or_sm, check_rows=0)
    off(torch.randn(5, 32))
    assert off.checked_rows == 0


# ------------------------------------------------------------------ vector unit golden model
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"K": 9},
        {"ACC_W": 15, "LANES": 4},  # saturates
        {"ACC_W": 15, "LANES": 4, "SAT": 0},  # wraps
        {"ACC_W": 14, "LANES": 3, "K": 20},  # lanes not dividing n_in, selection
        {"ACC_W": 17, "LANES": 2},  # 86 of 168 lane accumulators can overflow, 2 adds do
    ],
)
def test_vector_matvec_torch_fast_path_equals_numpy(device, params):
    g = torch.Generator().manual_seed(11)
    x = torch.randint(-127, 128, (12, 50), generator=g)
    x[:, 30:] = torch.randint(-3, 4, (12, 20), generator=g)  # ties at small magnitudes
    w = torch.randint(-127, 128, (7, 50), generator=g)
    ref = vm.matvec(x.numpy(), w.numpy(), **params)
    got = vm.matvec_torch(x.to(device), w.to(device), **params)
    assert np.array_equal(got["out"].cpu().numpy(), ref["out"])
    assert np.array_equal(got["saturated"].cpu().numpy(), ref["saturated"])
    assert np.all(got["acc_bound"].cpu().numpy() >= ref["acc_hwm"])
    if "K" in params:
        assert np.array_equal(got["selected"].cpu().numpy(), ref["selected"])
        assert (ref["selected"].sum(-1) == params["K"]).all()
    if params.get("ACC_W", 32) == 32:
        xs = np.where(ref.get("selected", True), x.numpy(), 0)
        assert np.array_equal(ref["out"], xs @ w.numpy().T) and ref["saturated"].sum() == 0
    else:
        assert ref["saturated"].sum() > 0


def test_vector_matvec_order_matters_only_after_overflow():
    x = np.array([[100, 100, -100, -100]])
    w = np.array([[100, 100, 100, 100]])
    one_lane = vm.matvec(x, w, LANES=1, ACC_W=15)  # 10000 + 10000 saturates at 16383
    assert int(one_lane["out"][0, 0]) == 16383 - 20000 and one_lane["saturated"][0] == 1
    assert int(one_lane["acc_hwm"][0]) == 20000 and bits_signed(20000) == 16
    two_lanes = vm.matvec(x, w, LANES=2, ACC_W=15)  # lanes: (100*100 - 100*100) twice
    assert int(two_lanes["out"][0, 0]) == 0 and two_lanes["saturated"][0] == 0


def test_vector_matvec_tie_rule_matches_topk_activation_low_index():
    x = torch.tensor([[3, -5, 5, 1, -5, 2, 5], [0, 0, 0, 0, 1, 0, 0]])
    mask = vm.select_np(x.numpy(), 3)
    policy = TopKActivation(k=3, tie="low_index")
    kept = policy.select(x.float())
    ref = np.zeros_like(mask)
    np.put_along_axis(ref, kept.numpy(), True, axis=-1)
    assert np.array_equal(mask, ref)
    assert mask[0].tolist() == [False, True, True, False, True, False, False]
    with pytest.raises(ValueError, match="tie rules"):
        vm.matvec(x.numpy(), x.numpy(), TIE="random")


# ------------------------------------------------------------------ unit in the loop
class TwoLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        torch.manual_seed(5)
        self.up = nn.Linear(32, 64)
        self.down = nn.Linear(64, 16)

    def forward(self, x):
        return self.down(torch.relu(self.up(x)))


def _run(policy, config, spec, x, device="cpu", **attach):
    from torch_model_injector import collect_stats

    model = TwoLayer().to(device)
    inject(model, policy, config, include=["down"])
    attach_fixed_point(model, spec, **attach)
    with torch.no_grad():
        y = model(x.to(device)).cpu()
    stats = {}
    timing = detach_fixed_point(model, stats)
    per = collect_stats(model)
    uninject(model)
    return y, timing, stats, per


@pytest.mark.parametrize("device", DEVICES)
def test_unit_model_reproduces_the_fixed_point_paths(device):
    x = torch.randn(6, 32)
    spec = shared()

    def run(policy, config):
        return _run(policy, config, spec, x, device)

    dense, _, _, _ = run(Identity, None)
    unit, timing, _, per = run(UnitModel, {"model": VM})
    assert torch.equal(unit, dense)  # 32-bit accumulators never saturate here
    assert timing["down"]["unit"]["path"] == "torch"
    assert timing["down"]["unit"]["checked_rows"] == 2
    topk, _, _, _ = run(TopKActivation, {"k": 8, "tie": "low_index"})
    sel, _, _, per = run(UnitModel, {"model": VM, "params": {"K": 8}})
    assert torch.equal(sel, topk)
    st = per["down"]["stats"]
    assert st["selected_density"] == pytest.approx(8 / 64) and st["saturated"] == 0
    numpy_only, timing, _, _ = run(UnitModel, {"model": VM, "fast": "numpy", "chunk_rows": 4})
    assert torch.equal(numpy_only, dense) and timing["down"]["unit"]["path"] == "numpy"
    chunked, _, _, _ = run(UnitModel, {"model": VM, "chunk_rows": 4})  # 6 rows: 4 + 2
    assert torch.equal(chunked, dense)
    narrow, _, _, per = run(UnitModel, {"model": VM, "params": {"ACC_W": 10}})
    assert per["down"]["stats"]["saturated"] > 0 and not torch.equal(narrow, dense)


def test_unit_model_params_from_the_shared_spec_and_conflicts(tmp_path):
    x = torch.randn(4, 32)
    spec = shared(params={"K": 8, "N_IN": 64})  # N_IN is not a parameter of matvec
    _, _, _, per = _run(UnitModel, {"model": VM}, spec, x)
    assert per["down"]["stats"]["unit_params"] == {"K": 8}
    with pytest.raises(SpecError, match="disagrees with the shared spec"):
        _run(UnitModel, {"model": VM, "params": {"K": 4}}, spec, x)
    with pytest.raises(SpecError, match="takes no parameter"):
        _run(UnitModel, {"model": VM, "params": {"LANE": 4}}, shared(), x)
    with pytest.raises(SpecError, match="supplies the unit's arithmetic"):
        _run(UnitModel, {"model": VM}, shared(cell="cells:mul", tmp_path=_cells(tmp_path)), x)


def _cells(tmp_path):
    (tmp_path / "cells.py").write_text("def mul(a, b):\n    return a * b\n")
    sys.modules.pop("cells", None)
    return tmp_path


def test_unit_model_refuses_the_float_path():
    model = TwoLayer()
    inject(model, UnitModel, {"model": VM}, include=["down"])
    with pytest.raises(RuntimeError, match="computes on integers"):
        model(torch.randn(2, 32))
    uninject(model)


GOLDEN = """
import numpy as np
import torch

def matvec(x, w, SHIFT=0):
    return {"out": (x @ w.T) >> SHIFT, "saturated": np.zeros(len(x), dtype=np.int64)}

def matvec_torch(x, w, SHIFT=0):
    out = (x @ w.T) >> SHIFT
    if BROKEN:
        out[-1, 0] += 1
    return {"out": out, "saturated": torch.zeros(len(x), dtype=torch.long)}

BROKEN = False
"""


def test_a_study_golden_model_from_the_spec_directory_and_a_broken_fast_path(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "golden_mv.py").write_text(GOLDEN)
    sys.modules.pop("golden_mv", None)
    spec = shared(params={"SHIFT": 2}, tmp_path=tmp_path)  # spec.json at the study root
    x = torch.randn(5, 32)
    y, timing, _, per = _run(UnitModel, {"model": "golden_mv:matvec"}, spec, x)
    assert per["down"]["stats"]["unit_params"] == {"SHIFT": 2}
    assert timing["down"]["unit"]["source"].endswith("model/golden_mv.py")
    import golden_mv

    golden_mv.BROKEN = True
    with pytest.raises(RuntimeError, match="disagrees with the NumPy golden model on 'out'"):
        _run(UnitModel, {"model": "golden_mv:matvec", "check_rows": 5}, spec, x)
    golden_mv.BROKEN = False
    with pytest.raises(SpecError, match="cannot import"):
        _run(UnitModel, {"model": "nope_mod:f"}, spec, x)


def test_unit_model_config_validation_and_label():
    assert get_policy("unit_model") is UnitModel
    for bad in ({"model": "nocolon"}, {"model": VM, "fast": "gpu"}, {"model": VM, "chunk_rows": 0}):
        with pytest.raises(ValueError):
            UnitModel(**bad)
    p = UnitModel(model=VM, params={"K": 8, "ACC_W": 24})
    assert _policy_label([(p.name, p.config)]) == "unit_model-vector_matvec.matvec-ACC_W24-K8"


def test_unit_record_names_the_model_and_its_params():
    x = torch.randn(4, 32)
    spec = shared(params={"K": 8})
    _, timing, _, per = _run(UnitModel, {"model": VM, "params": {"ACC_W": 24}}, spec, x)
    doc = {
        "injector": {
            "spec": {"policy": "unit_model", "config": {"model": VM, "params": {"ACC_W": 24}}},
            "injected_targets": ["down"],
            "per_target": per,
            "summary": {},
            "shared_spec": {
                "path": None,
                "content": spec.raw,
                "fixed_point": True,
                "numerics": spec.describe(),
                "targets": ["down"],
                "cell_targets": [],
                "per_target": timing,
            },
        },
        "results": {"wikitext": {"word_perplexity,none": 15.0}},
        "_run_meta": {
            "model": "m",
            "tasks": ["wikitext"],
            "limit": 8,
            "max_length": 2048,
            "softmax_dtype": "float32",
        },
    }
    rec = record_fields(doc)
    assert rec["role"] == "candidate" and rec["params"] == {"ACC_W": 24, "K": 8}
    assert rec["variant"].startswith("unit_model-vector_matvec.matvec-ACC_W24+fxp-int8row+exact")
    assert f"unit golden model {VM} on 1 target(s) (torch path)" in rec["note"]
    assert rec["workload"].endswith(":logprob=float32")


# ------------------------------------------------------------------ streaming statistics
def test_stream_stats_histograms_ranges_and_bounds(tmp_path):
    x = torch.randn(7, 32)
    _, _, stats, _ = _run(TopKActivation, {"k": 8}, shared(), x, stream_stats=True)
    st = stats["down"]
    assert st["rows"] == 7 and st["calls"] == 1
    assert sum(st["input_int"]["counts"]) == 7 * 64
    assert sum(st["weight_int"]["counts"]) == 16 * 64 and st["weight_int"]["max"] == 127
    nnz = st["nonzero_inputs_per_row"]
    assert nnz["rows"] == 7 and nnz["max"] <= 8
    acc = st["acc"]
    assert acc["abs_sum_max"] >= acc["abs_max"] > 0
    assert acc["bits"] == bits_signed(acc["abs_max"])
    _, _, ustats, _ = _run(
        UnitModel, {"model": VM, "params": {"K": 8, "ACC_W": 12}}, shared(), x, stream_stats=True
    )
    u = ustats["down"]
    assert u["selected"]["per_row"]["values"] == {"8": 7}
    assert 0 <= u["selected"]["per_input_frequency"]["max"] <= 1
    assert u["unit"]["saturated"] > 0 and u["unit"]["acc_bound_max"] > 2**11
    assert "abs_sum_max" not in u["acc"]  # the unit's own bound instead
    p = write(stats_path(tmp_path / "run.json"), stats, {"label": "run"})
    assert p.name == "run.stream.json"
    doc = json.loads(p.read_text())
    assert doc["kind"] == "stream-stats" and doc["targets"]["down"]["rows"] == 7
