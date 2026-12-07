"""Netlist emulation of an arithmetic cell: reading, refusals, evaluators, modes, manifest,
and the fixed-point path's ``correction`` / ``bitslice`` modes."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from torch_model_injector import inject, netlist_cuda, uninject
from torch_model_injector import netlist as N
from torch_model_injector.fixed_point import (
    FixedPointLinear,
    attach_fixed_point,
    detach_fixed_point,
    load_shared_spec,
)
from torch_model_injector.intkernels import int16_matmul, key_table_matmul
from torch_model_injector.policy import Identity
from torch_model_injector.spec import SpecError

DATA = Path(__file__).parent / "data" / "netlists"
sys.path.insert(0, str(DATA))
import twins  # noqa: E402

CUDA, CUDA_WHY = netlist_cuda.available()
INT8_ROW = {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}


def load(name: str, latency: int | None = None) -> N.Netlist:
    return N.from_yosys(DATA / f"{name}.json", latency=latency)


def all_pairs() -> tuple[np.ndarray, np.ndarray]:
    a, b, exhaustive = N.check_vectors(8, 8, True)
    assert exhaustive and a.size == 65536
    return a, b


# ── reading the netlist ────────────────────────────────────────────────────────────────


def test_reads_combinational_and_pipelined_cells():
    nl = load("mul_trunc6")
    assert (nl.w_a, nl.w_b, nl.w_y, nl.latency, nl.flops) == (8, 8, 16, 0, 0)
    assert nl.gates > 100 and set(nl.counts()) <= {"not", "and", "or", "xor", "mux"}
    p2 = load("mul_exact_p2", latency=2)
    assert p2.latency == 2 and p2.flops == 32  # registers became wires, depth checked
    a, b = all_pairs()
    assert np.array_equal(N.eval_vectors_numpy(p2, a, b, True), a * b)


def test_latency_must_match_the_registers():
    with pytest.raises(N.NetlistError, match="latency 1"):
        load("mul_exact_p2", latency=1)


def test_stateful_cell_is_refused():
    with pytest.raises(N.NetlistError, match="feedback loop.*state"):
        load("acc_state")


def test_unknown_cell_and_port_are_refused(tmp_path):
    doc = json.loads((DATA / "mul_trunc6.json").read_text())
    mod = next(iter(doc["modules"].values()))
    bad = json.loads(json.dumps(doc))
    next(iter(next(iter(bad["modules"].values()))["cells"].values()))["type"] = "$add"
    with pytest.raises(N.NetlistError, match="not a generic gate"):
        N.from_yosys(bad)
    extra = json.loads(json.dumps(doc))
    next(iter(extra["modules"].values()))["ports"]["mode"] = {"direction": "input",
                                                              "bits": [9999]}
    with pytest.raises(N.NetlistError, match="not part of the cell contract"):
        N.from_yosys(extra)
    assert "y" in mod["ports"]


def test_gate_list_is_deterministic():
    a, b = load("mul_cmp42_k4"), load("mul_cmp42_k4")
    assert a.canonical() == b.canonical() and a.digest() == b.digest()
    assert netlist_cuda.cuda_source(a, True) == netlist_cuda.cuda_source(b, True)


# ── evaluators ─────────────────────────────────────────────────────────────────────────


def test_numpy_and_torch_evaluators_match_the_twin_on_every_pair():
    nl = load("mul_trunc6")
    a, b = all_pairs()
    ref = twins.mul_trunc6(a, b)
    assert np.array_equal(N.eval_vectors_numpy(nl, a, b, True), ref)
    got = N.eval_vectors_torch(nl, torch.from_numpy(a), torch.from_numpy(b), True)
    assert np.array_equal(got.numpy(), ref)


def test_torch_bitslice_matmul_with_a_cell_nonzero_at_zero():
    nl = load("mul_cmp42_k4")
    y00 = N.cell_at_zero(nl, True)
    assert y00 == 8  # Design 2's compressor outputs 1 for four zeros: padding must cancel
    rng = np.random.default_rng(3)
    x, w = rng.integers(-127, 128, (5, 77)), rng.integers(-127, 128, (9, 77))
    per = N.eval_vectors_numpy(nl, np.repeat(x[:, None], 9, 1).ravel(),
                               np.repeat(w[None], 5, 0).ravel(), True)
    ref = per.reshape(5, 9, 77).sum(-1)
    got = N.bitslice_matmul_torch(torch.from_numpy(x), N.planes_torch(torch.from_numpy(w), 8),
                                  nl, True, y00, 77)
    assert np.array_equal(got.numpy(), ref)


def test_correction_form_is_found_and_exact():
    nl = load("mul_trunc6")
    corr, how = N.find_correction(nl, True)
    assert corr is not None and corr.exhaustive and "12 bits" in how
    assert corr.a_bits == corr.b_bits == (0, 1, 2, 3, 4, 5)
    a, b = all_pairs()
    assert np.array_equal(corr.apply(a, b), twins.mul_trunc6(a, b))
    rng = np.random.default_rng(0)
    x, w = rng.integers(-127, 128, (6, 50)), rng.integers(-127, 128, (7, 50))
    extra = key_table_matmul(corr.keys(torch.from_numpy(x), corr.a_bits),
                             corr.keys(torch.from_numpy(w), corr.b_bits), corr.table)
    ref = twins.mul_trunc6(x[:, None, :], w[None]).sum(-1)
    assert np.array_equal((x @ w.T) + extra.numpy(), ref)


def test_mode_choice():
    trunc, exact = load("mul_trunc6"), load("mul_exact_p2", latency=2)
    assert N.choose_mode(trunc, True, small=True)[0] == "table"
    assert N.choose_mode(trunc, True, small=False)[0] == "correction"
    assert N.choose_mode(trunc, True, small=False, requested="bitslice")[0] == "bitslice"
    mode, corr, _ = N.choose_mode(exact, True, small=False)
    assert mode == "correction" and corr is not None and corr.table.size == 1


def test_correction_refused_when_the_error_depends_on_too_many_bits(monkeypatch):
    corr, why = N.find_correction(load("mul_trunc6"), True, max_bits=8)
    assert corr is None and "12 operand bits" in why
    monkeypatch.setattr(N, "find_correction", lambda nl, signed: (None, "too many bits"))
    with pytest.raises(N.NetlistError, match="correction: too many bits"):
        N.choose_mode(load("mul_trunc6"), True, small=False, requested="correction")
    assert N.choose_mode(load("mul_trunc6"), True, small=False)[0] == "bitslice"


def test_check_vectors_sample_above_20_bits():
    a, b, exhaustive = N.check_vectors(16, 16, True, samples=1000)
    assert not exhaustive and a.size == b.size > 1000
    assert {-32768, 32767, 0, -1}.issubset(set(a.tolist()))


# ── manifest ───────────────────────────────────────────────────────────────────────────


def write_manifest(tmp_path: Path, name="mul_trunc6", twin="twins:mul_trunc6", ok=True,
                   accumulate="exact", latency=0) -> Path:
    src = DATA / f"{name}.json"
    net = tmp_path / f"{name}.gates.json"
    net.write_bytes(src.read_bytes())
    sha = hashlib.sha256(net.read_bytes()).hexdigest()
    doc = {"format": 1, "cell": name, "twin": twin, "params": {},
           "widths": {"a": 8, "b": 8, "y": 16}, "signed": True, "latency": latency,
           "accumulate": accumulate, "netlist": net.name, "netlist_sha256": sha}
    if ok is not None:
        doc["equivalence"] = {"ok": ok, "record": "20261120T000000-abcdef", "vectors": 65536,
                              "exhaustive": True, "netlist_sha256": sha}
    path = tmp_path / f"{name}.emu.json"
    path.write_text(json.dumps(doc))
    return path


def test_manifest_checks_digest_accumulation_and_equivalence(tmp_path):
    path = write_manifest(tmp_path)
    emu = N.load_manifest(path)
    N.require_equivalence(emu)
    assert emu.label == "twins:mul_trunc6" and emu.record == "20261120T000000-abcdef"
    with pytest.raises(N.NetlistError, match="no equivalence check"):
        N.require_equivalence(N.load_manifest(write_manifest(tmp_path, ok=None)))
    with pytest.raises(N.NetlistError, match="check failed"):
        N.require_equivalence(N.load_manifest(write_manifest(tmp_path, ok=False)))
    with pytest.raises(N.NetlistError, match="saturating.*unit golden model"):
        N.load_manifest(write_manifest(tmp_path, accumulate="saturating"))
    path = write_manifest(tmp_path)
    (tmp_path / "mul_trunc6.gates.json").write_text(
        (DATA / "mul_exact_p2.json").read_text())
    with pytest.raises(N.NetlistError, match="changed since the manifest"):
        N.load_manifest(path)


# ── the fixed-point path ───────────────────────────────────────────────────────────────


def spec_for(cell: str):
    return load_shared_spec({"format": 1, "quant": {"input": INT8_ROW, "weight": INT8_ROW},
                             "arithmetic": {"cell": cell}})


def linear(seed: int = 0, n_in: int = 70, n_out: int = 33) -> nn.Linear:
    torch.manual_seed(seed)
    return nn.Linear(n_in, n_out, bias=True)


@pytest.mark.parametrize("mode", ["bitslice", "correction", "table"])
def test_netlist_modes_equal_the_table_path(tmp_path, mode):
    emu = N.load_manifest(write_manifest(tmp_path))
    spec = spec_for("twins:mul_trunc6")
    lin = linear()
    table = FixedPointLinear(lin, spec, cell=twins.mul_trunc6, cell_mode="table")
    fx = FixedPointLinear(lin, spec, cell=twins.mul_trunc6, cell_mode=mode, netlist=emu,
                          emu_backend="torch", check_rows=3)
    assert fx.mode == mode
    x = torch.randn(9, 70)
    q = table.entry(x)
    assert torch.equal(fx(q), table(q))
    assert fx.checked_rows == 3
    d = fx.describe()
    assert d["netlist"]["netlist_sha256"] == emu.netlist_sha256
    assert d["netlist"]["equivalence_record"] == "20261120T000000-abcdef"


def test_auto_with_a_netlist_on_int8_is_the_table(tmp_path):
    emu = N.load_manifest(write_manifest(tmp_path))
    fx = FixedPointLinear(linear(), spec_for("twins:mul_trunc6"), cell=twins.mul_trunc6,
                          netlist=emu)
    assert fx.mode == "table"


def test_netlist_mode_needs_a_manifest():
    with pytest.raises(SpecError, match="--cell-netlist"):
        FixedPointLinear(linear(), spec_for("twins:mul_trunc6"), cell=twins.mul_trunc6,
                         cell_mode="bitslice")


def test_a_wrong_twin_is_caught_per_call(tmp_path):
    """The generated path follows the netlist; the per-call check follows the twin."""
    emu = N.load_manifest(write_manifest(tmp_path, twin="twins:mul_trunc6_wrong"))
    lin = linear(n_in=4, n_out=2)
    with torch.no_grad():
        # per-row absmax: these quantize to exactly [-3, 127, 0, 0] and [77, 127, 0, 0]
        lin.weight.copy_(torch.tensor([[-3.0, 127, 0, 0], [-3.0, 127, 0, 0]]) / 1000)
    fx = FixedPointLinear(lin, spec_for("twins:mul_trunc6_wrong"),
                          cell=twins.mul_trunc6_wrong, cell_mode="bitslice", netlist=emu,
                          emu_backend="torch", check_rows=1)
    assert fx.w_int[0].tolist() == [-3, 127, 0, 0]
    x = torch.tensor([[77.0, 127.0, 0.0, 0.0]])
    with pytest.raises(RuntimeError, match="bitslice path disagrees with the cell twin"):
        fx(fx.entry(x))


def test_attach_refuses_failed_or_foreign_manifests(tmp_path):
    model = nn.Sequential(linear())
    inject(model, Identity, include=["0"])
    spec = spec_for("twins:mul_trunc6")
    try:
        with pytest.raises(SpecError, match="check failed"):
            attach_fixed_point(model, spec, cell_netlist=write_manifest(tmp_path, ok=False))
        with pytest.raises(SpecError, match="is of twins:mul_exact"):
            attach_fixed_point(model, spec, cell_netlist=write_manifest(
                tmp_path, twin="twins:mul_exact"))
        out = attach_fixed_point(model, spec, cell_netlist=write_manifest(tmp_path),
                                 cell_mode="bitslice", cell_emu="torch")
        assert out["cell_netlist"]["equivalence_record"] == "20261120T000000-abcdef"
        model(torch.randn(3, 70))
        desc = detach_fixed_point(model)
        assert desc["0"]["mode"] == "bitslice"
        assert desc["0"]["netlist"]["backend"]["backend"] == "torch"
    finally:
        detach_fixed_point(model)
        uninject(model)


# ── the generated CUDA kernel ──────────────────────────────────────────────────────────


@pytest.mark.gpu
@pytest.mark.skipif(not CUDA, reason=f"CUDA netlist kernel unavailable: {CUDA_WHY}")
def test_cuda_kernel_matches_numpy(tmp_path, monkeypatch):
    monkeypatch.setenv("TMI_EMU_CACHE", str(tmp_path / "cache"))
    nl = load("mul_cmp42_k4")
    k = netlist_cuda.CudaNetlist(nl, True)
    a, b = all_pairs()
    got = k.vectors(torch.from_numpy(a), torch.from_numpy(b)).cpu().numpy()
    assert np.array_equal(got, N.eval_vectors_numpy(nl, a, b, True))
    rng = np.random.default_rng(5)
    x, w = rng.integers(-127, 128, (70, 301)), rng.integers(-127, 128, (65, 301))
    ref = N.eval_vectors_numpy(nl, np.repeat(x[:, None], 65, 1).ravel(),
                               np.repeat(w[None], 70, 0).ravel(), True).reshape(70, 65, 301)
    wp, _ = k.weight_planes(torch.from_numpy(w).cuda())
    out = k.matmul(torch.from_numpy(x).cuda(), wp, 65, 301, N.cell_at_zero(nl, True))
    assert np.array_equal(out.cpu().numpy(), ref.sum(-1))
    assert k.lib_path.is_file()


def test_tmi_emu_info(tmp_path, capsys):
    from torch_model_injector.cli import main

    main(["emu", "info", str(write_manifest(tmp_path))])
    info = json.loads(capsys.readouterr().out)
    assert info["wide_operand_mode"] == "correction" and info["gates"] > 100


def test_int16_matmul_is_exact():
    rng = np.random.default_rng(9)
    x = rng.integers(-32768, 32768, (37, 301))
    w = rng.integers(-32768, 32768, (19, 301))
    x[0, :] = -32768
    w[0, :] = -32768
    got = int16_matmul(torch.from_numpy(x), torch.from_numpy(w)).numpy()
    assert np.array_equal(got, x @ w.T)
