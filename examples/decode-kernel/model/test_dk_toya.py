"""toy-A: dk_emu is the framework fixture's emulator K0, probe for probe and byte for
byte (contract.md 6.2; a project note), and the fixture's stand-in K1 passes the
system check against it under the study's toy-A manifest."""

from __future__ import annotations

import numpy as np
import pytest

import dk_run as R
from agentsparse.bridge.system import check

STEPS = 24


@pytest.fixture(scope="module")
def k0(toya):
    m, _ = toya
    return R.fixture_k0_class()(m)


def test_same_ops_same_declarations(toya, k0):
    _, dk = toya
    assert set(dk.OPS) == set(k0.OPS)
    for name, d in k0.OPS.items():
        assert dk.OPS[name] == d, name


def test_same_weights(toya, k0):
    _, dk = toya
    for key in ("emb", "final_norm", "cos", "sin"):
        assert dk.w[key].tobytes() == k0.w[key].tobytes()
    for a, b in zip(dk.w["layers"], k0.w["layers"], strict=True):
        assert a.keys() == b.keys()
        for k in a:
            x, y = (a[k], b[k]) if isinstance(a[k], tuple) else ((a[k],), (b[k],))
            assert all(p.tobytes() == q.tobytes() and p.dtype == q.dtype
                       for p, q in zip(x, y, strict=True)), k


def test_layer_equal_on_random_inputs(toya, k0):
    _, dk = toya
    rng = np.random.default_rng(11)
    for trial in range(6):
        h = rng.standard_normal(64).astype(np.float32) * (1 + trial)
        hist = rng.integers(-127, 128, size=(5 + trial, 2, 2, 16)).astype(np.int8)
        for ly in range(2):
            a = dk.run_layer(ly, h, hist, 17 + trial)
            b = k0.run_layer(ly, h, hist, 17 + trial)
            assert a.value.tobytes() == b.value.tobytes()
            assert a.taps.keys() == b.taps.keys()
            for q in a.taps:
                assert a.taps[q].codes.tobytes() == b.taps[q].codes.tobytes()
                assert a.taps[q].value.tobytes() == b.taps[q].value.tobytes()
        assert dk.run_head(h).value.tobytes() == k0.run_head(h).value.tobytes()


@pytest.mark.parametrize("seed", [1, 2])
def test_run_directories_byte_equal(toya, k0, tmp_path, seed):
    m, dk = toya
    toks = R.prompt_tokens(seed, 512)
    st, st0 = dk.prefill(toks), k0.prefill(toks)
    for k in st:
        assert st[k].tobytes() == st0[k].tobytes() and st[k].dtype == st0[k].dtype
    sf = R.write_state(tmp_path / "state.npz", st)
    R.emulator_run(dk, m, sf, STEPS, tmp_path / "dk", kernel="dk_emu toy-A")
    R.emulator_run(k0, m, sf, STEPS, tmp_path / "k0", kernel="tinydec K0")
    out = check.check_pair(m, tmp_path / "k0", tmp_path / "dk")
    assert out.ok and out.verdict == "PASS", out.lines
    assert out.doc["pair"]["probes_equal"] == out.doc["pair"]["probes_compared"] == 8


def test_fixture_k1_passes_against_dk_emu(toya, tmp_path):
    m, dk = toya
    k1 = R.fixture_k1_module().TinyDecK1(m)
    sf = R.write_state(tmp_path / "state.npz", dk.prefill(R.prompt_tokens(3, 512)))
    R.emulator_run(k1, m, sf, 64, tmp_path / "k1", kernel="tinydec K1")
    out = check.check_run(m, tmp_path / "k1")
    assert out.verdict == "PASS", out.lines
    assert out.doc["metrics"]["controls_caught"] == 4
