"""``run.capture_check`` and ``asp replay characterize --capture``: the cell on whole captured
rows, before a model-scale run. The cells known to accumulate error must FAIL it."""

from __future__ import annotations

import argparse
import dataclasses
import json

import numpy as np
import pytest

from agentsparse.harness import cells
from agentsparse.harness.replay import capture as cap
from agentsparse.harness.replay import cli
from agentsparse.harness.replay import run as rr
from agentsparse.harness.replay.model import config
from agentsparse.harness.replay.model import replay as golden

EXACT = cells.load("mul_exact")


@pytest.fixture(scope="module")
def capture(tmp_path_factory):
    return cap.write_synthetic(tmp_path_factory.mktemp("cap"), "lin", samples=8, n_in=1024,
                               n_out=32, seed=3)


@pytest.fixture(scope="module")
def q(capture):
    return cap.quantize(cap.load(capture)[0])


def _sm_drop6(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sign-magnitude product without the low 6 bits of the magnitude: signed bias 0."""
    p = np.asarray(a, dtype=np.int64) * np.asarray(b, dtype=np.int64)
    return np.sign(p) * ((np.abs(p) >> 6) << 6)


def _check(cell, q, **p):
    return rr.capture_check(cell, EXACT, q, config.params(p or None))


def test_exact_cell_passes(q):
    rep = _check(EXACT, q)
    assert rep["ok"] and rep["hazards"] == []
    assert rep["vectors"] == 8 * 32 and rep["dot_len"] == 1024
    assert rep["dot_bias_rel"] == rep["dot_gain_rel"] == 0.0


@pytest.mark.parametrize("name, kind", [
    ("mul_bam", "gain"),       # drops low partial products: shrinks magnitudes
    ("mul_mitchell", "gain"),  # logarithmic: always under
    ("mul_udm", "gain"),       # 3x3 = 7 block: always under
    ("mul_trunc6", "drift"),   # two's-complement truncation: signed bias
])
def test_cells_that_accumulate_error_are_reported_and_fail_when_strict(q, name, kind):
    rep = _check(cells.load(name), q)
    assert rep["ok"] and rep["hazards"] == []  # a property of the cell, not a set-up defect
    assert kind in [h.split(" ")[0] for h in rep["warnings"]]
    rep = rr.capture_check(cells.load(name), EXACT, q, config.params(), strict=True)
    assert not rep["ok"] and kind in [h.split(" ")[0] for h in rep["hazards"]]


def test_sign_magnitude_shrink_is_gain_although_signed_bias_is_zero(q):
    """The first review's case: zero signed bias, every magnitude shrunk. The signed metric
    alone (``dot_bias_rel``, all ``asp replay run`` had) stays inside the tolerance."""
    cell = dataclasses.replace(EXACT, name="mul_sm_drop6", numerical=_sm_drop6)
    rep = _check(cell, q)
    assert abs(rep["dot_bias_rel"]) < rr.CHECK_TOL
    assert rep["dot_gain_rel"] < -rr.CHECK_TOL
    assert [w.split(" ")[0] for w in rep["warnings"]] == ["gain"]


def test_a_constant_offset_is_drift_and_does_not_leak_into_the_gain(q):
    cell = dataclasses.replace(EXACT, name="mul_minus3",
                               numerical=lambda a, b: np.asarray(a) * np.asarray(b) - 3)
    rep = _check(cell, q)
    assert abs(rep["dot_gain_rel"]) < 1e-9
    assert [w.split(" ")[0] for w in rep["warnings"]] == ["drift"]


def test_overflow_caught_per_vector_and_matches_the_core_model(q):
    rep = _check(EXACT, q, ACC_W=12)
    assert not rep["ok"] and rep["hazards"][0].startswith("overflow")
    assert rep["dot_bias_rel"] == 0.0  # the error metrics do not see it: exact vs exact
    m = golden.matvec(q["x"][:8], q["w"], LANES=16, ACC_W=12)
    assert rep["saturating_adds"] == int(m["saturated"].sum())
    assert rep["acc_hwm_bits"] > 12
    assert _check(EXACT, q, ACC_W=rep["acc_hwm_bits"])["ok"]  # wide enough in this order


def test_overflow_counts_vectors_not_one_scalar():
    """One vector of 4 x 3 overflows 12 bits; the others are small."""
    x = np.ones((4, 64), dtype=np.int64)
    x[2] = 31  # 31 * 64 = 1,984 fits 12 bits; 31 * 31 * 64 does not
    w = np.ones((3, 64), dtype=np.int64)
    w[1] = 31
    rep = rr.capture_check(EXACT, EXACT, {"x": x, "w": w}, config.params({"ACC_W": 12}))
    assert rep["vectors"] == 12 and rep["saturated_vectors"] == 1  # x[2] . w[1] only
    assert rep["acc_hwm_bits"] == (31 * 31 * 64).bit_length() + 1


def test_overflow_judged_on_every_row_unless_cut_and_the_cut_is_said():
    """Only the last of 4 rows overflows: the default (every row) sees it, --rows 3 does
    not and says it looked at 3 of 4 rows; bits needed come from the rows checked."""
    x = np.ones((4, 64), dtype=np.int64)
    x[3] = 31
    w = np.full((3, 64), 31, dtype=np.int64)
    p = config.params({"ACC_W": 12})
    full = rr.capture_check(EXACT, EXACT, {"x": x, "w": w}, p)
    assert not full["ok"] and full["saturated_vectors"] == 3 and full["notes"] == []
    assert full["acc_hwm_bits"] == (31 * 31 * 64).bit_length() + 1
    cut = rr.capture_check(EXACT, EXACT, {"x": x, "w": w}, p, rows=3)
    assert cut["ok"] and cut["notes"] == ["on the first 3 of 4 activation rows"]


def test_features_cut_to_lanes_is_said():
    x, w = np.ones((2, 40), dtype=np.int64), np.ones((3, 40), dtype=np.int64)
    rep = rr.capture_check(EXACT, EXACT, {"x": x, "w": w}, config.params())
    assert rep["dot_len"] == 32
    assert rep["notes"] == ["features cut from 40 to 32 (a multiple of LANES = 16)"]


def test_agreement_mismatch_is_a_hazard(q):
    x, w = q["x"][:2, :64], q["w"][:4, :64]
    arrays = {"input_int": x, "weight_int": w, "output_int": x @ w.T + np.eye(2, 4, dtype=int)}
    agree = rr.capture_agreement(arrays)
    rep = rr.capture_check(EXACT, EXACT, {"x": x, "w": w}, config.params(), agreement=agree)
    assert not rep["ok"] and rep["hazards"] == [
        "agreement: the exact golden core differs from the capture's output_int on 2 of 8"]


def test_add_cell_refused(q):
    with pytest.raises(cells.CellError):
        _check(cells.load("add_exact"), q)


def _cli(argv):
    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["replay", "characterize", *argv])
    return args.func(args)


def test_cli_exit_codes_and_json(capture, capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)  # outside any study
    assert _cli(["mul_exact", "--capture", str(capture)]) == 0
    assert "capture check PASS on" in capsys.readouterr().out
    assert _cli(["mul_bam", "--capture", str(capture)]) == 0  # warned, not failed
    out = capsys.readouterr().out
    assert "WARNING gain" in out and "capture check PASS with warnings" in out
    assert _cli(["mul_bam", "--capture", str(capture), "--strict"]) == 1
    assert "HAZARD gain" in capsys.readouterr().out
    assert _cli(["mul_bam", "--capture", str(capture), "--tol", "0.5"]) == 0  # explicit tol
    assert _cli(["mul_bam", "--capture", str(capture), "--tol", "0.01"]) == 1
    capsys.readouterr()
    assert _cli(["mul_exact", "--capture", str(capture), "--rows", "2"]) == 0
    assert "on the first 2 of 8 activation rows" in capsys.readouterr().out
    assert _cli(["mul_exact", "--capture", str(capture), "--set", "ACC_W=12", "--json"]) == 1
    rep = json.loads(capsys.readouterr().out)
    assert rep["cell"] == "mul_exact" and rep["capture"]["saturated_vectors"] > 0
    assert _cli(["mul_exact"]) == 0  # without --capture: the uniform metrics only
    assert "capture" not in capsys.readouterr().out


def test_cli_sets_a_cell_parameter_and_names_it(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert _cli(["add_trunc", "--set", "K=4", "--json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep.pop("params") == {"K": 4}
    assert rep == cells.characterize(cells.load("add_trunc", {"K": 4}))
    assert _cli(["add_trunc", "--set", "K=4"]) == 0
    assert capsys.readouterr().out.startswith("parameters of add_trunc: K=4 (from --set")


def test_cli_refuses_a_cell_failing_the_drift_check(capsys, monkeypatch, tmp_path):
    """A module parameter the twin does not take (a fixed-variant copy): the drift check's
    message, exit code 2, not a TypeError."""
    src = cells.load("mul_exact")
    sv = src.sv.read_text().replace("parameter  int W     = 8,",
                                    "parameter  int W     = 8,\n    parameter  int K     = 6,")
    (tmp_path / "mul_k.sv").write_text(sv.replace("mul_exact", "mul_k"))
    meta = src.meta_path.read_text().replace('name = "mul_exact"', 'name = "mul_k"')
    (tmp_path / "mul_k.toml").write_text(meta + "\n[params]\nK = 6\n")
    monkeypatch.chdir(tmp_path)
    assert _cli([str(tmp_path / "mul_k.toml")]) == 2
    assert "does not take the cell parameters ['K']" in capsys.readouterr().err
