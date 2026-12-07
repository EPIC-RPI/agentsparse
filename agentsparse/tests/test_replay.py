"""Replay harness: golden model, generated headers, captures, entry point, records, RTL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest

from agentsparse import results
from agentsparse.harness import cells
from agentsparse.harness.cells import rtlcheck
from agentsparse.harness.replay import capture as cap
from agentsparse.harness.replay import cli, report
from agentsparse.harness.replay import run as rr
from agentsparse.harness.replay.model import config
from agentsparse.harness.replay.model import replay as golden

SIM_OK, SIM_WHY = rtlcheck.sim_available()
needs_sim = pytest.mark.skipif(not SIM_OK, reason=SIM_WHY or "simulator absent")
GEN = Path(rr.__file__).parent / "rtl" / "gen"


@pytest.fixture
def capture(tmp_path):
    return cap.write_synthetic(tmp_path / "cap", "lin", samples=3, n_in=64, n_out=8, seed=2)


def _job(path, n=64, m=8, samples=3):
    arrays, _ = cap.load(path)
    p = config.params()
    return cap.cut(cap.quantize(arrays), samples=samples, n=n, m=m, lanes=int(p["LANES"]),
                   limits=golden.limits(p))


# ── golden model ────────────────────────────────────────────────────────────────────────


def test_exact_job_is_the_integer_matmul():
    rng = np.random.default_rng(0)
    x = rng.integers(-127, 128, 64)
    w = rng.integers(-127, 128, (5, 64))
    p = config.params()
    exact = cells.load("mul_exact").numerical
    assert (golden.replay_job(exact, x, w, p) == w @ x).all()
    assert (golden.replay(exact, x[None], w, p)[0] == w @ x).all()
    udm = cells.load("mul_udm").numerical
    assert (golden.replay_job(udm, x, w, p) == golden.replay(udm, x[None], w, p)[0]).all()


def test_pack_words_puts_element_i_in_lane_i():
    row = np.arange(-8, 24)  # 32 elements, 2 chunks at 16 lanes
    words = golden.pack_words(row, 16, 8)
    assert len(words) == 2
    assert words[0] & 0xFF == (-8) & 0xFF and (words[1] >> (15 * 8)) & 0xFF == 23


def test_schedule_and_cycles():
    s = golden.schedule(2, 3)
    assert [x[:2] for x in s] == [(0, 0), (1, 1), (2, 2), (0, 3), (1, 4), (2, 5)]
    assert [x[2:] for x in s][2] == (False, True, 0)
    assert golden.job_cycles(64, 16, 0) == 64 * 16 + config.PIPE_FIXED + 1
    assert golden.job_cycles(64, 16, 2) == golden.job_cycles(64, 16, 0) + 2


def test_reduce_saturates_instead_of_wrapping():
    # an accumulator narrower than the exact width saturates (it never wraps); the
    # saturation rules are tested in test_replay_accw.py
    assert golden.reduce_chunks(np.full((4, 16), 1 << 14), acc_w=16) == (1 << 15) - 1


def test_ram_trace_reads_old_data():
    out = golden.ram_trace([(True, 1, 5, 1), (True, 1, 6, 1), (False, 0, 0, 1)], aw=2)
    assert out == [None, None, 5]


# ── parameters and generated files ──────────────────────────────────────────────────────


def test_params_validate():
    with pytest.raises(KeyError):
        config.params({"NOPE": 1})
    with pytest.raises(ValueError):
        config.params({"LANES": 12})


def test_committed_gen_files_match_config(tmp_path):
    """Mirror check: rtl/gen/ is exactly what config.py generates for the defaults."""
    config.write_gen(tmp_path, config.params(), "mul_exact", 0)
    for f in ("replay_params.svh", "replay_cell.sv"):
        assert (GEN / f).read_text() == (tmp_path / f).read_text(), f
        assert "GENERATED" in "".join((GEN / f).read_text().splitlines(True)[:5])


def test_gen_refuses_cells_the_core_cannot_hold(tmp_path):
    with pytest.raises(cells.CellError, match="multiply-accumulate"):
        rr.gen(cells.load("add_loa4"), tmp_path)


# ── captures ────────────────────────────────────────────────────────────────────────────


def test_synthetic_capture_round_trip(capture):
    arrays, man = cap.load(capture)
    assert man["format"] == 2 and man["arrays"]["input"]["shape"] == [3, 64]
    assert np.allclose(arrays["output"], arrays["input"] @ arrays["weight"].T, atol=1e-4)
    for given in (capture, str(capture).replace(".capture.json", ".npz"),
                  str(capture).replace(".capture.json", "")):
        assert cap.paths(given)[2] == "lin"


def test_capture_manifest_mismatch_is_refused(capture):
    man = json.loads(Path(capture).read_text())
    man["arrays"]["input"]["shape"] = [9, 9]
    Path(capture).write_text(json.dumps(man))
    with pytest.raises(cap.CaptureError, match="shape"):
        cap.load(capture)


def test_quantize_symmetric_int8(capture):
    arrays, _ = cap.load(capture)
    q = cap.quantize(arrays)
    assert q["x"].dtype == np.int64 and np.abs(q["x"]).max() == 127
    assert (np.abs(q["w"]).max(axis=1) == 127).all()  # per-row scale: every row reaches 127
    spec = {"quant": {"weight": {"dtype": "int8", "scale": "per_tensor_absmax"}}}
    # a per-tensor scale spans a whole forward call, which a capture does not hold
    # (bridge.md): the capture's own scale is used, never one recomputed from its rows
    with pytest.raises(cap.CaptureError, match="per_tensor_absmax"):
        cap.quantize(arrays, spec)
    w_scale = np.float32(np.abs(arrays["weight"]).max() / 127)
    q = cap.quantize({**arrays, "weight_scale": np.array([w_scale], np.float32)}, spec)
    assert np.abs(q["w"]).max() == 127 and q["w_scale"].shape == (1, 1)
    with pytest.raises(cap.CaptureError):
        cap.quantize(arrays, {"quant": {"input": {"scale": "per_channel_magic"}}})


def test_cut_respects_lanes_and_ram_sizes(capture):
    job = _job(capture, n=40, m=8)
    assert job["xs"].shape == (3, 32) and job["w"].shape == (8, 32)
    arrays, _ = cap.load(capture)
    with pytest.raises(cap.CaptureError, match="exceed"):
        cap.cut(cap.quantize(arrays), samples=1, n=64, m=8, lanes=16,
                limits={"max_chunks": 2, "max_rows": 8, "max_weight_words": 64})


# ── entry point and records (no simulator needed) ───────────────────────────────────────


def test_run_model_tier_records_pair_with_the_baseline(capture, tmp_path):
    recs = tmp_path / "records.jsonl"
    out = rr.run(["mul_trunc6", "mul_udm", "add_loa4"], capture, build_dir=tmp_path / "b",
                 records_file=recs, n=64, m=8, samples=3, through="model")
    assert out["ok"]
    assert set(out["cells"]) == {"mul_trunc6", "mul_exact", "mul_udm", "add_loa4", "add_exact"}
    rows = results.load(recs)
    # one per cell, plus core for muls; the exact multiplier once per candidate point
    # (mul_trunc6 at its fixed T = 6, mul_udm without parameters)
    assert len(rows) == len(out["records"]) == 5 + 3 + 2
    assert {r["params"].get("T") for r in rows if r["variant"] == "mul_trunc6"} == {6}
    assert {r["params"].get("L") for r in rows if r["variant"] == "add_exact"} == {4}
    pairs = results.vs_baseline(rows, "med", tier="model")
    by = {r["variant"]: r for r in pairs}
    assert by["mul_trunc6"]["baseline"] == 0 and by["add_loa4"]["baseline"] == 0
    cyc = results.vs_baseline(rows, "cycles", tier="model")
    assert {r["variant"]: r["ratio"] for r in cyc} == {"mul_trunc6": 1.0, "mul_udm": 1.0}
    assert by["mul_trunc6"]["candidate"] == pytest.approx(80.25)
    table = report.table(rows)
    assert "mul_trunc6" in table and "add_loa4" in table


def test_run_refuses_a_drifting_cell(capture, tmp_path):
    fix = Path(__file__).parent / "fixtures" / "replay" / "cells" / "drift_cell.toml"
    with pytest.raises(cells.CellError, match="drift"):
        rr.run(fix, capture, build_dir=tmp_path, through="model")


def test_run_skips_absent_tools(capture, tmp_path, monkeypatch):
    monkeypatch.setattr(rtlcheck, "sim_available", lambda: (False, "verilator not found"))
    monkeypatch.setattr(rr, "tool_path", lambda name: None)
    out = rr.run("mul_udm", capture, build_dir=tmp_path, n=64, m=8, through="asic")
    steps = out["cells"]["mul_udm"]
    assert steps["rtl_check"]["skipped"] and steps["core_sim"]["skipped"]
    assert steps["fpga_core"]["skipped"] and steps["asic_cell"]["skipped"]
    assert out["ok"]


def test_cli_registers_and_lists_cells(capsys):
    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers(dest="command"))
    args = parser.parse_args(["replay", "cells"])
    assert args.func(args) == 0
    assert "mul_trunc6" in capsys.readouterr().out


# ── RTL (skipped without Verilator) ─────────────────────────────────────────────────────


@needs_sim
@pytest.mark.parametrize("name", ["mul_udm", "mul_exact_p2"])
def test_core_bit_exact_on_capture(name, capture, tmp_path):
    v = rr.simulate_core(cells.load(name), _job(capture), tmp_path)
    assert v["ok"], v.get("log_tail")
    s = v["summary"]
    assert s["vectors"] == 3 * 8 and s["mismatches"] == 0
    assert s["cycles"] == [golden.job_cycles(8, 4, cells.load(name).latency)] * 3


@needs_sim
def test_core_catches_a_wrong_twin(capture, tmp_path):
    fix = Path(__file__).parent / "fixtures" / "replay" / "cells" / "bad_trunc.toml"
    v = rr.simulate_core(cells.load(fix), _job(capture), tmp_path)
    assert v["ok"] is False and v["summary"]["mismatches"] > 0


@needs_sim
@pytest.mark.parametrize("module", ["replay_ctrl", "replay_lanes", "replay_reduce"])
def test_module_testbenches(module, tmp_path):
    cell = "mul_exact_p2" if module in ("replay_ctrl", "replay_lanes") else "mul_trunc6"
    v = rr.simulate_module(module, cells.load(cell), tmp_path)
    assert v["ok"], v.get("log_tail")


def test_capture_agreement_with_injector_integers():
    rng = np.random.default_rng(7)
    x = rng.integers(-127, 128, (4, 96))
    w = rng.integers(-127, 128, (6, 96))
    sel = np.argsort(-np.abs(x), axis=1)[:, :12]
    kept = np.zeros_like(x)
    np.put_along_axis(kept, sel, np.take_along_axis(x, sel, axis=1), axis=1)
    arrays = {"input_int": x.astype(np.int8), "weight_int": w.astype(np.int8),
              "output_int": kept @ w.T, "selected": sel}
    assert rr.capture_agreement(arrays) == {"bit_exact": True, "vectors": 24, "mismatches": 0,
                                            "selected_only": True}
    arrays["output_int"] = arrays["output_int"] + 1
    assert rr.capture_agreement(arrays)["mismatches"] == 24
    assert rr.capture_agreement({"input": x}) is None
    q = cap.quantize(arrays)  # no spec: the capture's own integers are used
    assert (q["x"] == x).all() and (q["w"] == w).all()
