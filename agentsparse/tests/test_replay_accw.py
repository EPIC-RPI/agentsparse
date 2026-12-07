"""Replay core: the core instantiates the datapath (one elaboration of the arithmetic), and
the accumulator width ``ACC_W`` saturates every add below the exact width, the same way in
the RTL, the golden model and the unit golden model the injector runs (``matvec``)."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

from agentsparse.harness import cells
from agentsparse.harness.cells import rtlcheck
from agentsparse.harness.replay import capture as cap
from agentsparse.harness.replay import run as rr
from agentsparse.harness.replay.model import config
from agentsparse.harness.replay.model import replay as golden

SIM_OK, SIM_WHY = rtlcheck.sim_available()
needs_sim = pytest.mark.skipif(not SIM_OK, reason=SIM_WHY or "simulator absent")
RTL = Path(rr.__file__).parent / "rtl"


def _clamp_once(sums: np.ndarray, acc_w: int) -> np.ndarray:
    lim = 1 << (acc_w - 1)
    return np.clip(sums.sum(axis=-1), -lim, lim - 1)


# ── structure (item 5) ──────────────────────────────────────────────────────────────────


def test_core_instantiates_the_datapath_not_its_parts():
    text = (RTL / "replay_core.sv").read_text()
    assert re.search(r"^\s*replay_datapath\s+u_datapath\s*\(", text, re.M)
    assert not re.search(r"^\s*replay_(lanes|reduce)\s+u_", text, re.M)
    assert "replay_datapath" in rr.CORE_MODULES
    srcs = rr.core_sources(cells.load("mul_exact"), RTL / "gen")
    assert RTL / "replay_datapath.sv" in srcs


# ── golden model: saturation per add, in chunk order (item 6) ───────────────────────────


def test_default_acc_w_is_exact_and_builds_no_saturation():
    p = config.params()
    assert config.acc_exact_bits(p) == config.sum_bits(p) + p["ACT_AW"] == 26
    assert not config.saturates(p)
    assert config.saturates(config.params({"ACC_W": 25}))
    with pytest.raises(ValueError):
        config.params({"ACC_W": 1})
    assert "`define RP_ACC_EXACT_W 26" in (RTL / "gen" / "replay_params.svh").read_text()


def test_accumulate_saturates_each_add_in_chunk_order():
    lim = 1 << 7  # ACC_W = 8: range -128 .. 127
    sums = np.array([100, 100, -100, -100])
    out, sat, hwm = golden.accumulate(sums, 8)
    # 100 -> 127 (sat) -> 27 -> -73: clamping once at the end would give 0
    assert int(out) == -73 and int(sat) == 1 and int(hwm) == lim - 1
    assert int(_clamp_once(sums, 8)) == 0
    # order matters: the same chunk sums in another order give another result
    assert int(golden.accumulate(sums[::-1], 8)[0]) == 72  # -128 (sat) -> -28 -> 72
    assert golden.reduce_chunks(np.full((4, 16), 1 << 14), acc_w=16) == (1 << 15) - 1


def test_wide_accumulator_is_the_exact_sum():
    rng = np.random.default_rng(1)
    prods = rng.integers(-(1 << 15), 1 << 15, (6, 16))
    assert golden.reduce_chunks(prods, 32) == int(prods.sum())
    x = rng.integers(-127, 128, (3, 64))
    w = rng.integers(-127, 128, (5, 64))
    assert (golden.replay(cells.load("mul_exact").numerical, x, w, config.params())
            == x @ w.T).all()


@pytest.mark.parametrize("acc_w", [32, 18, 14])
def test_unit_model_matches_the_core_golden_model(acc_w):
    rng = np.random.default_rng(acc_w)
    x = rng.integers(-127, 128, (4, 96))
    w = rng.integers(-127, 128, (7, 96))
    p = config.params({"ACC_W": acc_w})
    for name in ("mul_exact", "mul_trunc6"):
        cell = cells.load(name)
        res = golden.matvec(x, w, LANES=16, ACC_W=acc_w, CELL=name)
        want = np.stack([golden.replay_job(cell.numerical, x[r], w, p) for r in range(4)])
        assert (res["out"] == want).all()
        assert (res["out"] == golden.replay(cell.numerical, x, w, p)).all()
        assert (res["acc_hwm"] <= res["acc_bound"]).all()
        assert (res["saturated"] > 0).any() == (acc_w == 14)


def test_unit_model_takes_cell_parameters(tmp_path):
    rng = np.random.default_rng(3)
    x = rng.integers(-127, 128, (2, 32))
    w = rng.integers(-127, 128, (3, 32))
    bam = cells.load("mul_bam", {"V": 6, "H": 0})
    res = golden.matvec(x, w, CELL="mul_bam", V=6, H=0)
    want = golden.replay(bam.numerical, x, w, config.params())
    assert (res["out"] == want).all()


def test_unit_torch_path_equals_numpy():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(5)
    x = rng.integers(-127, 128, (9, 64))
    w = rng.integers(-127, 128, (6, 64))
    for name, acc_w in (("mul_exact", 32), ("mul_exact", 18), ("mul_trunc6", 18),
                        ("mul_trunc6", 32)):
        ref = golden.matvec(x, w, ACC_W=acc_w, CELL=name)
        got = golden.matvec_torch(torch.from_numpy(x), torch.from_numpy(w), ACC_W=acc_w,
                                  CELL=name)
        for k in ("out", "saturated", "acc_bound"):
            assert (got[k].numpy() == ref[k]).all(), (name, acc_w, k)


def test_run_records_the_core_acc_w(tmp_path):
    capture = cap.write_synthetic(tmp_path / "cap", "lin", samples=2, n_in=64, n_out=8, seed=2)
    out = rr.run("mul_trunc6", capture, build_dir=tmp_path / "b", through="model",
                 overrides={"ACC_W": 20})
    core = [r for r in out["records"] if r["params"].get("SCOPE") == "core"]
    assert core and all(r["params"]["ACC_W"] == 20 for r in core)


# ── RTL (skipped without Verilator) ─────────────────────────────────────────────────────


@needs_sim
@pytest.mark.parametrize("acc_w", [18, 21])
def test_reduce_saturates_like_the_golden_model(acc_w, tmp_path):
    """The module testbench drives products at the extremes of the range, so chunk sums
    reach 2**19 and an 18- or 21-bit accumulator saturates on most rows."""
    v = rr.simulate_module("replay_reduce", cells.load("mul_trunc6"), tmp_path,
                           {"ACC_W": acc_w})
    assert v["ok"], v.get("log_tail")


@needs_sim
def test_core_saturates_on_a_capture_like_the_golden_model(tmp_path):
    capture = cap.write_synthetic(tmp_path / "cap", "lin", samples=2, n_in=256, n_out=8,
                                  seed=4)
    arrays, _ = cap.load(capture)
    p = config.params({"ACC_W": 12})
    job = cap.cut(cap.quantize(arrays), samples=2, n=256, m=8, lanes=16,
                  limits=golden.limits(p))
    sat = golden.matvec(job["xs"], job["w"], ACC_W=12)["saturated"]
    assert sat.sum() > 0  # the job does saturate at this width
    v = rr.simulate_core(cells.load("mul_exact"), job, tmp_path, {"ACC_W": 12})
    assert v["ok"], v.get("log_tail")
