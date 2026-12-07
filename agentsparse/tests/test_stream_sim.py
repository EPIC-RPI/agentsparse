"""Simulation tests of the stream harness (cocotb + Verilator): every module testbench at
several widths, the harness's own sim top with the baseline and a captured tensor, the
stream kernel (stream units in memory-path slots against the HBM model) under the protocol
monitor, the monitor catching violations planted in real RTL, yosys parsing every stream
top, and `asp new --harness stream` -> `asp harness init` -> `asp harness sim` in a fresh
study. Skipped cleanly when the simulator (or yosys, or the template) is absent."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentsparse.harness import lib
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.memory_path import kernel as mp_kernel
from agentsparse.harness.stream import kernel
from agentsparse.harness.stream.sim.kernel_run import simulate_kernel
from agentsparse.harness.stream.sim.run import simulate
from agentsparse.harness.stream.tb import MODULES, run_module_tb
from agentsparse.hwtools.site import tool_path

AVAILABLE, WHY = cocotb_run.available()
pytestmark = [pytest.mark.hardware,
              pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")]
FIX = Path(__file__).parent / "fixtures"
WRITE_STRESS = {"aw_ready_p": 0.5, "w_ready_p": 0.6, "b_latency": 400, "b_jitter": 100,
                "seed": 3}


def _ok(r):
    assert r["ok"], r.get("error") or r.get("log_tail") or r


@pytest.mark.parametrize("module", MODULES)
def test_module_testbench(module, tmp_path):
    _ok(run_module_tb(module, tmp_path))


@pytest.mark.parametrize(("module", "widths"), [
    ("st_passthrough", {"IN_W": 32, "OUT_W": 32}), ("st_passthrough", {"IN_W": 64, "OUT_W": 16}),
    ("st_passthrough", {"IN_W": 8, "OUT_W": 256}), ("st_rle", {"IN_W": 8, "OUT_W": 16}),
    ("st_rle", {"IN_W": 256, "OUT_W": 512}), ("st_checksum", {"IN_W": 8, "OUT_W": 8}),
    ("st_checksum", {"IN_W": 40, "OUT_W": 200}),
    ("st_mp_feed", {"IN_W": 512, "OUT_W": 1024}), ("st_mp_feed", {"IN_W": 8, "OUT_W": 256})])
def test_module_testbench_widths(module, widths, tmp_path):
    _ok(run_module_tb(module, tmp_path, widths))


def test_sim_top_unit_baseline_and_capture(tmp_path):
    cap = str(FIX / "bridge" / "l10_subset")
    pts = [{"unit": "st_passthrough", "point": {"n": 300}},
           {"unit": "st_rle", "point": {"n": 600, "mean_run": 5}, "with_baseline": True},
           {"unit": "st_rle", "point": {"n": 400, "mean_run": 2, "seed": 1},
            "source": "pattern", "consumer": "throttled", "throttle": 0x6DB6DB6D,
            "with_baseline": True},
           {"unit": "st_rle", "point": {"capture": cap, "limit": 256}, "source": "random",
            "consumer": "check", "with_baseline": True}]
    out = simulate(pts, build_dir=tmp_path)
    assert out["ok"], out.get("log_tail")
    runs = out["results"]
    assert [r["role"] for r in runs] == ["baseline", "candidate", "baseline", "candidate",
                                         "baseline", "candidate", "baseline"]
    assert all(r["bit_exact"] and not r["protocol_violations"] for r in runs)
    assert runs[0]["counters"]["busy_cycles"] == 303  # model/passthrough.py::cycles
    assert runs[1]["counters"]["in_beats"] == runs[2]["counters"]["in_beats"] == 600
    assert runs[5]["workload"].startswith("capture:l10_subset") and runs[6]["paired"]
    assert runs[4]["traffic"]["throttle"] == 0x6DB6DB6D


@pytest.mark.parametrize(("widths", "mp"), [({"IN_W": 32, "OUT_W": 64}, None),
                                            ({"IN_W": 256, "OUT_W": 512}, None),
                                            ({"IN_W": 512, "OUT_W": 1024}, None)])
def test_stream_kernel_bit_exact_under_monitor(widths, mp, tmp_path):
    """Under the write stress of the operator shell's tests, with
    every job's full output stream compared beside the checksum and the status counters
    against the bench's own count. (A stall on the job's last word
    never happens here: the feed always takes the last word at once, so the st_counters
    bench, in the merge tier, is what sees it.)"""
    pts = [{"st_unit": "st_passthrough", "n": 256 * 2048 // widths["IN_W"] // 8,
            "mode": "sink"},
           {"st_unit": "st_rle", "n": 4096 * 8 // widths["IN_W"], "mean_run": 3,
            "mode": "drain"},
           {"st_unit": "st_rle", "n": 2048 * 8 // widths["IN_W"], "mean_run": 1,
            "mode": "throttled", "seed": 2},
           {"st_unit": "st_rle", "n": 4096 * 8 // widths["IN_W"], "mean_run": 4,
            "mode": "drain", "frames": 8, "source_pattern": 0x0F0F0F0F},
           {"st_unit": "st_rle", "n": 2048 * 8 // widths["IN_W"], "mean_run": 4,
            "mode": "sink", "frames": 4, "st_as_baseline": True}]
    out = simulate_kernel(pts, units=["st_passthrough", "st_rle"], overrides=widths,
                          mp_overrides=mp, build_dir=tmp_path, write=WRITE_STRESS)
    _ok(out["verdict"])
    assert all("every output beat compared" in r["bit_exact_basis"] for r in out["results"]
               if r["mode"] != "drain")
    assert all(r["bit_exact"] for r in out["results"]), [r["mismatches"] for r in
                                                         out["results"]]
    assert not [v for r in out["results"] for v in r["protocol_violations"]]
    assert all(m.startswith("0 violations") for m in out["monitors"])
    assert all(r["stream_ok"] for r in out["results"])  # the status window, as the host reads
    assert out["results"][3]["frames"] == 8 and out["results"][4]["unit"] == \
        "st_slot_st_passthrough"


def test_stream_kernel_reset_mid_job(tmp_path):
    """A reset in mid-job (reads in flight), inputs driven during the reset, then jobs that
    must be exact: nightly (the memory-path kernel's mid-job reset is the merge tier's
    kernel-level reset check)."""
    widths = {"IN_W": 32, "OUT_W": 64}
    pts = [{"st_unit": "st_rle", "n": 1024, "mean_run": 2, "mode": "drain", "seed": 7,
            "reset_after": 200},
           {"st_unit": "st_rle", "n": 1024, "mean_run": 3, "mode": "drain"},
           {"st_unit": "st_passthrough", "n": 512, "mode": "sink"}]
    out = simulate_kernel(pts, units=["st_passthrough", "st_rle"], overrides=widths,
                          build_dir=tmp_path, write=WRITE_STRESS)
    _ok(out["verdict"])
    (reset,) = out["resets"]
    assert reset["busy_at_reset"] and reset["idle_after"] and reset["magic_ok"]
    assert reset["ar_before_reset"] > 0  # reads in flight at the reset
    assert len(out["results"]) == 2 and all(r["bit_exact"] and r["stream_ok"]
                                            for r in out["results"])


PLANTS = ["none", "drop", "change", "toggle", "fifo_full", "fifo_depth", "rsp_last",
          "rsp_orphan"]


@pytest.mark.parametrize("plant", PLANTS)
def test_monitor_catches_planted_violation(plant, tmp_path):
    _ok(cocotb_run.run(top="protocol_plant",
                       sources=[lib.SOURCES["asp_fifo"], FIX / "protocol" / "protocol_plant.sv"],
                       test_module="test_protocol_plant", test_dir=FIX / "protocol",
                       build_dir=tmp_path, env={"ASP_PLANT": plant},
                       # the plants break asp_fifo's contract on purpose to test the Python
                       # monitor; its bound properties would stop the simulation first
                       properties=False))


def test_bound_properties_catch_the_dropped_valid(tmp_path):
    """The same "drop" plant with asp_fifo's property file bound (the default): the
    simulation stops at the cycle valid falls without a transfer."""
    out = cocotb_run.run(top="protocol_plant",
                         sources=[lib.SOURCES["asp_fifo"], FIX / "protocol" / "protocol_plant.sv"],
                         test_module="test_protocol_plant", test_dir=FIX / "protocol",
                         build_dir=tmp_path, env={"ASP_PLANT": "drop"})
    assert out["ok"] is False and "u_push_chk.m_valid_held" in (out.get("log_tail") or "")


def test_strict_monitor_fails_the_test(tmp_path):
    # the same plant with the default strict monitor: the simulation itself must fail
    out = cocotb_run.run(top="protocol_plant",
                         sources=[lib.SOURCES["asp_fifo"], FIX / "protocol" / "protocol_plant.sv"],
                         test_module="test_protocol_strict", test_dir=FIX / "protocol",
                         build_dir=tmp_path, env={"ASP_PLANT": "drop"}, properties=False)
    assert out["ok"] is False and "ProtocolError" in (out.get("log_tail") or "")


YOSYS = sorted({p for p in (tool_path("yosys"), tool_path("yosys_asic")) if p})


@pytest.mark.skipif(not YOSYS, reason="yosys not installed")
@pytest.mark.parametrize("binary", YOSYS)
def test_stream_rtl_elaborates_in_yosys(binary, tmp_path):
    # read as every flow reads a design (hwtools.synth.yosys_reads): through slang when a
    # vendored cell is in it (st_passthrough's spill register), so only a yosys with slang
    from agentsparse.hwtools import synth

    srcs = [*lib.SOURCES.values(), *sorted(kernel.RTL_DIR.glob("*.sv")),
            mp_kernel.RTL_DIR / "mp_passthrough.sv"]
    probe = subprocess.run([binary, "-p", "help read_slang"], capture_output=True, text=True,
                           timeout=60)
    k = kernel.write_kernel(tmp_path / "k", ["st_passthrough", "st_rle"])
    if synth.needs_slang(lib.with_library([*srcs, *k["sources"]])) and (
            probe.returncode != 0 or "No such command" in probe.stdout):
        pytest.skip(f"{binary}: no read_slang for the vendored cells")
    for unit in ("st_passthrough", "st_rle"):
        gen = kernel.write_build(tmp_path / unit, unit)
        design = lib.with_library([*srcs, gen["top_file"]])
        reads = synth.yosys_reads(design, "st_top",
                                  [gen["include_dir"], mp_kernel.RTL_DIR / "gen"])
        out = subprocess.run([binary, "-q", "-p", f"{reads}; hierarchy -check -top st_top; proc"],
                             capture_output=True, text=True, timeout=300)
        assert out.returncode == 0, out.stderr[-2000:]
    reads = synth.yosys_reads(lib.with_library(k["sources"]), "st_krnl", k["include_dirs"])
    out = subprocess.run([binary, "-q", "-p", f"{reads}; hierarchy -check -top st_krnl"],
                         capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]


def _asp(*args, cwd=None):
    # A clean ASP_* environment: label and parameter variables another test left in this
    # process (ASP_ROLE, ASP_VARIANT, ASP_PARAMS, ...) would relabel or re-parameterise the
    # records and make the role order depend on which tests ran before.
    env = {k: v for k, v in os.environ.items() if not k.startswith("ASP_")}
    return subprocess.run([sys.executable, "-m", "agentsparse.cli", *args], cwd=cwd,
                          capture_output=True, text=True, timeout=900, env=env)


def test_new_init_sim_in_a_fresh_study(tmp_path):
    from agentsparse.flow.new import NewError, template_dir

    try:
        template_dir(None)
    except NewError as exc:
        pytest.skip(f"no study template: {exc}")
    study = tmp_path / "codec"
    r = _asp("new", str(study), "--flavor", "rtl", "--harness", "stream", "--no-git")
    assert r.returncode == 0, r.stderr
    assert 'baseline = "st_passthrough"' in (study / "study.toml").read_text()
    r = _asp("-C", str(study), "harness", "init")
    assert r.returncode == 0, r.stdout + r.stderr
    pts = [{"unit": "codec", "point": {"n": 512}, "with_baseline": True},
           {"unit": "codec", "point": {"n": 200, "seed": 2}, "source": "random",
            "consumer": "check", "with_baseline": True}]
    (study / "harness_points.json").write_text(json.dumps(pts))
    r = _asp("-C", str(study), "harness", "sim", "--build-dir", str(tmp_path / "b"))
    assert r.returncode == 0, r.stdout + r.stderr
    rows = [json.loads(x) for x in (study / "results" / "records.jsonl").read_text()
            .splitlines()]
    assert [x["role"] for x in rows] == ["candidate", "baseline"] * 2, \
        [(x["unit"], x["role"], x.get("variant")) for x in rows]
    assert rows[0]["params"] == rows[1]["params"] and all(x["ok"] for x in rows)
    r = _asp("-C", str(study), "results", "vs-baseline", "--metric", "in_beats_per_cycle")
    assert r.returncode == 0 and r.stdout.count("| codec |") == 2, r.stdout
