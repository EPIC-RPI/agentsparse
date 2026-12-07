"""Simulation tests of the harness (cocotb + Verilator): every module testbench, the
library at two shapes and the whole kernel with both units against the calibrated memory
model at 256-bit and 512-bit beats. Skipped cleanly when the simulator is absent."""

import json

import pytest

from agentsparse.harness.lib import SOURCES, TB_DIR, cocotb_run
from agentsparse.harness.memory_path import kernel as mp_kernel
from agentsparse.harness.memory_path.sim.run import simulate
from agentsparse.harness.memory_path.tb import MODULES, run_module_tb

AVAILABLE, WHY = cocotb_run.available()
pytestmark = [pytest.mark.hardware,
              pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")]


def _ok(r):
    assert r["ok"], r.get("error") or r.get("log_tail") or r


@pytest.mark.parametrize("module", MODULES)
def test_module_testbench(module, tmp_path):
    _ok(run_module_tb(module, tmp_path))


@pytest.mark.parametrize("module", ["mp_index_gather", "mp_drain", "mp_rd_adapter"])
def test_module_testbench_512(module, tmp_path):
    _ok(run_module_tb(module, tmp_path, {"BEAT_W": 512, "MAX_BURST": 64}))


@pytest.mark.parametrize(("top", "params"), [("asp_fifo", {"WIDTH": 16, "DEPTH": 4}),
                                              ("asp_fifo", {"WIDTH": 40, "DEPTH": 16}),
                                              ("asp_ram_sdp", {"AW": 4, "DW": 32}),
                                              ("asp_ram_sdp", {"AW": 10, "DW": 33})])
def test_library(top, params, tmp_path):
    _ok(cocotb_run.run(top=top, sources=[SOURCES[top]], test_module=f"test_{top}",
                       test_dir=TB_DIR / top, build_dir=tmp_path, parameters=params,
                       env={"ASP_TB_PARAMS": json.dumps(params)}))


JOBS = [
    {"unit": "mp_passthrough", "point": {"beats": 2048}, "mode": "sink"},
    {"unit": "mp_index_gather", "point": {"pattern": "scattered", "n": 128, "seed": 2},
     "mode": "drain", "with_baseline": True},
    # reset mid-job (drain writes and reads in flight); the jobs after it must be exact
    {"unit": "mp_index_gather", "point": {"pattern": "scattered", "n": 128, "seed": 5},
     "mode": "drain", "reset_after": 150},
    {"unit": "mp_index_gather", "point": {"pattern": "runs", "n": 128, "block_beats": 2},
     "mode": "throttled"},
]
# The write side the operator shell's tests use: AW/W back-pressure,
# B 400 +- 100 cycles after WLAST, a burst's bytes in memory only with its B.
WRITE_STRESS = {"aw_ready_p": 0.5, "w_ready_p": 0.6, "b_latency": 400, "b_jitter": 100,
                "seed": 3}
BEAT_BYTES = {True: 32, False: 64}  # by "the default configuration" (256-bit beats)
ZERO_JOB = """from agentsparse.harness.memory_path.model import passthrough


def job(point, p):
    j = passthrough.job(point, p)  # all-zero data: every output beat is zero
    j.image, j.expected = bytes(len(j.image)), bytes(len(j.expected))
    return j
"""
LSWAP = "mp_lswap"  # mp_passthrough with 32-bit words 0 and 1 of every output beat swapped


def lane_swap_unit(tmp_path):
    """A unit whose output differs from the golden stream only by two 32-bit words swapped
    in every beat: the XOR-folded checksum cannot see it (model/checksum.py); the full-
    stream comparison of the simulation must."""
    text = (mp_kernel.RTL_DIR / "mp_passthrough.sv").read_text()
    text = text.replace("module mp_passthrough (", f"module {LSWAP} (", 1)
    text = text.replace("endmodule : mp_passthrough", f"endmodule : {LSWAP}")
    assert text.count("      .out_data,\n") == 1
    text = text.replace("      .out_data,\n", "      .out_data(out_pre),\n")
    head, sep, rest = text.partition("\n);\n")
    assert sep
    text = (head + sep + "  logic [`MP_OUT_W-1:0] out_pre;\n"
            "  assign out_data = {out_pre[`MP_OUT_W-1:64], out_pre[31:0], out_pre[63:32]};\n"
            + rest)
    tmp_path.mkdir(parents=True, exist_ok=True)
    path = tmp_path / f"{LSWAP}.sv"
    path.write_text(text)
    return path


@pytest.mark.parametrize("overrides", [None, {"BEAT_W": 512, "MAX_BURST": 64}])
def test_kernel_bit_exact_with_counters(overrides, tmp_path):
    """The kernel smoke: bit-exact jobs in every mode under the write stress, every job
    checked beyond the checksum (full output stream, write region, POISON, idle only after
    the writes are acknowledged, protocol monitors), a reset in mid-job that leaves
    nothing behind, and a lane swap the checksum misses caught by the stream comparison."""
    src = lane_swap_unit(tmp_path / "src")
    swap = {"unit": LSWAP, "point": {"beats": 300}, "mode": "sink",
            "job_ref": "agentsparse.harness.memory_path.model.passthrough::job"}
    # planted through the bench (no extra compile): the bound region moved one beat off
    # the output region, so the drain's own writes are outside it; and one written beat
    # lost from an all-zero output, which only POISON (not a zero default) shows unwritten
    zero = tmp_path / "zero_job.py"
    zero.write_text(ZERO_JOB)
    planted = [{"unit": "mp_passthrough", "point": {"beats": 64}, "mode": "drain",
                "plant": {"reach_offset": BEAT_BYTES[overrides is None]}},
               {"unit": "mp_passthrough", "point": {"beats": 64}, "mode": "drain",
                "job_ref": f"{zero}::job", "plant": {"lose_write_beat": 5}}]
    out = simulate([*JOBS, swap, *planted],
                   units=["mp_passthrough", "mp_index_gather", LSWAP],
                   overrides=overrides, build_dir=tmp_path / "b", write=WRITE_STRESS,
                   extra_sources=[src])
    runs = out["results"]
    assert runs, out["verdict"].get("log_tail")
    assert [r["role"] for r in runs] == ["baseline", "candidate", "baseline", "candidate",
                                         "candidate", "baseline", "baseline"]
    reach, lost = runs[-2:]
    assert not reach["bit_exact"] and any(m.startswith("write outside the output region")
                                          for m in reach["mismatches"]), reach["mismatches"]
    assert not lost["bit_exact"] and any(m.startswith("drained output differs")
                                         for m in lost["mismatches"]), lost["mismatches"]
    runs = runs[:-2]
    good, swapped = runs[:-1], runs[-1]
    assert all(r["bit_exact"] for r in good), [r["mismatches"] for r in good]
    assert not [v for r in runs for v in r["protocol_violations"]]
    assert all(m.startswith("0 violations") for m in out["monitors"])
    assert all("every output beat compared" in r["bit_exact_basis"] for r in good
               if r["mode"] != "drain")
    (reset,) = out["resets"]
    assert reset["busy_at_reset"] and reset["idle_after"] and reset["magic_ok"]
    # the reset came with reads and (under the stress, B 400 cycles late) writes in flight;
    # at 512-bit beats the job is shorter and the reset comes before its first write
    assert reset["ar_before_reset"] > 0
    assert reset["aw_before_reset"] > 0 or overrides is not None
    # the lane swap: the golden checksum, so only the stream comparison sees it
    assert not swapped["bit_exact"] and not out["ok"]
    assert any("although its checksum matches the golden one" in m
               for m in swapped["mismatches"]), swapped["mismatches"]
    assert not any(m.startswith("checksum") for m in swapped["mismatches"])
    # sim_cycles counts from the CTRL write (start), not from the table and register
    # writes before it (669 once became 1088 on the same job): in sink
    # and throttled mode it is the busy time plus the host's last STATUS and counter reads
    for r in runs:
        if r["mode"] != "drain":
            assert 0 <= r["sim_cycles"] - r["counters"]["busy_cycles"] <= 100, r["sim_cycles"]
    first = runs[0]
    assert first["counters"]["beats_delivered"] == 2048
    assert 0.8 < first["port_efficiency"] <= 1.0  # long sequential bursts near one per cycle
    assert runs[2]["paired"] and runs[2]["point"] == runs[1]["point"]


@pytest.mark.parametrize(("module", "overrides"), [
    ("mp_zip2", {"OUT_BEATS": 2}), ("mp_zip2", {"OUT_BEATS": 4}), ("mp_zip2", {"TAG_W": 1}),
    ("mp_zip2", {"BEAT_W": 512, "MAX_BURST": 64}), ("mp_dup", {"OUT_BEATS": 2}),
    ("mp_dup", {"OUT_BEATS": 4}), ("mp_passthrough", {"OUT_BEATS": 2}),
    ("mp_index_gather", {"OUT_BEATS": 4}), ("mp_checksum", {"OUT_BEATS": 2})])
def test_module_testbench_wide_and_multistream(module, overrides, tmp_path):
    _ok(run_module_tb(module, tmp_path, overrides))


@pytest.mark.parametrize("widths", [{"IN_W": 256, "OUT_W": 512}, {"IN_W": 256, "OUT_W": 1024},
                                    {"IN_W": 1024, "OUT_W": 256}, {"IN_W": 512, "OUT_W": 512}])
def test_width_adapter_shapes(widths, tmp_path):
    _ok(cocotb_run.run(top="asp_width", sources=[SOURCES["asp_width"]],
                       test_module="test_asp_width", test_dir=TB_DIR / "asp_width",
                       build_dir=tmp_path, parameters=widths,
                       env={"ASP_TB_PARAMS": json.dumps(widths)}))


WIDE_JOBS = [
    {"unit": "mp_zip2", "point": {"streams": 2, "beats": 1024}, "mode": "sink",
     "with_baseline": True},
    {"unit": "mp_zip2", "point": {"streams": 4, "beats": 256, "seed": 3}, "mode": "drain",
     "rsp_policy": "starve:1:300"},
    {"unit": "mp_zip2", "point": {"streams": 2, "beats": 300, "stride_pages": 3},
     "mode": "drain", "rsp_policy": "round_robin"},
    {"unit": "mp_dup", "point": {"beats": 2048}, "mode": "sink", "with_baseline": True},
    {"unit": "mp_dup", "point": {"beats": 333}, "mode": "drain"},
    {"unit": "mp_passthrough", "point": {"beats": 301}, "mode": "drain"},
    {"unit": "mp_index_gather", "point": {"pattern": "scattered", "n": 99, "block_beats": 1,
                                          "seed": 4}, "mode": "drain"},
]


@pytest.mark.parametrize("out_beats", [1, 2])
def test_kernel_multistream_and_wide_output_bit_exact(out_beats, tmp_path):
    units = ["mp_passthrough", "mp_index_gather", "mp_zip2", "mp_dup"]
    out = simulate(WIDE_JOBS, units=units, overrides={"OUT_BEATS": out_beats},
                   build_dir=tmp_path)
    _ok(out["verdict"])
    runs = out["results"]
    assert all(r["bit_exact"] for r in runs), [r["mismatches"] for r in runs]
    dup = next(r for r in runs if r["unit"] == "mp_dup" and r["mode"] == "sink")
    # an expanding unit is capped at 1/2 of the port by a one-beat consumer, not by a wide one
    assert (dup["port_efficiency"] < 0.5) == (out_beats == 1)
    assert dup["counters"]["out_beats"] == 2048 * 2 // out_beats
    policy = next(r for r in runs if r.get("memory_model", {}).get("rsp_policy"))
    assert policy["memory_model"]["rsp_policy"]["kind"] == "starve"
