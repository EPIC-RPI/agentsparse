"""Golden models of the harness library and the memory-path harness (pure Python), and the
pieces around them that need no simulator: config, header mirror, kernel generation, job
protocol, estimate, records and the build preparation."""

import json
import zipfile
from pathlib import Path

import pytest

from agentsparse.cli import build_parser
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.lib.model.test_asp_fifo import *  # noqa: F403
from agentsparse.harness.lib.model.test_asp_ram_sdp import *  # noqa: F403
from agentsparse.harness.lib.model.test_asp_width import *  # noqa: F403
from agentsparse.harness.memory_path import kernel, records
from agentsparse.harness.memory_path.fpga import build
from agentsparse.harness.memory_path.host import protocol
from agentsparse.harness.memory_path.model import config, estimate, index_gather
from agentsparse.harness.memory_path.model.test_models import *  # noqa: F403

P = config.params()


def test_generated_top_has_literal_ports_and_marker():
    text = kernel.generate_top("mp_k", ["mp_passthrough", "mp_index_gather"], P)
    assert "GENERATED" in "\n".join(text.splitlines()[:5])
    assert "output logic [63:0] m_axi_gmem_araddr" in text
    assert "input  logic [255:0] m_axi_gmem_rdata" in text
    assert "mp_index_gather u_unit1" in text and "N_UNITS = 2" in text
    with pytest.raises(ValueError):
        kernel.generate_top("x", [], P)
    srcs = kernel.unit_sources(["mp_passthrough", "mp_index_gather"])
    assert [s.stem for s in srcs] == ["mp_index_prefetch", "mp_passthrough", "mp_index_gather"]


def test_build_prepare_routes_the_master(tmp_path):
    prep = build.prepare(tmp_path, units=["mp_passthrough", "mp_index_gather"], bank=3)
    cfg = (tmp_path / "link.cfg").read_text()
    assert "sp=mp_krnl_1.gmem:HBM[3]" in cfg  # without it every allocation is NULL
    assert 'dataWidth="256"' in (tmp_path / "kernel.xml").read_text()
    assert (tmp_path / "gen" / "mp_params.svh").exists()
    assert json.loads((tmp_path / "build.json").read_text())["units"][0] == "mp_passthrough"
    with pytest.raises(ValueError):
        build.prepare(tmp_path, units=["mp_index_gather"])
    xo = tmp_path / "k.xo"
    with zipfile.ZipFile(xo, "w") as z:
        z.writestr("x/kernel.xml", '<kernel name="mp_krnl">')
        z.writestr("x/src/asp_fifo.sv", "")
    problems = build.check_xo(xo, "mp_krnl", prep["sources"])
    assert problems and all("missing" in m for m in problems)
    script = build.link_script(prep, {"vitis_settings": "/s.sh", "platform": "plat"})
    assert script.index("source /s.sh") < script.index("set -euo pipefail")
    assert "--save-temps" in script
    assert build.status(tmp_path)["state"] == "prepared"


def test_judge_flags_every_mismatch():
    job = index_gather.job({"pattern": "scattered", "n": 64}, P)
    from agentsparse.harness.memory_path.model.job import expected_counters

    exp = expected_counters(job, P)
    counters = dict.fromkeys(config.COUNTERS, 0)
    counters.update({k: exp[k] for k in ("requests", "beats_requested", "beats_delivered",
                                         "out_beats")}, busy_cycles=1000)
    raw = {"counters": counters, "checksum": exp["checksum"],
           "scratch": protocol.SCRATCH_TEST}
    good = protocol.judge(job, raw, P, "drain", job.expected)
    assert good["bit_exact"] and good["port_efficiency"] == exp["beats_delivered"] / 1000
    bad = protocol.judge(job, {**raw, "scratch": 0x1}, P, "drain", job.expected[:-1] + b"x")
    assert not bad["bit_exact"] and len(bad["mismatches"]) == 2
    regs = protocol.job_registers(job, 1, "throttled", 0x1_0000_0000, 0x1_8000_0000)
    assert regs[0x01C] == 1 and regs[0x020] == 0x8000_0000 and regs[0x010] == 2
    with pytest.raises(ValueError):
        protocol.job_registers(job, 0, "sink", 0x10, 0)


def test_baseline_job_matches_volume_and_params():
    job = index_gather.job({"pattern": "strided", "n": 100, "block_beats": 2}, P)
    base = protocol.baseline_job(job, P)
    assert base.unit == "mp_passthrough" and base.out_beats(P) == 200
    assert base.point == job.point
    runs = [{"role": "candidate", "point": job.point, "mode": "sink"},
            {"role": "baseline", "point": {"beats": 200}, "mode": "sink", "paired": True}]
    a, b = records.paired_params(runs, P)
    assert a == b and a["pattern"] == "strided" and a["BEAT_W"] == 256


def test_estimate_only_where_calibrated():
    job = index_gather.job({"pattern": "scattered", "n": 1024, "block_beats": 4}, P)
    est = estimate.estimate(job, P, "sink", profile="axi3_hbm_pc_256")
    assert est["estimated"] and est["binding"] == "occupancy"
    assert est["port_efficiency"] == pytest.approx(17 * 4 / 86 / 1.02, rel=1e-2)  # 1 pair
    # the default profile is the default preset's (hbm_u280_banks2): round trip 98.6
    dflt = estimate.estimate(job, P, "sink")
    assert dflt["profile"] == "axi3_hbm_pc_256_banks2" == estimate.PROFILE
    assert dflt["port_efficiency"] == pytest.approx(17 * 4 / 98.6, rel=3e-2)
    assert estimate.estimate(job, P, "drain") is None
    p512 = config.params({"BEAT_W": 512, "MAX_BURST": 64})
    assert estimate.estimate(index_gather.job({"n": 8}, p512), p512) is None


def test_cli_registers_harness_and_deploy():
    parser = build_parser()
    args = parser.parse_args(["harness", "sim", "--no-record", "--set", "BEAT_W=512"])
    assert args.func.__name__ == "_sim" and args.set == ["BEAT_W=512"]
    args = parser.parse_args(["deploy", "run", "--points", "p.json"])
    assert args.func.__name__ == "_deploy_run"
    args = parser.parse_args(["deploy", "build", "--unit", "mp_index_gather"])
    assert args.unit == ["mp_index_gather"]


def test_cocotb_runner_skips_without_simulator(monkeypatch, tmp_path):
    monkeypatch.setattr(cocotb_run, "tool_path", lambda name: None)
    r = cocotb_run.run(top="x", sources=[], test_module="t", test_dir=tmp_path,
                       build_dir=tmp_path)
    assert r["ok"] is None and "not found" in r["skipped"]


def test_starter_init_gives_a_runnable_study(tmp_path):
    from agentsparse import study
    from agentsparse.harness.cli import StudyDefaults
    from agentsparse.harness.memory_path import starter

    (tmp_path / "study.toml").write_text(
        '[study]\nname = "g"\ntop = "x"\n\n[harness]\nname     = "none"  # which\n'
        'baseline = "none"\n\n[style]\nwaivers = []\n')
    (tmp_path / "walkthrough.md").write_text("# Walkthrough\n")
    out = starter.init(tmp_path, "my_unit")
    assert (tmp_path / "hw" / "rtl" / "my_unit.sv").read_text().count("module my_unit") == 1
    st = study.load(tmp_path)
    assert st.harness["name"] == "memory-path" and st.harness["unit"] == "my_unit"
    assert "## my_unit" in (tmp_path / "walkthrough.md").read_text()
    again = starter.init(tmp_path, "my_unit")
    assert len(again["kept"]) == 5 and out["unit"] == "my_unit"
    d = StudyDefaults(tmp_path)
    assert d.unit == "my_unit" and d.sources[0].endswith("hw/rtl/my_unit.sv")
    assert d.job_ref.endswith("model/my_unit.py::job") and d.points.endswith(".json")


@pytest.fixture
def no_xclbinutil(monkeypatch):
    """The fake bitstreams here have no .xclbin.info beside them: without this the run
    would read them with xclbinutil, a vendor tool the merge tier never starts."""
    from agentsparse.hwtools import xclbin as xb

    monkeypatch.setattr(xb, "xclbinutil_path", lambda: None)
    monkeypatch.setattr(build, "tool_path", lambda name: None)  # the build status read too


def test_deploy_run_refuses_a_unit_missing_from_the_bitstream(tmp_path, no_xclbinutil):
    build.prepare(tmp_path, units=["mp_passthrough", "mp_index_gather"])
    (tmp_path / "mp_krnl.xclbin").write_bytes(b"x")
    (tmp_path / "link_exit.txt").write_text("0\n")
    pts = tmp_path / "pts.json"
    pts.write_text(json.dumps([{"unit": "my_new_unit", "point": {}}]))
    args = build_parser().parse_args(["deploy", "run", "--build-dir", str(tmp_path),
                                      "--points", str(pts), "--no-record"])
    with pytest.raises(SystemExit, match="new bitstream"):
        args.func(args)


def test_starter_init_for_a_builtin_unit_writes_no_rtl(tmp_path):
    from agentsparse.harness.memory_path import starter

    (tmp_path / "study.toml").write_text('[study]\nname = "g"\ntop = "x"\n')
    out = starter.init(tmp_path, "mp_index_gather")
    assert not (tmp_path / "hw" / "rtl" / "mp_index_gather.sv").exists()
    assert sorted(Path(p).name for p in out["written"]) == ["harness_points.json",
                                                            "mp_params.svh"]
    pts = json.loads((tmp_path / "harness_points.json").read_text())
    assert {p["unit"] for p in pts} == {"mp_index_gather"}


def test_deploy_run_from_a_study_with_a_new_unit_asks_for_a_new_link(
        tmp_path, monkeypatch, no_xclbinutil):
    from agentsparse.harness.memory_path import starter

    study_dir = tmp_path / "s"
    study_dir.mkdir()
    (study_dir / "study.toml").write_text('[study]\nname = "s"\ntop = "x"\n')
    starter.init(study_dir, "new_unit")
    bdir = tmp_path / "b"
    build.prepare(bdir, units=["mp_passthrough", "mp_index_gather"])
    (bdir / "mp_krnl.xclbin").write_bytes(b"x")
    (bdir / "link_exit.txt").write_text("0\n")
    monkeypatch.chdir(study_dir)
    args = build_parser().parse_args(["deploy", "run", "--build-dir", str(bdir)])
    with pytest.raises(SystemExit, match="new_unit.*new bitstream"):
        args.func(args)
