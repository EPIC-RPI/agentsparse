"""The study flow (agentsparse.flow): parameters, headers, testbench reports, the regress
driver, asp new and sweep plumbing. Vendor tools are never needed; steps that would use
them are forced to report skipped."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from agentsparse import results
from agentsparse.flow import hls, new, params, regress, rtl, sweep, tb, vectors

PKG_ROOT = Path(__file__).resolve().parents[1]

CONFIG = '''PARAMS = {"N": 8, "W": 4, "IDX_W": 3}


def derive(p):
    return {"IDX_W": (p["N"] - 1).bit_length()}


from agentsparse.flow.params import finalize  # noqa: E402

finalize(globals())
'''

MODEL = '''from config import PARAMS


def double(x):
    return 2 * x
'''

TEST = '''from config import PARAMS
from unit import double


def test_double():
    assert double(PARAMS["N"]) == 2 * PARAMS["N"]
'''

STUDY_TOML = '''[study]
name       = "tiny"
visibility = "open"            # or "private"
flavor     = "rtl"             # or "hls"
top        = "unit"
package    = "0"

[target]
clk_mhz = 300

[harness]
name     = "none"              # harness
baseline = "none"
'''


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "tiny"
    (root / "model").mkdir(parents=True)
    (root / "hw" / "rtl").mkdir(parents=True)
    (root / "study.toml").write_text(STUDY_TOML)
    (root / "model" / "config.py").write_text(CONFIG)
    (root / "model" / "unit.py").write_text(MODEL)
    (root / "model" / "test_unit.py").write_text(TEST)
    (root / "hw" / "rtl" / "unit.sv").write_text(
        '`include "params.svh"\nmodule unit (input logic clk, output logic [`W-1:0] q);\n'
        "  assign q = '0;\nendmodule\n")
    monkeypatch.delenv(params.ENV, raising=False)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [str(PKG_ROOT), *([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])]))
    return root


# ── parameters and headers ──────────────────────────────────────────────────────────────


def test_resolve_layers_and_derive():
    base = {"N": 8, "IDX_W": 3, "W": 4}
    derive = lambda p: {"IDX_W": (p["N"] - 1).bit_length()}  # noqa: E731
    assert params.resolve(base, [("--set", {"N": 1024})], derive)["IDX_W"] == 10
    # an explicitly set derived name wins over derive()
    got = params.resolve(base, [("--set", {"N": 1024, "IDX_W": 12})], derive)
    assert got["IDX_W"] == 12
    with pytest.raises(params.ParamError, match="does not define"):
        params.resolve(base, [("--set", {"M": 1})], derive)
    with pytest.raises(params.ParamError, match="derive"):
        params.resolve(base, [], lambda p: {"NEW": 1})


def test_finalize_reads_asp_params(monkeypatch, tmp_path):
    ns = {"PARAMS": {"N": 8, "IDX_W": 3}, "__file__": str(tmp_path / "model" / "config.py"),
          "derive": lambda p: {"IDX_W": (p["N"] - 1).bit_length()}}
    monkeypatch.setenv(params.ENV, json.dumps({"N": 64}))
    assert params.finalize(ns) == {"N": 64, "IDX_W": 6} and ns["PARAMS"]["N"] == 64
    (tmp_path / "spec.json").write_text(json.dumps({"params": {"N": 16}}))
    monkeypatch.delenv(params.ENV)
    ns["PARAMS"] = {"N": 8, "IDX_W": 3}
    assert params.finalize(ns)["IDX_W"] == 4  # spec.json is a layer too


def test_point_name_and_render():
    assert params.point_name({}) == "default"
    assert params.point_name({"N_IN": 1024, "K": 32}) == "K-32_N_IN-1024"
    sv = params.render("rtl", {"N": 8, "FAST": True})
    assert "`define N 8" in sv and "`define FAST 1" in sv and "Do not edit" in sv
    h = params.render("hls", {"N": 8}, point="N-8")
    assert "#define N 8" in h and "point N-8" in h
    with pytest.raises(params.ParamError):
        params.render("vhdl", {})


def test_mirror_check_stale_regen_and_overrides(study):
    hdr = study / params.HEADER["rtl"]
    values = params.mirror_check(study, "rtl", {}, hdr.parent)  # missing: written
    assert values == {"N": 8, "W": 4, "IDX_W": 3} and "`define IDX_W 3" in hdr.read_text()
    hdr.write_text(hdr.read_text().replace("`define N 8", "`define N 9"))
    with pytest.raises(params.ParamError, match="stale"):
        params.mirror_check(study, "rtl", {}, hdr.parent)
    params.mirror_check(study, "rtl", {}, hdr.parent, regen=True)
    gen = study / "build" / "N-1024" / "gen"
    values = params.mirror_check(study, "rtl", {"N": 1024}, gen)
    assert values["IDX_W"] == 10 and "`define IDX_W 10" in (gen / "params.svh").read_text()
    assert "`define N 8" in hdr.read_text()  # the committed header is untouched


def test_mirror_check_catches_a_config_that_ignores_overrides(study):
    (study / "model" / "config.py").write_text('PARAMS = {"N": 8, "W": 4, "IDX_W": 3}\n')
    with pytest.raises(params.ParamError, match="finalize"):
        params.mirror_check(study, "rtl", {"N": 16}, study / "build" / "gen")


# ── testbench report ────────────────────────────────────────────────────────────────────


def test_report_noop_without_driver(monkeypatch):
    monkeypatch.delenv(tb.ENV, raising=False)
    tb.report(cycles=10, elems=5)  # must not raise or write anywhere


def test_report_and_summarize(monkeypatch, tmp_path):
    f = tmp_path / "r.jsonl"
    monkeypatch.setenv(tb.ENV, str(f))
    tb.report(cycles=100, elems=50, vectors=50, latency_cycles=3)
    tb.report(cycles=60, elems=50, vectors=50, latency_cycles=4, port_efficiency=0.9,
              bursts=(7, "count"))
    s = tb.summarize(tb.read(f))
    assert s["cycles"] == 160 and s["vectors"] == 100 and s["cycles_per_elem"] == 1.6
    assert s["latency_cycles"] == 4 and s["port_efficiency"] == 0.9 and s["bursts"] == (7, "count")
    assert tb.read(tmp_path / "missing") == [] and tb.summarize([]) == {}


# ── regress driver ──────────────────────────────────────────────────────────────────────


def test_through_aliases():
    assert regress.through_step("rtl", None) == "synth_fpga"
    # hls: the generated RTL goes through the rtl steps, Vivado synthesis included
    assert regress.through_step("hls", None) == "synth_fpga"
    assert regress.through_step("rtl", "sim") == "sim_rtl"
    assert regress.through_step("hls", "csynth") == "hls"
    assert regress.through_step("rtl", "route") == "route_fpga"
    with pytest.raises(regress.FlowError):
        regress.through_step("rtl", "cosim")


def test_regress_through_golden_records(study):
    out = regress.Run(study, through="golden", echo=None).run()
    assert out["ok"] and [s["name"] for s in out["steps"]] == ["mirror", "golden"]
    rows = results.load(study)
    assert len(rows) == 1 and rows[0]["link"] == "function" and rows[0]["tier"] == "model"
    assert rows[0]["metrics"]["passed"]["value"] == 1 and rows[0]["params"]["N"] == 8


def test_regress_override_point_and_skips(study, monkeypatch):
    monkeypatch.setattr(rtl, "sim_tools", lambda: {"ok": False, "missing": ["verilator"]})
    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: {"ok": False, "skipped": True})
    monkeypatch.setattr(rtl, "vivado_tools", lambda: False)
    lines: list[str] = []
    # the tiny fixture is not written to the style contract: leave lint out here
    out = regress.Run(study, overrides={"N": 64}, echo=lines.append,
                      only=["mirror", "golden", "sim_rtl", "synth_fpga"]).run()
    by = {s["name"]: s for s in out["steps"]}
    assert out["ok"] and out["point"] == "N-64" and out["params"]["IDX_W"] == 6
    assert by["sim_rtl"]["status"] == "skip" and by["synth_fpga"]["status"] == "skip"
    assert (study / "build" / "N-64" / "gen" / "params.svh").is_file()
    assert any("SKIPPED" in ln for ln in lines) and lines[-1].startswith("REGRESS PASSED")


def test_regress_runs_lint_when_installed(study):
    import importlib.util

    if importlib.util.find_spec("agentsparse.lint") is None:
        pytest.skip("agentsparse.lint not installed")
    out = regress.Run(study, through="lint", record=False, echo=None).run()
    # the fixture's unit.sv has no header tags: lint must fail it, and stop the run there
    assert out["failed_step"] == "lint" and out["steps"][-1]["name"] == "lint"


def test_regress_golden_failure_stops(study):
    (study / "model" / "test_unit.py").write_text("def test_bad():\n    assert False\n")
    out = regress.Run(study, echo=None).run()
    assert not out["ok"] and out["failed_step"] == "golden" and len(out["steps"]) == 2
    assert results.load(study)[-1]["ok"] is False


def test_regress_no_testbench_fails_when_tools_present(study, monkeypatch):
    monkeypatch.setattr(rtl, "sim_tools", lambda: {"ok": True, "missing": []})
    out = regress.Run(study, through="sim_rtl", record=False, echo=None,
                      only=["mirror", "sim_rtl"]).run()
    assert out["failed_step"] == "sim_rtl" and "no testbenches" in out["steps"][-1]["detail"]


def test_testbench_discovery_orders_top_last(study):
    for m in ("unit", "a_child", "z_child", "hls"):
        (study / "tb" / m).mkdir(parents=True)
        (study / "tb" / m / f"test_{m}.py").write_text("")
    assert rtl.testbenches(study, "unit") == ["a_child", "z_child", "unit"]


def test_seam_step_runs_only_with_a_seam_section(study, monkeypatch):
    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: {"ok": False, "skipped": True})
    monkeypatch.setattr(rtl, "vivado_tools", lambda: False)
    run = regress.Run(study, record=False, echo=None)
    assert "seam" not in run.planned()
    arch_doc = {"name": "x", "platform": {"part": "p", "clk_mhz": 300},
                "slots": {"cu": {"budget": {"lut": 10},
                                 "interface": {"rtl": {"clock": "clk", "reset": "rst_n"}}}}}
    (study / "model" / "arch.json").write_text(json.dumps(arch_doc))
    with (study / "study.toml").open("a") as fh:
        fh.write('\n[seam]\nmanifest = "model/arch.json"\nslot = "cu"\n')
    run = regress.Run(study, record=False, echo=None, only=["mirror", "synth_fpga"])
    assert run.planned()[-1] == "seam"
    out = run.run()
    seam = out["steps"][-1]
    # unit.sv has no rst_n port: the interface check fails, the budget is skipped
    assert seam["name"] == "seam" and seam["status"] == "fail" and "rst_n" in seam["detail"]


def test_asp_cli_regress_json(study):
    env = {**os.environ, "PYTHONPATH": str(PKG_ROOT)}
    proc = subprocess.run([sys.executable, "-m", "agentsparse.cli", "-C", str(study), "regress",
                           "--through", "golden", "--set", "N=32", "--json"],
                          capture_output=True, text=True, env=env, timeout=300)
    out = json.loads(proc.stdout)
    assert proc.returncode == 0 and out["point"] == "N-32" and out["params"]["IDX_W"] == 5


# ── vectors and hls parsers ─────────────────────────────────────────────────────────────


def test_vectors_roundtrip(tmp_path):
    names = vectors.write(tmp_path, {"a": ({"x": np.arange(4, dtype=np.int16)}, {"n": 4}),
                                     "b": ({"x": np.zeros(2, dtype=np.int16)}, {"n": 2})})
    assert names == ["a", "b"] and (tmp_path / "a" / "x.bin").stat().st_size == 8
    meta = vectors.read_cases(tmp_path)
    assert [m["n"] for m in meta] == [4, 2]
    # the C helper finds scalars by the pattern '"key": '
    assert '"n": 4' in (tmp_path / "a" / "meta.json").read_text()


def test_parse_cosim_and_csynth_metrics(tmp_path):
    rpt = tmp_path / "top_cosim.rpt"
    rpt.write_text("| RTL | Status | min | avg | max |\n"
                   "|  Verilog|    Pass|      218|      300|      482|\n")
    co = hls.parse_cosim(rpt)
    assert co["ok"] and co["latency_max"] == 482 and co["latency_min"] == 218
    assert hls.parse_cosim(tmp_path / "none.rpt")["ok"] is False
    cs = {"resources": {"LUT": 10, "FF": 20, "DSP": 0, "BRAM_18K": 3, "URAM": 0},
          "estimated_clock_ns": 2.5, "target_clock_ns": 3.333,
          "latency_cycles": {"worst": 404}, "interval_cycles": {"max": 405}}
    m = hls.csynth_metrics(cs, 300)
    # csynth's clock and trip-count latency under names of their own (tier est_hls):
    # never wns_ns / fmax_mhz / latency_cycles, the names of a measurement
    assert m["bram_tiles"] == 1.5 and m["est_wns_ns"] == (0.833, "ns")
    assert m["est_fmax_mhz"] == (400.0, "MHz")
    assert m["latency_max_cycles"] == (404, "cycles")
    assert m["interval_max_cycles"] == (405, "cycles")
    assert not {"wns_ns", "fmax_mhz", "latency_cycles", "interval_cycles"} & set(m)


# ── asp new and sweep plumbing ──────────────────────────────────────────────────────────


def _template(tmp_path: Path) -> Path:
    t = tmp_path / "tmpl"
    for rel in ("hw/rtl/a.sv", "hw/hls/b.cpp", "tb/a/test_a.py", "tb/hls/tb.cpp",
                "walkthrough.md", "walkthrough.hls.md", "README.md", "docs/x.md",
                "model/config.py", "decisions.md", "build/junk"):
        (t / rel).parent.mkdir(parents=True, exist_ok=True)
        (t / rel).write_text("x\n")
    (t / "study.toml").write_text(STUDY_TOML)
    (t / "template.toml").write_text(
        '[template]\ndrop = ["README.md", "docs"]\n'
        '[flavor.rtl]\ntop = "a"\ndrop = ["hw/hls", "tb/hls", "walkthrough.hls.md"]\n'
        '[flavor.hls]\ntop = "b"\ndrop = ["hw/rtl", "tb/a", "walkthrough.md"]\n'
        'rename = { "walkthrough.hls.md" = "walkthrough.md" }\n')
    return t


def test_new_keeps_one_flavor_and_fills_study_toml(tmp_path):
    t = _template(tmp_path)
    out = new.create(tmp_path / "s-hls", flavor="hls", template=t, harness="replay", git=False)
    s = tmp_path / "s-hls"
    assert out["top"] == "b" and (s / "hw/hls/b.cpp").is_file()
    assert not (s / "hw/rtl").exists() and not (s / "README.md").exists()
    assert not (s / "build").exists() and not (s / "template.toml").exists()
    assert (s / "walkthrough.md").is_file() and not (s / "walkthrough.hls.md").exists()
    toml = (s / "study.toml").read_text()
    assert 'name       = "s-hls"' in toml and 'flavor     = "hls"' in toml
    assert 'top        = "b"' in toml and 'name     = "replay"' in toml
    assert "# or \"private\"" in toml  # comments survive
    lines = [ln for ln in toml.splitlines() if "#" in ln and not ln.startswith("#")]
    assert len({ln.index("#") for ln in lines}) == 1, lines  # in one column, as written
    assert 'name     = "replay"            # harness' in toml
    toml = new.set_toml_value(toml, "harness", "name", "a-very-long-harness-name-here")
    assert 'name     = "a-very-long-harness-name-here" # harness' in toml  # one space at least
    assert "study created" in (s / "decisions.md").read_text()
    assert str(tmp_path) not in (s / "decisions.md").read_text()  # no local path leaks
    with pytest.raises(new.NewError, match="not empty"):
        new.create(s, flavor="rtl", template=t, git=False)
    with pytest.raises(new.NewError, match="no flavor"):
        new.create(tmp_path / "x", flavor="allo", template=t, git=False)
    with pytest.raises(new.NewError, match="template.toml"):
        new.create(tmp_path / "y", flavor="rtl", template=tmp_path, git=False)


def test_new_in_one_repository_reads_only_the_templates_own_changes(tmp_path):
    """The public layout holds framework and template in one repository: an edit in the
    framework's directory marked every new study's template "(uncommitted changes)"."""
    repo = tmp_path / "repo"
    t = _template(repo)
    (repo / "agentsparse").mkdir()
    (repo / "agentsparse" / "x.py").write_text("a = 1\n")

    def git(*args: str) -> None:
        subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t",
                        *args], check=True, capture_output=True)

    git("init", "-q")
    git("add", "-A")
    git("commit", "-qm", "both")
    (repo / "agentsparse" / "x.py").write_text("a = 2\n")  # outside the template
    out = new.create(tmp_path / "s1", flavor="rtl", template=t, git=False)
    assert out["template_commit"] and out["template_dirty"] is False
    assert "uncommitted" not in (tmp_path / "s1" / "decisions.md").read_text()
    (t / "decisions.md").write_text("changed\n")  # inside it
    assert new.create(tmp_path / "s2", flavor="rtl", template=t, git=False)["template_dirty"]


def test_sweep_grid_and_summary():
    grid = sweep.parse_grid(["K=8,32", "N_IN=64,1024"])
    assert grid == {"K": [8, 32], "N_IN": [64, 1024]}
    pts = sweep.points(grid, {"N_OUT": 16})
    assert len(pts) == 4 and pts[-1] == {"N_OUT": 16, "K": 32, "N_IN": 1024}
    with pytest.raises(ValueError):
        sweep.parse_grid(["K"])
    rec = {"id": "r1", "link": "cost", "tier": "synth_fpga", "unit": "u", "estimated": False,
           "metrics": {"lut": {"value": 5, "unit": "count"}}}
    sim = {"id": "r2", "link": "function", "tier": "sim_rtl", "unit": "u", "estimated": False,
           "metrics": {"cycles_per_elem": {"value": 1.2, "unit": "cycles/elem"}}}
    row = sweep.summarize({"overrides": {"K": 8}, "ok": True, "records": ["r1", "r2"],
                           "wall_seconds": 3.0}, {"r1": rec, "r2": sim}, "u")
    assert row == {"K": 8, "role": "candidate", "ok": True, "failed_step": "", "lut": 5,
                   "cycles_per_elem": 1.2,
                   "wall_s": 3.0}


def test_combinational_top_has_no_timing_verdict(study, monkeypatch):
    """synth_fpga on a design with no register-to-register path: timing n/a, the step
    passes, the record says why and is ok (one rule: hwtools.vivado.timing_verdict)."""
    from agentsparse.hwtools import vivado

    stage = {"wns_ns": None, "timed": False, "utilization": {"lut": 113, "ff": 0, "dsp": 0,
                                                              "bram_tiles": 0, "uram": 0}}
    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: {"ok": False, "skipped": True})
    monkeypatch.setattr(rtl, "vivado_tools", lambda: True)
    def fake_run(srcs, top, incdirs, clk_mhz, workdir, **kw):
        Path(workdir).mkdir(parents=True, exist_ok=True)
        return {"ok": True, "synth": stage, "impl": None, "part": "xcfake", "clk_mhz": 300.0,
                "timing": vivado.timing_verdict(stage), "timing_met": True}

    monkeypatch.setattr(rtl, "vivado_run", fake_run)
    lines: list[str] = []
    out = regress.Run(study, echo=lines.append, only=["mirror", "synth_fpga"]).run()
    assert out["ok"], out["steps"]
    detail = out["steps"][-1]["detail"]
    assert "timing n/a (no register-to-register path)" in detail and "TIMING FAILED" not in detail
    assert "WNS None" not in "\n".join(lines)
    rec = [r for r in results.load(study) if r["tier"] == "synth_fpga"][-1]
    assert rec["ok"] is True and "timing: n/a" in rec["note"] and "harness.md" in rec["note"]
    # the same stage with registers is a failure, in the step and the record alike
    stage["utilization"]["ff"] = 4
    out = regress.Run(study, echo=None, only=["mirror", "synth_fpga"]).run()
    assert not out["ok"] and "TIMING FAILED" in out["steps"][-1]["detail"]
    rec = [r for r in results.load(study) if r["tier"] == "synth_fpga"][-1]
    assert rec["ok"] is False and "clock port" in rec["note"]


def test_rtl_synthesis_uses_the_study_part(study, monkeypatch):
    """[target] part reaches Vivado for RTL synthesis, not only for HLS (before,
    flow/regress.py passed it to HLS alone and RTL ran on the site's part)."""
    from agentsparse.hwtools import vivado

    seen: list[object] = []

    def fake_ooc(srcs, top, clk_port, clk_mhz, **kw):
        seen.append(kw.get("part"))
        return {"ok": False, "error": "stop here", "part": kw.get("part")}

    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: {"ok": False, "skipped": True})
    monkeypatch.setattr(rtl, "vivado_tools", lambda: True)
    monkeypatch.setattr(vivado, "ooc", fake_ooc)
    toml = study / "study.toml"
    toml.write_text(toml.read_text().replace("clk_mhz = 300",
                                             'clk_mhz = 300\npart = "xcvu9p-flga2104-2-e"'))
    regress.Run(study, echo=None, only=["mirror", "synth_fpga"]).run()
    assert seen == ["xcvu9p-flga2104-2-e"]
    toml.write_text(toml.read_text().replace('part = "xcvu9p-flga2104-2-e"', 'part = "site"'))
    regress.Run(study, echo=None, only=["mirror", "synth_fpga"]).run()
    assert seen[-1] is None  # "site": ooc() falls back to the site config's part


def test_synthesis_prints_placement_warnings(study, monkeypatch):
    """``asp synth`` reads the synthesis's widest nets (vivado_ooc.tcl synth_fanout.tsv)
    and warns about an address shared by a wide LUTRAM buffer (docs/fit.md)."""
    from agentsparse.hwtools import vivado

    def fake_ooc(srcs, top, clk_port, clk_mhz, **kw):
        wd = Path(kw["workdir"])
        wd.mkdir(parents=True, exist_ok=True)
        (wd / "synth_fanout.tsv").write_text(
            "#fanout\tdriver\tlutram_loads\tce_loads\tnet\n774\tLUT6\t774\t0\tu_p/waddr\n")
        stage = {"wns_ns": 0.2, "tns_ns": 0.0, "failing_endpoints": 0, "total_endpoints": 10,
                 "utilization": {"lut": 100, "ff": 10, "dsp": 0}, "critical_path": None,
                 "hierarchy": None}
        return {"ok": True, "synth": stage, "impl": None, "timing": "met", "timing_met": True,
                "clk_mhz": clk_mhz, "part": "p", "vivado_version": "Vivado v2023.2"}

    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: {"ok": False, "skipped": True})
    monkeypatch.setattr(rtl, "vivado_tools", lambda: True)
    monkeypatch.setattr(vivado, "ooc", fake_ooc)
    out = regress.Run(study, echo=None, only=["mirror", "synth_fpga"], record=False).run()
    step = next(s for s in out["steps"] if s["name"] == "synth_fpga")
    assert "774 distributed-RAM cells" in step["detail"]
    assert step["data"]["placement_warnings"]
