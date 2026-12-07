"""Flow fixes found by cold-start user agents: the include path of an overridden point, the
advisory yosys estimate (failure, repeats, use_dsp), the simulation heartbeat and timeout,
`asp new` pointing at `asp next`, and the lint waiver key and formatter hint."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
import test_flow

from agentsparse import cli, lint, results
from agentsparse.flow import regress, rtl
from agentsparse.hwtools.site import tool_path

needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not found (lint reads its tree)")

HAVE_SIM = rtl.sim_tools()["ok"]  # site config or PATH, as the flow finds them


@pytest.fixture
def study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The flow tests' minimal rtl study, in a git repository (clean commits)."""
    return test_flow.study.__wrapped__(tmp_path, monkeypatch)


# -- A: an overridden point still finds the committed gen/ headers ------------------------------


def test_overridden_point_keeps_the_committed_gen_dir_on_the_path(study):
    run = regress.Run(study, overrides={"N": 16}, record=False)
    assert run.incdirs == [study / "build" / "N-16" / "gen", study / "hw" / "rtl" / "gen"]
    assert regress.Run(study, record=False).incdirs == [study / "hw" / "rtl" / "gen"]


def test_overridden_point_passes_both_dirs_to_the_tools(study, monkeypatch):
    seen: dict[str, list[Path]] = {}
    monkeypatch.setattr(rtl, "yosys_estimate",
                        lambda srcs, top, inc: seen.setdefault("yosys", inc) and
                        {"ok": False, "skipped": True})
    monkeypatch.setattr(rtl, "vivado_tools", lambda: False)
    regress.Run(study, overrides={"N": 16}, record=False, only=["mirror", "synth_fpga"]).run()
    assert seen["yosys"][-1] == study / "hw" / "rtl" / "gen"


@pytest.mark.skipif(not HAVE_SIM, reason="verilator / cocotb not available")
def test_overridden_point_simulates_with_a_harness_header(study):
    """The memory-path case: a unit includes a second committed header from hw/rtl/gen
    (there: mp_params.svh) that the flow does not render per point."""
    gen = study / "hw" / "rtl" / "gen"
    gen.mkdir(parents=True, exist_ok=True)
    (gen / "extra_params.svh").write_text("// GENERATED\n`define EXTRA_W 3\n")
    (study / "hw" / "rtl" / "unit.sv").write_text(
        '`include "params.svh"\n`include "extra_params.svh"\n'
        "module unit (input logic clk, output logic [`W+`EXTRA_W-1:0] q);\n"
        "  assign q = '0;\nendmodule\n")
    (study / "tb" / "unit").mkdir(parents=True)
    (study / "tb" / "unit" / "test_unit.py").write_text(
        "import cocotb\nfrom cocotb.triggers import Timer\n\n\n@cocotb.test()\n"
        "async def test_q(dut):\n    await Timer(1, unit='ns')\n    assert int(dut.q.value) == 0\n")
    out = regress.Run(study, overrides={"N": 16}, record=False,
                      only=["mirror", "sim_rtl"]).run()
    assert out["ok"], out["steps"]


# -- B: the yosys estimate is advisory -----------------------------------------------------------


def _fake_vivado(monkeypatch, lut: int = 7) -> None:
    stage = {"wns_ns": 1.0, "timed": True, "utilization": {"lut": lut, "ff": 2, "dsp": 0,
                                                            "bram_tiles": 0, "uram": 0}}
    monkeypatch.setattr(rtl, "vivado_tools", lambda: True)

    def run(srcs, top, incdirs, clk_mhz, workdir, **kw):
        Path(workdir).mkdir(parents=True, exist_ok=True)
        return {"ok": True, "synth": stage, "impl": None, "part": "xcfake", "clk_mhz": 300.0,
                "timing": "met", "timing_met": True}

    monkeypatch.setattr(rtl, "vivado_run", run)


def test_failed_yosys_estimate_does_not_stop_vivado(study, monkeypatch):
    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: {"ok": False, "error": "yosys: boom",
                                                           "log_tail": "ERROR"})
    _fake_vivado(monkeypatch)
    out = regress.Run(study, echo=None, only=["mirror", "synth_fpga"]).run()
    step = out["steps"][-1]
    assert out["ok"] and step["status"] == "pass", step
    assert "yosys estimate FAILED (advisory" in step["detail"] and "vivado synth" in step["detail"]
    assert [r["tier"] for r in results.load(study)] == ["synth_fpga"]
    # without Vivado a failed estimate leaves nothing measured: the step fails
    monkeypatch.setattr(rtl, "vivado_tools", lambda: False)
    out = regress.Run(study, echo=None, only=["mirror", "synth_fpga"]).run()
    assert out["steps"][-1]["status"] == "fail"


def _git_commit(root: Path) -> None:
    import subprocess

    for cmd in (["git", "init", "-q"], ["git", "add", "-A"],
                ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "s"]):
        subprocess.run(cmd, cwd=root, check=True, capture_output=True)


def test_repeated_estimate_is_not_recorded_twice(study, monkeypatch):
    y = {"ok": True, "utilization": {"lut": 5, "ff": 3, "dsp": 0, "carry": 1},
         "tools": {"yosys": "Yosys 0.x"}}
    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: y)
    monkeypatch.setattr(rtl, "vivado_tools", lambda: False)
    (study / ".gitignore").write_text("build/\n")
    regress.Run(study, echo=None, only=["mirror"]).run()  # writes the committed header
    _git_commit(study)
    for _ in range(2):
        out = regress.Run(study, echo=None, only=["mirror", "synth_fpga"]).run()
    assert "not recorded again" in out["steps"][-1]["detail"]
    est = [r for r in results.load(study) if r["tier"] == "est_fpga"]
    assert len(est) == 1
    y["utilization"]["lut"] = 6  # a different number is a new record
    regress.Run(study, echo=None, only=["mirror", "synth_fpga"]).run()
    assert len([r for r in results.load(study) if r["tier"] == "est_fpga"]) == 2


def test_an_estimate_repeated_on_a_later_commit_that_changed_nothing_it_read_is_not_recorded(
        study, monkeypatch):
    """2026-11-27 (a stream study): a timed synthesis re-ran and recorded the yosys
    estimate, identical to the untimed run's one commit earlier (records committed in
    between): the estimate does not depend on the port delays. A repeat on another commit
    is skipped when nothing the earlier record consumed changed; a design change records."""
    import subprocess

    y = {"ok": True, "utilization": {"lut": 5, "ff": 3, "dsp": 0, "carry": 1},
         "tools": {"yosys": "Yosys 0.x"}}
    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: y)
    monkeypatch.setattr(rtl, "vivado_tools", lambda: False)
    (study / ".gitignore").write_text("build/\n")
    regress.Run(study, echo=None, only=["mirror"]).run()
    _git_commit(study)

    def commit(msg: str) -> None:
        for cmd in (["git", "add", "-A"],
                    ["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", msg]):
            subprocess.run(cmd, cwd=study, check=True, capture_output=True)

    regress.Run(study, echo=None, only=["mirror", "synth_fpga"]).run()
    commit("records")  # only the records file moved
    out = regress.Run(study, echo=None, only=["mirror", "synth_fpga"]).run()
    assert "not recorded again" in out["steps"][-1]["detail"]
    assert len([r for r in results.load(study) if r["tier"] == "est_fpga"]) == 1
    rtl_file = next((study / "hw" / "rtl").glob("*.sv"))
    rtl_file.write_text(rtl_file.read_text() + "\n// a design change\nmodule extra; endmodule\n")
    commit("design")
    regress.Run(study, echo=None, only=["mirror", "synth_fpga"]).run()
    assert len([r for r in results.load(study) if r["tier"] == "est_fpga"]) == 2


def test_use_dsp_attribute_is_noted_on_the_estimate(study, monkeypatch):
    (study / "hw" / "rtl" / "unit.sv").write_text(
        '`include "params.svh"\n(* use_dsp = "no" *)\n'
        "module unit (input logic clk, output logic [`W-1:0] q);\n  assign q = '0;\nendmodule\n")
    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: {
        "ok": True, "utilization": {"lut": 5, "ff": 3, "dsp": 1, "carry": 1}})
    monkeypatch.setattr(rtl, "vivado_tools", lambda: False)
    regress.Run(study, echo=None, only=["mirror", "synth_fpga"]).run()
    rec = [r for r in results.load(study) if r["tier"] == "est_fpga"][-1]
    assert "use_dsp attribute, which yosys synth_xilinx ignores" in rec["note"]


# -- C: heartbeat and timeout --------------------------------------------------------------------


def test_watched_run_prints_a_heartbeat_and_kills_at_the_timeout(tmp_path):
    script = ("import time, sys\nprint('  0.00ns INFO cocotb.regression running "
              "test_x.test_hang (1/2)', flush=True)\ntime.sleep(30)\n")
    lines: list[str] = []
    code, log, last = rtl._run_watched([sys.executable, "-c", script], tmp_path, {}, 1.5,
                                       lines.append, "sim x", heartbeat_s=0.4)
    assert code is None and last == "test_x.test_hang (1/2)"
    assert lines and all(ln.startswith("   ... sim x:") for ln in lines)
    assert "running test_x.test_hang (1/2)" in lines[-1]
    code, log, _ = rtl._run_watched([sys.executable, "-c", "print('ok')"], tmp_path, {}, 10,
                                    None, "sim y")
    assert code == 0 and log.strip() == "ok"


def test_timeout_message_names_the_test_and_the_knob(study, monkeypatch, tmp_path):
    monkeypatch.setattr(rtl, "_run_watched",
                        lambda *a, **k: (None, "log\n", "test_unit.test_q (1/1)"))
    r = rtl.run_cocotb(study, "unit", [study / "hw" / "rtl" / "unit.sv"], [], tmp_path, {},
                       timeout=5)
    assert not r["ok"] and "did not finish within 5 s" in r["error"]
    assert "in test test_unit.test_q (1/1)" in r["error"] and "ASP_SIM_TIMEOUT" in r["error"]


# -- D: asp new points at asp next ---------------------------------------------------------------


def test_new_prints_asp_next(tmp_path, capsys):
    # a stand-in template: a host without the site config's `template` (CI) has none
    t = test_flow._template(tmp_path)
    assert cli.main(["new", str(tmp_path / "s"), "--flavor", "rtl", "--no-git",
                     "--template", str(t)]) == 0
    out = capsys.readouterr().out
    assert f"next: cd {tmp_path / 's'} && asp next" in out


# -- E: lint messages ----------------------------------------------------------------------------


FIX = Path(__file__).parent / "fixtures" / "lint" / "good_study"


def _with_waiver(tmp_path: Path, waiver: str) -> Path:
    root = tmp_path / "s"
    shutil.copytree(FIX, root)
    toml = (root / "study.toml").read_text().split("[style]")[0]
    (root / "study.toml").write_text(toml + "[style]\nmax_module_statements = 4\nwaivers = [\n"
                                     + waiver + "\n]\n")
    return root


@needs_verilator
@pytest.mark.parametrize("key", ["rule", "rules"])
def test_waiver_key_rule_or_rules(tmp_path, key):
    root = _with_waiver(tmp_path, f'  {{ file = "hw/rtl/*.sv", {key} = "S10", '
                                  'reason = "fixture" }')
    report = lint.lint_study(root, run_tools=False)
    assert report.ok and report.waivers[0]["rules"] == ["S10"]


@needs_verilator
def test_bad_waiver_message_shows_the_accepted_form(tmp_path):
    root = _with_waiver(tmp_path, '  { file = "hw/rtl/*.sv", reason = "fixture" }')
    msg = next(v.message for v in lint.lint_study(root, run_tools=False).violations
               if v.rule == "WAIVER")
    assert "no `rule`" in msg and 'rule = "S9"' in msg


def test_formatter_hint_names_the_configured_binary(tmp_path, monkeypatch):
    from agentsparse.lint import tools

    fake = tmp_path / "fmt"
    fake.write_text("#!/bin/sh\necho reformatted\n")
    fake.chmod(0o755)
    monkeypatch.setattr(tools, "find", lambda name, binary: str(fake))
    src = tmp_path / "m.sv"
    src.write_text("module m; endmodule\n")
    findings, _, exe = tools.verible_format([src])
    assert exe == str(fake) and f"run {fake} --inplace {src}" in findings[0][2]


@pytest.mark.skipif(tool_path("verilator") is None, reason="verilator not available")
def test_self_feeding_vector_is_s11_as_in_the_simulation_build(tmp_path):
    """cocotb verilates with --public-flat-rw; lint does too, so a prefix chain kept in one
    vector (UNOPTFLAT in the simulation build) is an S11 finding, not a surprise later."""
    path = tmp_path / "ptree.sv"
    path.write_text("""// Module:     ptree
// Function:   Prefix OR kept in one vector.
// Golden:     model/x.py::ptree
// Latency:    combinational
// Interfaces: in [level]: x; out [level]: y
// Parameters: none

module ptree (
    input  logic [1:0] x,
    output logic [1:0] y
);
  logic [1:0] t;
  assign t[0] = x[0];
  assign t[1] = t[0] | x[1];
  assign y = t;
endmodule
""")
    report = lint.lint_files([path])
    assert any(v.rule == "S11" and "UNOPTFLAT" in v.message for v in report.violations), \
        [v.format() for v in report.violations]
