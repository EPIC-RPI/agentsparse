"""Things that could mislead a user into a wrong number (package wrongnum): each test
failed before its fix."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentsparse.asic import records as asic_records
from agentsparse.asic import run as asic_run


@pytest.fixture(autouse=True)
def _no_label_env(monkeypatch):
    monkeypatch.delenv("ASP_ROLE", raising=False)
    monkeypatch.delenv("ASP_VARIANT", raising=False)


def _asic_study(tmp_path: Path, baseline: str = "") -> Path:
    (tmp_path / "study.toml").write_text(
        '[study]\nname = "demo"\ntop = "demo_top"\n' + baseline)
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.py").write_text("PARAMS = {'K': 8, 'N_IN': 64, 'DENSE': 0}\n")
    gen = tmp_path / "hw" / "rtl" / "gen"
    gen.mkdir(parents=True)
    (gen / "params.svh").write_text("`define K 8\n`define N_IN 64\n`define DENSE 0\n")
    (tmp_path / "hw" / "rtl" / "demo_top.sv").write_text("module demo_top; endmodule\n")
    return tmp_path


# ── asp asic --role baseline builds the baseline point ──────────────────────────────────


def test_asic_role_baseline_builds_the_declared_baseline_point(tmp_path):
    root = _asic_study(tmp_path, '\n[baseline]\nparams = {DENSE = 1, K = "@N_IN"}\n'
                                 'variant = "dense"\n')
    d = asic_run.resolve(root, overrides={"K": 16}, role="baseline")
    # built at the baseline point: DENSE = 1 and K = N_IN, in its own header
    assert d.params["DENSE"] == 1 and d.params["K"] == 64
    header = (d.include_dirs[0] / "params.svh").read_text()
    assert "`define DENSE 1" in header and "`define K 64" in header
    # recorded with the candidate point's parameters so vs_baseline pairs the two
    params = asic_run._params(d, 300.0, "tt")
    assert params["DENSE"] == 0 and params["K"] == 16 and params["corner"] == "tt"
    assert d.variant == "dense" and d.role == "baseline"
    rec = asic_records.make(d, tier="synth_asic", metrics={}, tools={}, params=params,
                            estimated=True, note="pre-layout")
    assert "baseline: this unit at DENSE=1" in rec["note"] and "K-64" in rec["note"]


def test_asic_role_baseline_without_declared_point_builds_as_asked(tmp_path):
    root = _asic_study(tmp_path)
    d = asic_run.resolve(root, overrides={"K": 16}, role="baseline")
    assert d.params["K"] == 16 and asic_run._params(d, 300.0, "tt")["K"] == 16


# ── ASAP7 TT liberty areas ───────────────────────────────────────────────────────────────

LEF = """MACRO INVx1_ASAP7_75t_R
  SIZE 0.162 BY 0.27 ;
END INVx1_ASAP7_75t_R
MACRO CKINVDCx10_ASAP7_75t_R
  SIZE 1.296 BY 0.27 ;
END CKINVDCx10_ASAP7_75t_R
MACRO AND2x2_ASAP7_75t_R
  SIZE 0.324 BY 0.27 ;
END AND2x2_ASAP7_75t_R
"""

# the defect as it is in the ORFS TT INVBUF file: INV x16, CKINVDC 0, others right
LIB = """library (x) {
  cell (INVx1_ASAP7_75t_R) {
    area : 0.69984;
    pin (A) { capacitance : 1; }
  }
  cell (CKINVDCx10_ASAP7_75t_R) {
    area : 0;
  }
  cell (AND2x2_ASAP7_75t_R) {
    area : 0.08748;
  }
}
"""


def _fake_platform(tmp_path: Path, lib_text: str):
    from agentsparse.asic import platform

    asap7 = tmp_path / "flow" / "platforms" / "asap7"
    (asap7 / "lef").mkdir(parents=True)
    (asap7 / "lib").mkdir()
    (asap7 / "lef" / "asap7sc7p5t_27_R_1x_201211.lef").write_text(LEF)
    plat = platform.Platform(tmp_path / "flow", "openroad", "yosys", None, None)
    for lib in plat.libs(platform.CORNERS["tt"]):
        lib.write_text(lib_text if "INVBUF" in lib.name else "library (y) {\n}\n")
    return platform, plat


def test_liberty_with_wrong_areas_is_replaced_by_a_corrected_copy(tmp_path):
    platform, plat = _fake_platform(tmp_path, LIB)
    libs, note = platform.corrected_libs(plat, platform.CORNERS["tt"], tmp_path / "fixed")
    fixed = [p for p in libs if "INVBUF" in p.name]
    assert len(fixed) == 1 and fixed[0].parent == tmp_path / "fixed"
    assert fixed[0].name == "asap7sc7p5t_INVBUF_RVT_TT_nldm_201020.lib"  # ORFS keys on it
    text = fixed[0].read_text()
    assert "area : 0.04374;" in text and "area : 0.34992;" in text
    assert "area : 0.08748;" in text and "capacitance : 1;" in text  # rest unchanged
    assert "2 cell area(s) off the LEF footprint (1 zero)" in note
    others = [p for p in libs if "INVBUF" not in p.name]
    assert all(p.parent == plat.asap7 / "lib" for p in others)  # untouched files stay


def test_liberty_with_right_areas_is_used_as_is(tmp_path):
    platform, plat = _fake_platform(tmp_path, LIB.replace("0.69984", "0.04374")
                                    .replace("area : 0;", "area : 0.36557;"))
    libs, note = platform.corrected_libs(plat, platform.CORNERS["tt"], tmp_path / "fixed")
    assert note == "" and libs == plat.libs(platform.CORNERS["tt"])


def test_orfs_command_line_carries_the_corrected_tt_libraries(tmp_path, monkeypatch):
    from agentsparse.asic import design, orfs

    platform, plat = _fake_platform(tmp_path, LIB)
    (plat.orfs_flow / "Makefile").write_text("")
    seen: list[list[str]] = []

    def fake_make(cmd, cwd, out, env, timeout):
        seen.append(cmd)
        return 1

    monkeypatch.setattr(orfs, "_make", fake_make)
    src = tmp_path / "t.sv"
    src.write_text("module t; endmodule\n")
    d = design.explicit([src], "t")
    cfg = orfs.FlowConfig(clk_mhz=300, corner=platform.CORNERS["tt"])
    flow = orfs.run(plat, d, cfg, tmp_path / "wd", stop="synth")
    over = [a for a in seen[0] if a.startswith("TC_LIB_FILES=")]
    assert over and str(tmp_path / "wd" / "lib_corrected" /
                        "asap7sc7p5t_INVBUF_RVT_TT_nldm_201020.lib") in over[0]
    assert any("liberty areas corrected" in n for n in flow.notes)
    cfg_ss = orfs.FlowConfig(clk_mhz=300, corner=platform.CORNERS["ss"])
    for lib in plat.libs(platform.CORNERS["ss"]):
        lib.write_text("library (y) {\n}\n")
    seen.clear()
    orfs.run(plat, d, cfg_ss, tmp_path / "wd_ss", stop="synth")
    assert not [a for a in seen[0] if "_LIB_FILES=" in a]


def test_this_hosts_asap7_tt_invbuf_liberty_is_the_known_defect():
    """On the site's ORFS checkout (skips without one): the TT INVBUF RVT areas are off,
    the SS ones are not."""
    from agentsparse.asic import platform

    plat, why = platform.find()
    if plat is None:
        pytest.skip(why)
    footprint = platform.lef_areas(plat.lefs()[1])
    tt_lib = next(p for p in plat.libs(platform.CORNERS["tt"]) if "INVBUF" in p.name)
    ss_lib = next(p for p in plat.libs(platform.CORNERS["ss"]) if "INVBUF" in p.name)
    bad = platform.liberty_area_errors(tt_lib.read_text(errors="replace"), footprint)
    if not bad:
        pytest.skip("this checkout's TT INVBUF liberty has right areas")
    assert any(c.startswith("CKINVDC") and a == 0 for c, (a, _) in bad.items())
    assert not platform.liberty_area_errors(ss_lib.read_text(errors="replace"), footprint)


# ── records from a modified tree ─────────────────────────────────────────────────────────

GOLDEN_CONFIG = '''PARAMS = {"N": 8, "K": 2}

from agentsparse.flow.params import finalize

finalize(globals())
'''
GOLDEN_TEST = '''from config import PARAMS


def test_point():
    assert PARAMS["K"] <= PARAMS["N"]
'''


def _git(root: Path, *args: str) -> None:
    import subprocess

    subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t",
                    *args], check=True, capture_output=True)


@pytest.fixture
def git_study(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    import os

    from agentsparse.flow import params as flow_params

    root = tmp_path / "tiny"
    (root / "model").mkdir(parents=True)
    (root / "hw" / "rtl").mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "tiny"\nflavor = "rtl"\ntop = "unit"\n')
    (root / "model" / "config.py").write_text(GOLDEN_CONFIG)
    (root / "model" / "test_unit.py").write_text(GOLDEN_TEST)
    for name in ("dossier.md", "audit.md", "design.html"):
        (root / name).write_text("generated\n")
    (root / ".gitignore").write_text("build/\n__pycache__/\n")
    monkeypatch.delenv(flow_params.ENV, raising=False)
    pkg = str(Path(__file__).resolve().parents[1])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [pkg, *([os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else [])]))
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "start")
    return root


def test_regress_on_a_modified_tree_warns(git_study):
    from agentsparse.flow import regress

    (git_study / "model" / "config.py").write_text(GOLDEN_CONFIG + "# edited\n")
    said: list[str] = []
    out = regress.Run(git_study, through="golden", echo=said.append).run()
    assert out["ok"]
    text = "\n".join(said)
    assert "WARNING" in text and "model/config.py" in text and "--no-record" in text
    from agentsparse import results

    assert all(r["source"]["dirty"] for r in results.load(git_study))


def test_regress_on_a_clean_tree_does_not_warn(git_study):
    from agentsparse.flow import regress

    said: list[str] = []
    assert regress.Run(git_study, through="golden", echo=said.append).run()["ok"]
    assert not any("WARNING" in s for s in said)


def test_a_tree_modified_when_the_run_started_marks_its_records_dirty(git_study):
    """Edited at the start, committed before the record is written: the run measured
    the edited files, which no commit held when it started."""
    from agentsparse import results
    from agentsparse.flow import records as flow_records

    (git_study / "model" / "config.py").write_text(GOLDEN_CONFIG + "# edited\n")
    rec = flow_records.Recorder(git_study, {"N": 8})
    _git(git_study, "commit", "-qam", "edit")
    assert results.source(git_study)["dirty"] is False
    row = rec.add(link="function", tier="model", metrics={"passed": (1, "count")}, ok=True)
    assert row["source"]["dirty"] is True


def test_asic_records_carry_the_source_of_the_whole_run(git_study):
    from agentsparse.asic import cli as asic_cli
    from agentsparse.asic import design

    d = design.explicit([git_study / "model" / "config.py"], "unit", root=git_study)
    start = asic_records.source_of(d)
    (git_study / "model" / "config.py").write_text(GOLDEN_CONFIG + "# edited\n")
    rec = asic_records.make(d, tier="synth_asic", metrics={"cells": 3}, tools={}, params={},
                            estimated=True)
    _git(git_study, "commit", "-qam", "edit")  # committed before it is appended
    asic_records.settle([rec], start)
    assert rec["source"]["dirty"] is True and rec["source"]["commit"] == start["commit"]
    warning = asic_records.dirty_warning([rec], d)
    assert warning.startswith("WARNING")
    text = asic_cli.summary({"ok": True, "records": [], "dirty_warning": warning})
    assert "WARNING" in text


def test_regenerated_reports_do_not_mark_records_dirty(git_study):
    """asp dossier / asp doc rewrite committed reports; the next record is still clean."""
    from agentsparse import results

    for name in ("dossier.md", "audit.md", "design.html"):
        (git_study / name).write_text("regenerated\n")
    assert results.source(git_study)["dirty"] is False
    (git_study / "hw" / "rtl" / "dossier.md").parent.mkdir(parents=True, exist_ok=True)
    (git_study / "model" / "config.py").write_text(GOLDEN_CONFIG + "# edited\n")
    assert results.source(git_study)["dirty"] is True


def test_asp_next_does_not_ask_to_commit_regenerated_reports(git_study):
    from agentsparse.guide import advice, state

    (git_study / "dossier.md").write_text("regenerated\n")
    found = advice._evidence(state.read(git_study, lint=False))
    assert not any("Commit your work" in s.title for s in found)
    (git_study / "model" / "config.py").write_text(GOLDEN_CONFIG + "# edited\n")
    found = advice._evidence(state.read(git_study, lint=False))
    assert any("Commit your work (1 changed" in s.title for s in found)


# ── out-of-context FPGA timing is no bound for a unit a shell links ─────────────────────


def _impl_stage(wns: float) -> dict:
    return {"wns_ns": wns, "timed": True, "route_ok": True,
            "utilization": {"lut": 106557, "ff": 3415, "dsp": 0, "bram_tiles": 16.5, "uram": 0,
                            "available": {"lut": 1303680}}}


def _fake_vivado(monkeypatch, wns, seen):
    from agentsparse.flow import rtl
    from agentsparse.hwtools import vivado

    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: {"ok": False, "skipped": True})
    monkeypatch.setattr(rtl, "vivado_tools", lambda: True)

    def fake_run(srcs, top, incdirs, clk_mhz, workdir, **kw):
        seen.append(kw)
        Path(workdir).mkdir(parents=True, exist_ok=True)
        st = _impl_stage(wns)
        return {"ok": True, "synth": st, "impl": st, "part": "xcfake", "clk_mhz": 300.0,
                "timing": vivado.timing_verdict(st), "timing_met": True}

    monkeypatch.setattr(rtl, "vivado_run", fake_run)


def test_ooc_timing_of_a_shell_unit_is_said_to_be_no_bound(git_study, monkeypatch):
    from agentsparse import results
    from agentsparse.flow import regress

    (git_study / "hw" / "rtl" / "unit.sv").write_text("module unit; endmodule\n")
    seen: list = []
    _fake_vivado(monkeypatch, 0.488, seen)  # a wide margin: still no bound
    toml = git_study / "study.toml"
    toml.write_text(toml.read_text() + '\n[harness]\nname = "operator"\n')
    out = regress.Run(git_study, through="route_fpga", only=["mirror", "synth_fpga"],
                      record=True, echo=None).run()
    assert out["ok"], out["steps"]  # met is met: a statement, not a failure
    detail = out["steps"][-1]["detail"]
    assert "is not a bound for this unit linked into the operator shell" in detail
    assert "106,557 LUT (8.2 % of the part)" in detail
    assert "3.8 ns" in detail and "0.35 to 0.47 ns" in detail  # both links, not one margin
    assert "asp synth --impl --shell-io" in detail and "inputs arrive 1.5 ns" in detail
    assert seen[-1]["io"] is None
    recs = [r for r in results.load(git_study) if r["tier"] in ("synth_fpga", "route_fpga")]
    assert recs and all("not a bound" in r["note"] for r in recs if "wns_ns" in r["metrics"])
    out = regress.Run(git_study, through="route_fpga", only=["mirror", "synth_fpga"],
                      record=True, echo=None, shell_io=True).run()
    assert seen[-1]["io"]["input_ns"] == 1.5 and seen[-1]["io"]["output_ns"] == 2.2
    assert "this run applied the shell's I/O timing" in out["steps"][-1]["detail"]
    shell = [r for r in results.load(git_study) if r["tier"] == "route_fpga"
             and r["params"].get("io_delay_ns") == "1.5/2.2"]
    assert shell  # a different cost point from the unconstrained run


def test_ooc_timing_of_a_lone_unit_says_nothing_of_a_shell(git_study, monkeypatch):
    from agentsparse.flow import regress

    (git_study / "hw" / "rtl" / "unit.sv").write_text("module unit; endmodule\n")
    _fake_vivado(monkeypatch, 0.129, [])
    out = regress.Run(git_study, through="route_fpga", only=["mirror", "synth_fpga"],
                      record=False, echo=None).run()
    assert "not a bound" not in out["steps"][-1]["detail"]
    with pytest.raises(regress.FlowError, match="no I/O timing is measured"):
        regress.Run(git_study, through="route_fpga", only=["mirror", "synth_fpga"],
                    record=False, echo=None, shell_io=True)


def test_a_stream_study_times_its_ports_with_stated_delays(git_study, monkeypatch):
    """Found in use (2026-11-27): --shell-io was refused outside the operator harness, and
    plain synthesis timed no port, so a stream unit with unregistered inputs passed at
    +0.952 ns that fell to +0.182 ns with port delays. --io-delay IN,OUT times the ports of
    any study; the record carries the delays (params io_delay_ns, tools io_timing) and says
    so in its note."""
    from agentsparse import results
    from agentsparse.flow import regress

    (git_study / "hw" / "rtl" / "unit.sv").write_text("module unit; endmodule\n")
    toml = git_study / "study.toml"
    toml.write_text(toml.read_text() + '\n[harness]\nname = "stream"\n')
    seen: list = []
    _fake_vivado(monkeypatch, 0.182, seen)
    with pytest.raises(regress.FlowError, match="asp synth --io-delay IN,OUT"):
        regress.Run(git_study, through="synth_fpga", only=["mirror", "synth_fpga"],
                    record=False, echo=None, shell_io=True)
    with pytest.raises(regress.FlowError, match="one or the other"):
        regress.Run(git_study, through="synth_fpga", only=["mirror", "synth_fpga"],
                    record=False, echo=None, shell_io=True, io_delay_ns=(1.0, 1.0))
    out = regress.Run(git_study, through="route_fpga", only=["mirror", "synth_fpga"],
                      record=True, echo=None, io_delay_ns=(1.5, 2.2)).run()
    assert out["ok"], out["steps"]
    assert seen[-1]["io"]["input_ns"] == 1.5 and seen[-1]["io"]["output_ns"] == 2.2
    recs = [r for r in results.load(git_study) if r["tier"] in ("synth_fpga", "route_fpga")]
    assert {r["tier"] for r in recs} == {"synth_fpga", "route_fpga"}
    for r in recs:
        assert r["params"]["io_delay_ns"] == "1.5/2.2"
        assert r["tools"]["io_timing"] == "in 1.5 ns / out 2.2 ns (stated with --io-delay)"
        assert "ports timed: inputs 1.5 ns after the clock edge, outputs 2.2 ns" in r["note"]
        # stated delays are not the shell's measured timing (2026-11-27)
        assert "the shell's I/O timing" not in r["note"]
        if "not a bound" in r["note"]:
            assert "with the stated I/O delays (not measured for this harness)" in r["note"]
    assert "the shell's I/O timing" not in out["steps"][-1]["detail"]


def test_the_study_toml_times_the_ports_and_the_command_line_overrides_it(git_study,
                                                                          monkeypatch):
    """Adopted 2026-11-27 (proposal P2): study.toml [target] io_delay_ns = [IN, OUT] is
    the study's default for timed ports, so a study that must always time them need not
    repeat --io-delay; the records have the shape --io-delay gives (params io_delay_ns,
    tools io_timing naming the key); --io-delay and --shell-io override it."""
    from agentsparse import results
    from agentsparse import study as study_mod
    from agentsparse.flow import regress

    (git_study / "hw" / "rtl" / "unit.sv").write_text("module unit; endmodule\n")
    toml = git_study / "study.toml"
    base = toml.read_text()
    toml.write_text(base + '\n[target]\nio_delay_ns = [1.5, 2.2]\n\n[harness]\nname = '
                    '"operator"\n')
    seen: list = []
    _fake_vivado(monkeypatch, 0.182, seen)
    out = regress.Run(git_study, through="route_fpga", only=["mirror", "synth_fpga"],
                      record=True, echo=None).run()
    assert out["ok"], out["steps"]
    assert seen[-1]["io"]["input_ns"] == 1.5 and seen[-1]["io"]["output_ns"] == 2.2
    recs = [r for r in results.load(git_study) if r["tier"] in ("synth_fpga", "route_fpga")]
    assert {r["tier"] for r in recs} == {"synth_fpga", "route_fpga"}
    for r in recs:
        assert r["params"]["io_delay_ns"] == "1.5/2.2"
        assert r["tools"]["io_timing"] == ("in 1.5 ns / out 2.2 ns (study.toml [target] "
                                           "io_delay_ns)")
    # the command line wins: --io-delay, and --shell-io (the operator shell's delays)
    regress.Run(git_study, through="synth_fpga", only=["mirror", "synth_fpga"],
                record=False, echo=None, io_delay_ns=(0.5, 0.7)).run()
    assert seen[-1]["io"]["input_ns"] == 0.5 and seen[-1]["io"]["output_ns"] == 0.7
    run = regress.Run(git_study, through="synth_fpga", only=["mirror", "synth_fpga"],
                      record=False, echo=None, shell_io=True)
    assert run.io["source"] != "study.toml [target] io_delay_ns"
    # neither given: untimed, as before
    toml.write_text(base)
    assert regress.Run(git_study, through="synth_fpga", only=["mirror", "synth_fpga"],
                       record=False, echo=None).io is None
    for bad in ("[1.5]", "[-1, 2]", '"1.5,2.2"', "[true, 1]", "[nan, 1.0]", "[1.0, inf]",
                "[-inf, 1.0]"):  # review of 2026-11-27: nan and inf passed
        toml.write_text(base + f"\n[target]\nio_delay_ns = {bad}\n")
        with pytest.raises(study_mod.StudyError, match=r"io_delay_ns must be \[IN, OUT\]"):
            study_mod.load(git_study)


def test_a_synthesis_record_with_untimed_ports_says_so(git_study, monkeypatch):
    from agentsparse import results
    from agentsparse.flow import regress, rtl

    (git_study / "hw" / "rtl" / "unit.sv").write_text("module unit; endmodule\n")
    _fake_vivado(monkeypatch, 0.952, [])
    out = regress.Run(git_study, through="route_fpga", only=["mirror", "synth_fpga"],
                      record=True, echo=None).run()
    assert rtl.UNTIMED_PORTS in out["steps"][-1]["detail"]
    recs = [r for r in results.load(git_study) if r["tier"] in ("synth_fpga", "route_fpga")]
    assert recs and all(r["tools"]["io_timing"] == "untimed" and "ports untimed" in r["note"]
                        and "io_delay_ns" not in r["params"] for r in recs)


def test_the_io_delay_option_reads_in_and_out_ns():
    from agentsparse.flow import rtl

    assert rtl.parse_io_delay("1.5,2.2") == (1.5, 2.2)
    assert rtl.parse_io_delay(" 0 , 3 ") == (0.0, 3.0)
    for bad in ("1.5", "a,b", "-1,2", "1,2,3", "nan,1", "1,inf"):
        with pytest.raises(ValueError, match="--io-delay"):
            rtl.parse_io_delay(bad)


def test_io_constraints_time_every_port_but_the_clock(tmp_path):
    from agentsparse.hwtools import vivado

    xdc = vivado.io_constraints("clk", 1.5, 2.2)
    assert "set_input_delay -clock clk 1.5 [get_ports -filter {DIRECTION == IN && NAME != clk}]" \
        in xdc and "set_output_delay -clock clk 2.2" in xdc
    assert "io.xdc" in vivado.TCL.read_text()


# ── --no-record checks what the recording run would refuse ───────────────────────────────


def test_no_record_still_checks_metric_units(git_study):
    from agentsparse import results
    from agentsparse.flow import records as flow_records

    rec = flow_records.Recorder(git_study, {"N": 8}, enabled=False)
    with pytest.raises(results.RecordError, match="error_rate"):
        rec.add(link="function", tier="sim_rtl", metrics={"error_rate": 0.93}, ok=True)
    assert rec.add(link="function", tier="sim_rtl", ok=True,
                   metrics={"error_rate": (0.93, "fraction")}) is None
    assert not results.load(git_study) and not rec.written
    bare = flow_records.Recorder(None, {"N": 8}, enabled=False)  # no study at all
    with pytest.raises(results.RecordError, match="error_rate"):
        bare.add(link="function", tier="sim_rtl", metrics={"error_rate": 0.93}, ok=True)


# ── dossier: the evidence plan's baseline clause is not the question's point ─────────────


def test_plan_where_ignores_the_baseline_clause():
    from agentsparse.dossier import docs

    names = {"K", "SATURATE", "N"}
    entry = ("cost at `synth_fpga`, metrics `lut`, at K = 4; baseline: SATURATE = 0, "
             "N = 64; expected: K = 4 halves the LUTs")
    assert docs.plan_where(entry, names) == {"K": [4]}
    assert docs.plan_where("function at `sim_rtl` (baseline: SATURATE = 0) at K = 8",
                           names) == {"K": [8]}
    # a baseline clause at the end of the entry
    assert docs.plan_where("cost at K = 2, 4; baseline: K = 16", names) == {"K": [2, 4]}
    # words that merely contain "baseline" do not open a clause
    assert docs.plan_where("non-baseline point N = 64", names) == {"N": [64]}


# ── dossier: tier fidelity per memory preset ─────────────────────────────────────────────


def test_dossier_fidelity_keeps_memory_presets_apart(tmp_path, monkeypatch):
    from agentsparse import dossier, results
    from agentsparse.dossier.doc import Table

    monkeypatch.chdir(tmp_path)
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\n')
    (root / "brief.md").write_text("# s\n\n## Unit\nA unit.\n\n## Questions\n"
                                   "1. Port efficiency.\n")
    (root / "contract.md").write_text("# C\n\nStatus: **approved** (2026-11-20).\n\n"
                                      "## 8. Evidence plan\n- Q1: behaviour at `fpga` "
                                      "(`port_efficiency`)\n")
    for tier, params, v in (("sim_rtl", {"n": 1, "memory": "hbm_u280"}, 0.4),
                            ("sim_rtl", {"n": 1, "memory": "hbm_u280_banks2"}, 0.3),
                            ("fpga", {"n": 1}, 0.25)):
        results.append(root, results.record(
            root, link="behaviour", tier=tier, params=params, tools={"verilator": "5"},
            metrics={"port_efficiency": (v, "fraction")}))
    doc = dossier.build(root, lint=False).audit
    fid = next(b for b in doc.blocks if isinstance(b, Table) and "cheaper tier" in b.header)
    assert "memory" in fid.header
    col = fid.header.index("memory")
    rows = {r[col]: r for r in fid.rows if r[0] == "port_efficiency"}
    assert set(rows) == {"`hbm_u280`", "`hbm_u280_banks2`"}
    geo = fid.header.index("cheaper ÷ better (geomean)")
    assert rows["`hbm_u280`"][geo] == "×1.6" and rows["`hbm_u280_banks2`"][geo] == "×1.2"


# ── asp mutate at an overridden point sees the committed gen/ headers ────────────────────


def test_mutate_at_an_override_point_keeps_the_committed_gen_dir(git_study, monkeypatch):
    from agentsparse.flow import params as flow_params
    from agentsparse.flow import rtl
    from agentsparse.verify import mutate

    root = git_study
    (root / "hw" / "rtl" / "unit.sv").write_text(
        "module unit (input logic clk, input logic a, output logic y);\n"
        "  always_ff @(posedge clk) y <= a & 1'b1;\nendmodule\n")
    gen = root / "hw" / "rtl" / "gen"
    gen.mkdir(parents=True, exist_ok=True)
    (gen / "mp_params.svh").write_text("`define MP_W 8\n")  # a harness header
    (root / "tb" / "unit").mkdir(parents=True)
    (root / "tb" / "unit" / "test_unit.py").write_text("def test_x():\n    pass\n")
    flow_params.write_header(gen / "params.svh", flow_params.render(
        "rtl", flow_params.effective(root, {}), point="default"))
    seen: list[list[Path]] = []

    def fake_cocotb(root_, mod, srcs, incdirs, work, values, **kw):
        seen.append([Path(p) for p in incdirs])
        return {"ok": True}

    monkeypatch.setattr(rtl, "sim_tools", lambda: {"ok": True})
    monkeypatch.setattr(rtl, "run_cocotb", fake_cocotb)
    monkeypatch.setattr(mutate, "equivalent", lambda *a, **k: None)
    out = mutate.run(root, overrides={"K": 4}, max_mutants=2, jobs=1, record=False,
                     echo=None)
    assert seen, out
    for incdirs in seen:
        assert incdirs[0] == root / "build" / "K-4" / "gen"
        assert gen in incdirs  # mp_params.svh stays visible, as under asp regress --set


def test_mutate_runs_the_benches_that_can_see_a_mutant_and_says_each_one(git_study,
                                                                         monkeypatch):
    """Found 2026-11-27: every mutant ran every bench (about ten minutes for
    twelve mutants of one module), and nothing was printed until the end. A mutant of
    leaf.sv runs the benches of leaf and of the modules that instantiate it; a line is
    printed per finished mutant; --all-benches runs them all."""
    from agentsparse.flow import params as flow_params
    from agentsparse.flow import rtl
    from agentsparse.verify import mutate

    root = git_study
    rtl_dir = root / "hw" / "rtl"
    (rtl_dir / "leaf.sv").write_text(
        "module leaf (input logic a, output logic y);\n  assign y = a & 1'b1;\nendmodule\n")
    (rtl_dir / "side.sv").write_text(
        "module side (input logic a, output logic y);\n  assign y = ~a;\nendmodule\n")
    (rtl_dir / "unit.sv").write_text(
        "module unit (input logic a, output logic y, output logic z);\n"
        "  leaf u_leaf (.a(a), .y(y));\n  side u_side (.a(a), .y(z));\nendmodule\n")
    gen = rtl_dir / "gen"
    gen.mkdir(parents=True, exist_ok=True)
    flow_params.write_header(gen / "params.svh", flow_params.render(
        "rtl", flow_params.effective(root, {}), point="default"))
    for m in ("leaf", "side", "unit"):
        (root / "tb" / m).mkdir(parents=True)
        (root / "tb" / m / f"test_{m}.py").write_text("def test_x():\n    pass\n")
    runs: list[tuple[str, str]] = []

    def fake_cocotb(root_, mod, srcs, incdirs, work, values, **kw):
        runs.append((Path(work).name, mod))
        return {"ok": True}

    monkeypatch.setattr(rtl, "sim_tools", lambda: {"ok": True})
    monkeypatch.setattr(rtl, "run_cocotb", fake_cocotb)
    monkeypatch.setattr(mutate, "equivalent", lambda *a, **k: None)
    lines: list[str] = []
    out = mutate.run(root, module="leaf", max_mutants=2, jobs=1, record=False,
                     echo=lines.append)
    per_mutant = {}
    for work, mod in runs:
        if work != "baseline":
            per_mutant.setdefault(work, []).append(mod)
    assert per_mutant and all(mods == ["leaf", "unit"] for mods in per_mutant.values()), runs
    assert sum(1 for ln in lines if ln.startswith(("  [1/", "  [2/"))) == len(per_mutant)
    assert out.get("population") == 2, out
    runs.clear()
    mutate.run(root, module="leaf", max_mutants=1, jobs=1, record=False, echo=None,
               all_benches=True)
    assert sorted(mod for work, mod in runs if work != "baseline") == ["leaf", "side", "unit"]


def _mutate_study(root: Path, unit_body: str) -> None:
    from agentsparse.flow import params as flow_params

    rtl_dir = root / "hw" / "rtl"
    (rtl_dir / "leaf.sv").write_text(
        "module leaf (input logic a, output logic y);\n  assign y = a & 1'b1;\nendmodule\n")
    (rtl_dir / "unit.sv").write_text(unit_body)
    gen = rtl_dir / "gen"
    gen.mkdir(parents=True, exist_ok=True)
    flow_params.write_header(gen / "params.svh", flow_params.render(
        "rtl", flow_params.effective(root, {}), point="default"))


def test_an_instance_array_is_an_instance_and_an_unread_mention_runs_every_bench(tmp_path):
    """``leaf u_l [3:0] (...)`` was not read as an instance, so a mutant
    of leaf skipped the benches of the modules holding the array, and could read survived.
    A mention the scanner cannot read as an instance (a macro) makes every bench run."""
    from agentsparse.flow import regress
    from agentsparse.verify import mutate

    rtl_dir = tmp_path / "rtl"
    rtl_dir.mkdir()
    (rtl_dir / "leaf.sv").write_text("module leaf (input logic a, output logic y); endmodule\n")
    (rtl_dir / "arr.sv").write_text(
        "module arr (input logic [3:0] a, output logic [3:0] y);\n"
        "  leaf u_l [3:0] (.a(a), .y(y));\nendmodule\n")
    (rtl_dir / "two.sv").write_text(
        "module two (input logic [3:0] a, output logic [3:0] y);\n"
        "  arr u_a [1:0][0:0] (.a(a), .y(y));\nendmodule\n")
    (rtl_dir / "side.sv").write_text("module side (input logic a, output logic y); endmodule\n")
    assert [p.stem for p in regress.module_closure(rtl_dir, "two")] == ["leaf", "arr", "two"]
    assert mutate.instantiators(rtl_dir, "leaf") == {"leaf", "arr", "two"}
    assert mutate.instantiators(rtl_dir, "pkg") is None  # no module file: unknown
    (rtl_dir / "mac.sv").write_text("module mac; `MAKE(leaf, u0) endmodule\n")
    assert mutate.instantiators(rtl_dir, "leaf") is None  # a macro names it: every bench


def test_an_instance_in_an_included_file_or_a_bind_runs_every_bench(tmp_path):
    """An instance in an `include`d header was not seen (and no unknown
    returned), and a ``bind`` instantiates into another module than its file: both make
    every bench run. A header of defines only keeps the narrowed set."""
    from agentsparse.verify import mutate

    hw = tmp_path / "hw"
    rtl_dir = hw / "rtl"
    (rtl_dir / "gen").mkdir(parents=True)
    (rtl_dir / "gen" / "params.svh").write_text("`ifndef P\n`define P\n`define W 8\n`endif\n")
    (rtl_dir / "leaf.sv").write_text("module leaf (input logic a, output logic y); endmodule\n")
    (rtl_dir / "top.sv").write_text('`include "params.svh"\nmodule top (input logic a, '
                                    "output logic y);\n  leaf u (.a(a), .y(y));\nendmodule\n")
    assert mutate.instantiators(rtl_dir, "leaf") == {"leaf", "top"}
    (rtl_dir / "inst.svh").write_text("leaf u_inc (.a(a), .y(y));\n")
    (rtl_dir / "incl.sv").write_text('module incl (input logic a, output logic y);\n'
                                     '  `include "inst.svh"\nendmodule\n')
    assert mutate.instantiators(rtl_dir, "leaf") is None
    (rtl_dir / "incl.sv").unlink()
    (hw / "fv").mkdir()
    (hw / "fv" / "binds.sv").write_text("bind top leaf u_b (.a(a), .y());\n")
    assert mutate.instantiators(rtl_dir, "leaf") is None


def test_a_refused_report_fold_reads_as_a_bench_error_not_a_kill(git_study, monkeypatch):
    """A mutant whose bench report() calls cannot be folded was counted
    killed (``tb/<m>: failed``); it is invalid, a bench error. The record names the
    benches each mutated file's mutants ran, and mutants.json lists them per mutant."""
    import json

    from agentsparse.flow import rtl
    from agentsparse.verify import mutate

    root = git_study
    _mutate_study(root, "module unit (input logic [1:0] a, output logic [1:0] y);\n"
                        "  leaf u_l [1:0] (.a(a), .y(y));\nendmodule\n")
    for m in ("leaf", "unit"):
        (root / "tb" / m).mkdir(parents=True)
        (root / "tb" / m / f"test_{m}.py").write_text("def test_x():\n    pass\n")

    def fake_cocotb(root_, mod, srcs, incdirs, work, values, **kw):
        if Path(work).name == "baseline":
            return {"ok": True}
        return {"ok": False, "report_error": True, "throughput": {},
                "error": f"tb/{mod}: report() call(s) 1 of 2 give cycles or elems ..."}

    monkeypatch.setattr(rtl, "sim_tools", lambda: {"ok": True})
    monkeypatch.setattr(rtl, "run_cocotb", fake_cocotb)
    monkeypatch.setattr(mutate, "equivalent", lambda *a, **k: None)
    out = mutate.run(root, module="leaf", max_mutants=2, jobs=1, record=True, echo=None)
    assert out["counts"]["killed"] == 0 and out["counts"]["invalid"] == out["run"] > 0
    assert all("a bench error" in m["detail"] for m in out["mutants"])
    assert all(m["benches"] == ["leaf", "unit"] for m in out["mutants"])  # the array's too
    from agentsparse import results

    (rec,) = [r for r in results.load(root) if "mutants_total" in r["metrics"]]
    assert "benches per mutated file: hw/rtl/leaf.sv: leaf,unit" in rec["note"]
    assert rec["params"]["mutated"] == "leaf"  # the module is part of the point
    listed = json.loads((Path(rec["artifacts"][0].replace("build/", str(
        root / "build") + "/", 1)) / "mutants.json").read_text())
    assert [m["benches"] for m in listed] == [["leaf", "unit"]] * len(listed)
    import hashlib  # the run's own list, bound to the record by its digest

    own = (Path(rec["artifacts"][0].replace("build/", str(root / "build") + "/", 1))
           / "mutants.json").read_bytes()
    assert hashlib.sha256(own).hexdigest() == rec["tools"]["mutants_sha256"]
    assert "/runs/" in rec["artifacts"][0]


# ── asp check: the formatter and the contracts ───────────────────────────────────────────


def test_check_reports_the_formatter_and_the_contracts_dir(monkeypatch):
    from agentsparse.flow import check
    from agentsparse.lint import tools as lint_tools

    monkeypatch.setattr(lint_tools, "verible_status", lambda: {
        "ok": False, "path": "/x/verible-verilog-format", "version": "v0.0-1",
        "message": "S11: verible-verilog-format v0.0-1 at /x is older than the minimum"})
    monkeypatch.setattr(check, "commands", lambda: {})
    report = check.run()
    assert report["formatter"]["ok"] is False
    contracts = Path(report["contracts_dir"])
    assert (contracts / "results.md").is_file() and (contracts / "study.md").is_file()
    text = check.render(report)
    assert "older than the minimum" in text and f"contracts: {contracts}" in text


# ── the guided tour: linked from the dossier, suggested at wrap-up ───────────────────────


def _tour_study(tmp_path: Path) -> Path:
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "u"\n')
    (root / "brief.md").write_text("# s\n\n## Unit\nA unit.\n\n## Questions\n1. Area.\n")
    (root / "contract.md").write_text("# C\n\nStatus: **approved** (2026-11-20).\n\n"
                                      "## 8. Evidence plan\n- Q1: cost at `synth_fpga` "
                                      "(`lut`)\n")
    return root


def test_dossier_header_links_the_design_tour(tmp_path, monkeypatch):
    from agentsparse import dossier

    monkeypatch.chdir(tmp_path)
    root = _tour_study(tmp_path)
    assert "design.html" not in dossier.markdown(dossier.build(root, lint=False).brief)
    (root / "tour.toml").write_text('[tour]\ntitle = "t"\n')
    text = dossier.markdown(dossier.build(root, lint=False).brief)
    assert "](design.html#tour)" in text and "asp doc" in text  # not written yet
    (root / "design.html").write_text("<html></html>")
    text = dossier.markdown(dossier.build(root, lint=False).brief)
    assert "](design.html#tour)" in text and "asp doc` first" not in text


def test_asp_next_suggests_a_tour_at_wrap_up(tmp_path):
    from agentsparse.guide import advice, state

    root = _tour_study(tmp_path)
    (root / "hw" / "rtl").mkdir(parents=True)
    (root / "hw" / "rtl" / "u.sv").write_text("module u; endmodule\n")
    st = state.read(root, lint=False)
    assert any("tour.toml" in s.title for s in advice._closing(st))
    (root / "tour.toml").write_text('[tour]\ntitle = "t"\n')
    st = state.read(root, lint=False)
    assert not any("tour.toml" in s.title for s in advice._closing(st))


# ── a stage whose vendor tool is absent never says pass ──────────────────────────────────


def test_synth_without_vivado_is_estimated_not_passed(git_study, monkeypatch):
    from agentsparse.flow import regress, rtl

    (git_study / "hw" / "rtl" / "unit.sv").write_text("module unit; endmodule\n")
    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: {
        "ok": True, "utilization": {"lut": 5, "ff": 3, "dsp": 0, "carry": 1}})
    monkeypatch.setattr(rtl, "vivado_tools", lambda: False)
    lines: list[str] = []
    out = regress.Run(git_study, record=False, echo=lines.append,
                      only=["mirror", "synth_fpga"]).run()
    step = out["steps"][-1]
    assert step["status"] == "estimated" and "no timing verdict" in step["detail"]
    assert out["ok"]  # nothing failed ...
    assert "ESTIMATED" in "\n".join(lines)
    # ... but the run does not read as a full pass
    assert "synth_fpga ESTIMATED" in lines[-1] and "REGRESS PASSED (" not in lines[-1]


def test_hls_sim_without_vitis_is_partial_not_passed(git_study, monkeypatch):
    from agentsparse.flow import hls, regress

    run = regress.Run(git_study, record=False, echo=None)
    run.rec = run._recorder()
    monkeypatch.setattr(hls, "gen_vectors", lambda *a: {"ok": True, "cases": 3})
    monkeypatch.setattr(hls, "portable", lambda *a: {"ok": True, "cases": 3, "tools": {}})
    monkeypatch.setattr(hls, "vitis", lambda *a, **k: {"skipped": True})
    step = regress.Step("sim_c")
    run.step_sim_c(step)
    assert step.status == "partial" and "Vitis HLS SKIPPED" in step.detail


# ── dossier trade-off: unlike baselines and mixed points are said ────────────────────────

TO_BRIEF = """# s

## Unit
A unit.

## Questions
1. Perplexity against K.
2. LUT against K.
3. Speed-up against K.
"""
TO_CONTRACT = """# Contract

Status: **approved** (2026-11-20).

## 8. Evidence plan
- Q1: accuracy at `eval` (`ppl`) at K = 2, 4.
- Q2: cost at `route_fpga` (`lut`) at K = 2, 4.
- Q3: projection at `projection` (`speedup`) at K = 2, 4.
"""


def _to_study(tmp_path: Path) -> Path:
    from agentsparse import results

    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "unit"\n'
                                     '[target]\nclk_mhz = 300\n')
    (root / "brief.md").write_text(TO_BRIEF)
    (root / "contract.md").write_text(TO_CONTRACT)

    def add(**kw):
        kw.setdefault("tools", {"t": "1"})
        rec = results.record(root, **kw)
        results.append(root, rec)
        return rec

    for k, ppl in ((2, 10.1), (4, 10.4)):
        add(link="accuracy", tier="eval", metrics={"ppl": ppl}, workload="wikitext",
            params={"K": k, "N_OUT": 2048}, variant="approx", tools={"lm_eval": "0.4"})
        # K = 4's baseline ran under another tool version
        add(link="accuracy", tier="eval", metrics={"ppl": 10.0}, role="baseline",
            workload="wikitext", params={"K": k, "N_OUT": 2048}, variant="exact",
            tools={"lm_eval": "0.4" if k == 2 else "0.3"})
    for k, lut in ((2, 120), (4, 90)):
        add(link="cost", tier="route_fpga", metrics={"lut": lut},
            params={"K": k, "N_OUT": 16, "clk_mhz": 300}, variant="approx",
            tools={"vivado": "2023.2"})
        add(link="cost", tier="route_fpga", metrics={"lut": 100}, role="baseline",
            params={"K": k, "N_OUT": 16, "clk_mhz": 300}, variant="exact",
            tools={"vivado": "2023.2"})
    for k, (nom, lo, hi) in ((2, (1.3, 1.1, 1.5)), (4, (1.2, 1.2, 1.2))):
        metrics = {"speedup": (nom, "x")}
        if lo != hi:
            metrics.update(speedup_low=(lo, "x"), speedup_high=(hi, "x"))
        add(link="projection", tier="projection", metrics=metrics,
            params={"K": k, "N_OUT": 16}, variant="approx",
            tools={"projection": "request_pricing"})
    return root


def test_tradeoff_marks_a_ratio_over_an_unlike_baseline(tmp_path, monkeypatch):
    from agentsparse import dossier
    from agentsparse.dossier.report import Builder

    monkeypatch.chdir(tmp_path)
    root = _to_study(tmp_path)
    b = Builder(root, lint=False)
    b.build()
    t = b.tradeoff
    ppl = [c.metric for c in t.columns].index("ppl")
    lut = [c.metric for c in t.columns].index("lut")
    rows = [r.label for r in t.rows]
    k2, k4 = rows.index("K = 2"), rows.index("K = 4")
    assert "unlike" not in t.cell(k2, ppl).marks and "unlike" not in t.cell(k2, lut).marks
    assert "unlike" in t.cell(k4, ppl).marks
    brief = dossier.markdown(dossier.build(root, lint=False).brief)
    assert "lm_eval 0.4 against 0.3" in brief  # why, under the table
    # one row mixes points: perplexity at N_OUT = 2048, cost at N_OUT = 16
    assert ("its columns were measured at different points (N_OUT = 2048 in Perplexity; "
            "16 in LUT, Unit speedup, projected)") in brief


def test_tradeoff_projection_without_a_band_says_so(tmp_path, monkeypatch):
    from agentsparse.dossier.report import Builder

    monkeypatch.chdir(tmp_path)
    root = _to_study(tmp_path)
    b = Builder(root, lint=False)
    b.build()
    t = b.tradeoff
    sp = [c.metric for c in t.columns].index("speedup")
    rows = [r.label for r in t.rows]
    banded = t.cell(rows.index("K = 2"), sp)
    point = t.cell(rows.index("K = 4"), sp)
    assert banded.band and "point" not in banded.marks
    assert not point.band and "point" in point.marks
