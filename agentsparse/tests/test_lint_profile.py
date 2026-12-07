"""`asp lint --files` on generated Verilog: a `.v` file was skipped unseen (0
modules, ok: a false pass) while the same text as `.sv` gave thousands of findings; and the
foreign profile (`--profile foreign`): parse, interface and protocol rules only, for
generated or third-party RTL. Fixtures of our own under tests/fixtures/lint/foreign/generated
and tests/fixtures/lint/bad_P1, written in the style a generator emits."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from agentsparse import cli, lint
from agentsparse.hwtools.site import tool_path
from agentsparse.lint import cone, core

FIX = Path(__file__).parent / "fixtures" / "lint"
GEN = FIX / "foreign" / "generated"
needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not installed")
needs_yosys = pytest.mark.skipif(tool_path("yosys") is None, reason="yosys not installed")


@needs_verilator
def test_a_verilog_file_is_linted_not_skipped():
    """The false pass: 0 modules and ok for a `.v` file; now it is read as the `.sv` is."""
    rep = lint.lint_files([GEN / "gen_reg_slice.v"], run_tools=False)
    assert rep.modules == 1
    assert not rep.ok and {"S3", "S8"} <= {v.rule for v in rep.unwaived}


@needs_verilator
def test_a_verilog_file_in_a_directory_is_linted(tmp_path):
    shutil.copy(GEN / "gen_reg_slice.v", tmp_path / "gen_reg_slice.v")
    rep = lint.lint_files([tmp_path], run_tools=False)
    assert rep.modules == 1 and not rep.ok


def test_a_file_lint_does_not_read_is_refused(tmp_path, capsys):
    (tmp_path / "notes.txt").write_text("not RTL\n")
    with pytest.raises(core.LintInputError, match="not a file lint reads"):
        lint.lint_files([tmp_path / "notes.txt"])
    assert cli.main(["lint", "--files", str(tmp_path / "notes.txt")]) == 2
    assert "not a file lint reads" in capsys.readouterr().err


def test_nothing_to_lint_is_refused_not_passed(tmp_path, capsys):
    (tmp_path / "only.svh").write_text("`define X 1\n")
    with pytest.raises(core.LintInputError, match="nothing to lint"):
        lint.lint_files([tmp_path])
    assert cli.main(["lint", "--files", str(tmp_path)]) == 2
    assert "nothing to lint" in capsys.readouterr().err


@needs_verilator
def test_a_header_given_alone_is_a_note_with_its_includer(tmp_path):
    (tmp_path / "w.svh").write_text("`define W 8\n")
    shutil.copy(GEN / "gen_reg_slice.v", tmp_path / "gen_reg_slice.v")
    rep = lint.lint_files([tmp_path / "w.svh", tmp_path / "gen_reg_slice.v"], run_tools=False)
    assert rep.modules == 1
    assert any("w.svh: a header" in n for n in rep.notes)


def test_profile_needs_files_mode(capsys):
    assert cli.main(["lint", "--profile", "foreign"]) == 2
    assert "--profile needs --files" in capsys.readouterr().err


def test_unknown_profile_is_refused():
    with pytest.raises(core.LintInputError, match="unknown lint profile"):
        lint.lint_files([GEN], profile="lenient")


@needs_verilator
def test_the_report_says_which_profile_ran():
    rep = lint.lint_files([GEN / "gen_reg_slice.v"], run_tools=False, profile="foreign")
    d = rep.to_dict()
    assert d["profile"] == "foreign" and d["rules"] == ["P1", "S6", "S13", "S14", "S15"]
    assert rep.summary().startswith("lint (profile foreign: P1 S6 S13 S14 S15): 1 modules")
    house = lint.lint_files([GEN / "gen_reg_slice.v"], run_tools=False).to_dict()
    assert house["profile"] == "house" and house["rules"] == []


@needs_verilator
def test_foreign_profile_has_no_style_rules():
    """The house profile reports the generator's style (reg, always @, literals); the
    foreign profile none of it, and with --no-tools the yosys rules are a gap, not a pass."""
    rep = lint.lint_files([GEN / "gen_reg_slice.v"], run_tools=False, profile="foreign")
    assert rep.violations == [], [v.format() for v in rep.violations]
    assert any("S6, S13, S14 and S15 not checked" in g for g in rep.gaps)


@needs_verilator
@needs_yosys
def test_foreign_profile_finds_the_protocol_faults():
    rep = lint.lint_files([GEN], profile="foreign")
    found = {(Path(v.file).name, v.rule) for v in rep.unwaived}
    # upper-case AXI ports are a stream: ARVALID follows ARREADY combinationally
    assert ("gen_axi_read.v", "S6") in found
    # the second module of a file is checked too: its valid register has no reset
    stage = [v for v in rep.unwaived if v.file.endswith("gen_two_mods.v") and v.rule == "S14"]
    assert any("m_valid" in v.message for v in stage), [v.format() for v in stage]
    # a reset named ap_rst_n (active low) is a reset to the foreign profile: no S14 there
    assert not [v for v in rep.unwaived if v.file.endswith("gen_reg_slice.v")]
    assert {v.rule for v in rep.unwaived} <= set(core.FOREIGN_RULES)
    assert rep.gaps == [] and rep.modules == 4


@needs_verilator
def test_p1_reports_a_file_verilator_cannot_elaborate(capsys):
    rep = lint.lint_files([FIX / "bad_P1"], profile="foreign", run_tools=False)
    assert [(v.rule, v.line) for v in rep.unwaived] == [("P1", 8)]
    assert "missing_vendor_cell" in rep.unwaived[0].message
    assert cli.main(["lint", "--files", str(FIX / "bad_P1"), "--profile", "foreign",
                     "--no-tools", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["profile"] == "foreign"


def test_foreign_reset_names():
    ports = {"ap_rst_n": "input", "ap_rst": "input", "s_axi_aresetn": "input",
             "ARESETN": "input", "reset": "input", "rst_ni": "input", "first": "input",
             "m_burst": "input", "rst_out": "output"}
    assert cone.foreign_resets(ports) == {"ap_rst_n": 0, "ap_rst": 1, "s_axi_aresetn": 0,
                                          "ARESETN": 0, "reset": 1, "rst_ni": 0}


def test_upper_case_axi_ports_pair_as_a_stream():
    from agentsparse.lint.headers import Header

    ports = {"m_axi_gmem_ARVALID": "output", "m_axi_gmem_ARREADY": "input",
             "m_axi_gmem_RVALID": "input", "m_axi_gmem_RREADY": "output"}
    driven = cone.streams_of(Header(), ports)
    assert [(s.valid, s.ready) for s in driven] == [("m_axi_gmem_ARVALID", "m_axi_gmem_ARREADY")]
    both = cone.streams_of(Header(), ports, driven_only=False)
    assert len(both) == 2


# ── what the foreign profile reported on a TAPA kernel's own cells ──
# Fixtures of our own (tests/fixtures/lint/foreign/fx/), in the shapes the X4 lint met:
# a relay station without reset (28 S14), an HLS loop pipeline's m_axi_* ports that meet
# the tool's adapter (1 S6), vendor IP not among the files (P1 per file).

FX = FIX / "foreign" / "fx"


def _by_file(rep) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for v in rep.unwaived:
        out.setdefault(Path(v.file).name, set()).add(v.rule)
    return out


@needs_verilator
@needs_yosys
def test_s14_exempts_a_register_with_no_feedback_path():
    rep = lint.lint_files([FX / "relay"], profile="foreign")
    got = _by_file(rep)
    assert "fx_rs_stage.v" not in got and "fx_rs_chain.v" not in got  # relay stations
    # an enable (the value is held), a loop, a feed from a reset-less counter: reported
    assert got == {"fx_rs_hold.v": {"S14"}, "fx_rs_loop.v": {"S14"}, "fx_rs_fed.v": {"S14"}}
    (note,) = [n for n in rep.notes if n.startswith("S14 (foreign profile)")]
    assert "fx_rs_chain.out_valid -> out_valid (2 cycles)" in note
    assert "fx_rs_stage.out_valid -> out_valid (1 cycle)" in note
    assert rep.gaps == []


@needs_verilator
@needs_yosys
def test_the_house_profile_still_wants_the_relay_station_reset(tmp_path):
    shutil.copy(FX / "relay" / "fx_rs_stage.v", tmp_path / "fx_rs_stage.v")
    rep = lint.lint_files([tmp_path], profile="house")
    assert any(v.rule == "S14" and "out_valid" in v.message for v in rep.violations)


@needs_verilator
@needs_yosys
def test_s6_does_not_pair_an_hls_pipelines_internal_handshake():
    rep = lint.lint_files([FX / "hls"], profile="foreign")
    assert not [v for v in rep.unwaived if v.rule == "S6"], [v.format() for v in rep.unwaived]
    (note,) = [n for n in rep.notes if n.startswith("S6 (foreign profile)")]
    assert "fx_fn_loop_pipe's m_axi_gmem_* handshakes" in note and "parent fx_fn" in note
    assert rep.gaps == []


@needs_verilator
@needs_yosys
def test_s6_still_reports_the_same_pipeline_wired_to_the_bus():
    rep = lint.lint_files([FX / "hls_bare"], profile="foreign")
    assert _by_file(rep) == {"fx_bare.v": {"S6"}, "fx_fn_loop_pipe.v": {"S6"}}


def test_internal_prefixes_need_every_parent_to_hold_the_adapter():
    ports = ["m_axi_gmem_WVALID", "m_axi_gmem_WREADY", "m_axi_out_ARVALID", "m_axi_out_ARREADY"]
    inst = {"fn": ["loop", "fn_gmem_m_axi"], "other": ["loop"], "loop": []}
    assert cone.hls_internal_prefixes("loop", ports, inst) == {}  # `other` has no adapter
    inst.pop("other")
    assert cone.hls_internal_prefixes("loop", ports, inst) == {"m_axi_gmem_": "fn"}
    assert cone.hls_internal_prefixes("fn", ["m_axi_gmem_WVALID"], inst) == {}  # no parent
    inst["loop"] = ["loop_gmem_m_axi"]  # a module that holds the adapter itself is the bus
    assert cone.hls_internal_prefixes("loop", ports, inst) == {}


@needs_verilator
def test_p1_names_missing_vendor_ip_in_one_note():
    rep = lint.lint_files([FX / "vendor"], profile="foreign", run_tools=False)
    assert not [v for v in rep.unwaived if v.rule == "P1"]
    (note,) = [n for n in rep.notes if n.startswith("P1 (foreign profile)")]
    assert "floating_point_v7_1_16 (2 files), xpm_fifo_sync (1 file)" in note
    # not elaborated: that is a gap of those files, never a pass
    assert any("fx_fp_user.v: S13 not checked" in g for g in rep.gaps)


@needs_verilator
def test_p1_still_reports_a_missing_design_module_beside_vendor_ip():
    rep = lint.lint_files([FX / "vendor_mixed"], profile="foreign", run_tools=False)
    (v,) = [v for v in rep.unwaived if v.rule == "P1"]
    assert "'fx_missing_stage'" in v.message and "floating_point_v7_1_16" in v.message


def test_vendor_ip_names():
    from agentsparse.lint.vtree import VENDOR_IP

    for name in ("floating_point_v7_1_16", "fifo_generator_v13_2_9", "xpm_fifo_sync", "FDRE",
                 "DSP48E2", "RAMB36E2", "spa_fadd_32ns_32ns_32_4_full_dsp_1_ip", "LUT6_2"):
        assert VENDOR_IP.match(name), name
    for name in ("missing_vendor_cell", "fx_missing_stage", "spa_dot", "op_spa"):
        assert not VENDOR_IP.match(name), name
