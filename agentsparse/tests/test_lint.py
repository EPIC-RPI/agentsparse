"""asp lint: every implemented rule has a fixture that produces exactly that rule id, and the
reference study produces none."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from agentsparse import cli, lint
from agentsparse.hwtools.site import tool_path
from agentsparse.lint import svlex, tools
from agentsparse.lint.rules import BY_ID

needs_verilator = pytest.mark.skipif(tool_path("verilator") is None,
                                     reason="verilator not found (lint reads its tree)")

FIX = Path(__file__).parent / "fixtures" / "lint"
GOOD = FIX / "good_study"
GOOD_HLS = FIX / "good_hls"
HAVE_VERILATOR = tools.find("verilator", "verilator") is not None
HAVE_VERIBLE = tools.find("verible_format", "verible-verilog-format") is not None

# rule -> base the bad_<rule> overlay applies to ("" = the fixture directory on its own)
FILE_RULES = {r: "" for r in ("S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S17",
                              "S11", "G1")}
HLS_RULES = {r: "good_hls" for r in ("H1", "H2", "H3", "H4", "H5", "H6")}
STUDY_RULES = {r: "good_study" for r in ("G2", "G3", "G4", "S12", "WAIVER")}
# decided on a tool's elaborated output (Verilator --json-only, yosys read_slang): their
# fixtures run with the tools (lint/semantic.py, lint/cone.py)
TOOL_RULES = {"S13": 3, "S14": 2, "S15": 1}
# reported and waivable, never failing (S16: one responsibility per module)
ADVISORY_RULES = ("S16",)
# run only by the foreign profile (`--profile foreign`; tests/test_lint_profile.py)
PROFILE_RULES = ("P1",)


def materialize(tmp_path: Path, rule: str, base: str) -> Path:
    """Copy ``base`` and lay ``bad_<rule>`` over it; paths listed in its DELETE are removed."""
    dst = tmp_path / f"case_{rule}"
    src = FIX / f"bad_{rule}"
    if base:
        shutil.copytree(FIX / base, dst)
    else:
        dst.mkdir()
    for path in src.rglob("*"):
        if path.is_file() and path.name != "DELETE":
            target = dst / path.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(path, target)
    delete = src / "DELETE"
    for rel in delete.read_text().split() if delete.is_file() else []:
        victim = dst / rel
        shutil.rmtree(victim) if victim.is_dir() else victim.unlink()
    return dst


def rules_of(report) -> set[str]:
    return {v.rule for v in report.unwaived}


HEADER = """// Module:     {name}
// Function:   Test module.
// Golden:     model/demo.py::{name}
// Latency:    {latency}
// Interfaces: see the port list
// Parameters: none

"""


def sv_file(tmp_path: Path, name: str, body: str, latency: str = "1 cycle") -> Path:
    path = tmp_path / f"{name}.sv"
    path.write_text(HEADER.format(name=name, latency=latency) + body)
    return path


# -- the reference study ------------------------------------------------------------------------


@needs_verilator
def test_good_study_is_clean():
    report = lint.lint_study(GOOD, run_tools=False)
    assert report.violations == [], [v.format() for v in report.violations]
    assert report.ok
    assert (report.modules, report.golden_found, report.walkthrough_sections) == (3, 2, 3)
    assert report.summary().startswith(
        "lint: 3 modules checked, 2 golden functions found, 3 walkthrough sections found, "
        "0 waivers in force; 0 violations"
    )


@pytest.mark.skipif(not HAVE_VERILATOR, reason="verilator not available")
def test_good_study_is_clean_with_tools():
    report = lint.lint_study(GOOD, run_tools=True)
    assert report.violations == [], [v.format() for v in report.violations]
    assert report.tools["verilator"] != "absent"
    if HAVE_VERIBLE:
        assert report.tools["verible_format"] != "absent"
        assert not [n for n in report.notes if "cannot parse" in n]


def test_good_study_model_tests_pass():
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--noconftest",
         "--rootdir", str(GOOD), str(GOOD / "model")],
        capture_output=True, text=True, env=env, cwd=GOOD,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_good_hls_is_clean():
    report = lint.lint_files([GOOD_HLS], run_tools=False)
    assert report.violations == [], [v.format() for v in report.violations]
    assert report.modules == 1 and report.golden_found == 1


# -- one fixture per rule -----------------------------------------------------------------------


def test_every_implemented_rule_has_a_fixture():
    implemented = {r.id for r in BY_ID.values() if r.coverage != "none"}
    assert implemented == set(FILE_RULES) | set(HLS_RULES) | set(STUDY_RULES) | set(TOOL_RULES) \
        | set(ADVISORY_RULES) | set(PROFILE_RULES)
    for rule in implemented:
        assert (FIX / f"bad_{rule}").is_dir(), rule


@needs_verilator
@pytest.mark.parametrize("rule", sorted(FILE_RULES))
def test_bad_file_fixture(rule):
    report = lint.lint_files([FIX / f"bad_{rule}"], run_tools=False)
    assert rules_of(report) == {rule}, [v.format() for v in report.violations]
    assert not report.ok


@needs_verilator
@pytest.mark.parametrize("rule", ADVISORY_RULES)
def test_advisory_fixture_reports_without_failing(rule):
    report = lint.lint_files([FIX / f"bad_{rule}"], run_tools=False)
    assert {v.rule for v in report.violations} == {rule}, [v.format() for v in report.violations]
    assert all(v.advisory for v in report.violations)
    assert report.ok and rules_of(report) == set()


@pytest.mark.parametrize("rule", sorted(HLS_RULES))
def test_bad_hls_fixture(rule, tmp_path):
    report = lint.lint_files([materialize(tmp_path, rule, HLS_RULES[rule])], run_tools=False)
    assert rules_of(report) == {rule}, [v.format() for v in report.violations]


@needs_verilator
@pytest.mark.parametrize("rule", sorted(STUDY_RULES))
def test_bad_study_fixture(rule, tmp_path):
    report = lint.lint_study(materialize(tmp_path, rule, STUDY_RULES[rule]), run_tools=False)
    assert rules_of(report) == {rule}, [v.format() for v in report.violations]


# -- headers ------------------------------------------------------------------------------------


def test_headers_structure():
    heads = lint.headers(GOOD)
    assert set(heads) == {"magnitude_gate", "kept_counter", "sparsify_top"}
    kc = heads["kept_counter"]
    assert kc["file"] == "hw/rtl/kept_counter.sv" and kc["kind"] == "module"
    assert kc["golden"] == "model/sparsify.py::count_kept"
    assert kc["golden_ref"] == {"file": "model/sparsify.py", "function": "count_kept"}
    assert kc["latency"].startswith("1 cycle")
    assert kc["parameters"] == ["COUNT_W"]
    assert kc["interfaces"][0].startswith("in_valid, in_ready")
    assert kc["function"].startswith("Counts the transfers")
    top = heads["sparsify_top"]
    assert top["structural"] and top["golden_ref"] is None
    assert top["parameters"] == ["DATA_W", "COUNT_W"]
    assert heads["magnitude_gate"]["latency"] == "combinational"
    json.dumps(heads)  # plain data, for the dossier and walkthrough tooling


def test_hls_headers(tmp_path):
    root = tmp_path / "s"
    (root / "hw").mkdir(parents=True)
    shutil.copytree(GOOD_HLS, root / "hw" / "hls")
    (root / "study.toml").write_text('[study]\nname = "x"\ntop = "sparsify_hls"\nflavor = "hls"\n')
    heads = lint.headers(root)
    assert list(heads) == ["gate_stage"]
    assert heads["gate_stage"]["kind"] == "stage"
    assert heads["gate_stage"]["golden_ref"]["function"] == "gate_vector"


# -- waivers and the size ceiling ---------------------------------------------------------------


def _study_with_style(tmp_path: Path, style: str) -> Path:
    root = tmp_path / "s"
    shutil.copytree(GOOD, root)
    toml = (root / "study.toml").read_text()
    head = toml.split("[style]")[0]
    (root / "study.toml").write_text(head + "[style]\n" + style)
    return root


@needs_verilator
def test_size_ceiling_from_study_and_waivers_are_reported(tmp_path, capsys, monkeypatch):
    root = _study_with_style(tmp_path, "max_module_statements = 3\nwaivers = []\n")
    report = lint.lint_study(root, run_tools=False)
    # sparsify_top is structural: its ceiling stays 200 (S10), so two modules are over 3
    # statements (kept_counter 9 and magnitude_gate 4).
    assert rules_of(report) == {"S10"} and len(report.unwaived) == 2
    root = _study_with_style(tmp_path / "w", 'max_module_statements = 3\nwaivers = [\n'
                             '  {file = "hw/rtl/*.sv", rule = "S10", reason = "fixture"},\n'
                             '  {file = "hw/rtl/none.sv", rule = ["S3"], reason = "unused"},\n]\n')
    report = lint.lint_study(root, run_tools=False)
    assert report.ok and len(report.violations) == 2
    assert all(v.waived and v.waiver_reason == "fixture" for v in report.violations)
    assert len(report.waivers) == 2
    assert any("matched nothing" in n for n in report.notes)
    monkeypatch.chdir(tmp_path)
    assert cli.main(["-C", str(root), "lint", "--no-tools"]) == 0
    out = capsys.readouterr().out
    assert "[waived: fixture]" in out and "waiver: hw/rtl/*.sv S10: fixture (2 matched)" in out
    assert "2 waivers in force; 0 violations, 2 waived" in out


@needs_verilator
def test_files_mode_size_ceiling(tmp_path):
    path = sv_file(tmp_path, "tiny", "module tiny (\n    input  logic a,\n    output logic y\n);"
                   "\n  assign y = ~a;\nendmodule\n", latency="combinational")
    assert lint.lint_files([path], run_tools=False).ok
    # S10 counts statements: the one assign
    assert lint.lint_files([path], max_module_statements=1, run_tools=False).ok
    assert rules_of(lint.lint_files([path], max_module_statements=0, run_tools=False)) == {"S10"}


@needs_verilator
def test_parameters_tag_checked_against_config(tmp_path):
    root = tmp_path / "s"
    shutil.copytree(GOOD, root)
    path = root / "hw" / "rtl" / "kept_counter.sv"
    path.write_text(path.read_text().replace("// Parameters: COUNT_W", "// Parameters: NOPE_W"))
    report = lint.lint_study(root, run_tools=False)
    messages = [v.message for v in report.violations]
    assert rules_of(report) == {"S2"}
    assert any("NOPE_W" in m for m in messages) and any("does not list COUNT_W" in m
                                                         for m in messages)


# -- rule behaviour: what must be flagged, and what must not -------------------------------------


@needs_verilator
def test_structural_claim_with_logic_is_g1(tmp_path):
    path = tmp_path / "glue.sv"
    path.write_text(HEADER.format(name="glue", latency="combinational").replace(
        "model/demo.py::glue", "none (structural)") + "module glue (\n    input  logic a,\n"
        "    input  logic b,\n    output logic y\n);\n  assign y = a & b;\nendmodule\n")
    report = lint.lint_files([path], run_tools=False)
    assert rules_of(report) == {"G1"} and "contains logic" in report.violations[0].message


@pytest.mark.skipif(not HAVE_VERILATOR or tool_path("yosys") is None,
                    reason="verilator or yosys not available")
@pytest.mark.parametrize("rule", sorted(TOOL_RULES))
def test_bad_tool_rule_fixture(rule):
    report = lint.lint_files([FIX / f"bad_{rule}"], run_tools=True)
    hits = [v for v in report.violations if v.rule == rule]
    assert rules_of(report) == {rule}, [v.format() for v in report.violations]
    assert len({v.file for v in hits}) == TOOL_RULES[rule], [v.format() for v in hits]


@pytest.mark.skipif(not HAVE_VERILATOR, reason="verilator not available")
def test_partial_case_without_default_is_a_latch(tmp_path):
    """Verilator's LATCH (S11) reports it; lint's own latch analysis was deleted
    (2026-11-22: it duplicated Verilator and missed a case over named constants)."""
    path = sv_file(tmp_path, "partial", """module partial (
    input  logic [1:0] sel,
    input  logic       a,
    output logic       y
);
  always_comb begin
    case (sel)
      2'd0: y = a;
      2'd1: y = !a;
    endcase
  end
endmodule
""", latency="combinational")
    assert rules_of(lint.lint_files([path], run_tools=False)) == set()
    report = lint.lint_files([path], run_tools=True)
    assert any(v.rule == "S11" and "LATCH" in v.message for v in report.violations), \
        [v.format() for v in report.violations]


def test_labelled_loop_without_ii_is_h6(tmp_path):
    root = tmp_path / "h"
    shutil.copytree(GOOD_HLS, root)
    core = root / "sparsify_core.h"
    core.write_text(core.read_text().replace(" (gate_loop: II=1)", ""))
    report = lint.lint_files([root], run_tools=False)
    assert rules_of(report) == {"H6"} and "II" in report.violations[0].message


CLEAN_IDIOMS = """module idioms (
    input  logic       clk,
    input  logic       rst_n,
    input  logic       en,
    input  logic [1:0] ready_mode,
    input  logic       in_valid,
    input  logic       in_ready,
    input  logic       in_data,
    output logic       busy,
    output logic       y
);
  // Lanes of the shift register (a commented group).
  localparam int unsigned LANES = 2;
  localparam int unsigned LAST = LANES - 1;  // index of the oldest lane

  typedef enum logic [1:0] {
    IDLE,
    RUN,
    DONE
  } state_t;

  state_t state_q, state_d;
  logic arr_q[LANES];
  logic arr_d[LANES];
  logic any_d, any_q;

  always_comb begin
    state_d = state_q;
    unique case (state_q)
      IDLE: if (in_valid && in_ready) state_d = RUN;
      RUN:  state_d = DONE;
      DONE: state_d = IDLE;
      default: state_d = IDLE;
    endcase
  end

  always_comb begin
    arr_d[0] = in_data;
    for (int i = 1; i < LANES; i++) arr_d[i] = arr_q[i-1];
    any_d = ready_mode == 2'd0 ? arr_q[LAST] : in_data;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      any_q   <= 1'b0;
      for (int i = 0; i < LANES; i++) arr_q[i] <= 1'b0;
    end else begin
      state_q <= state_d;
      if (en) begin
        any_q <= any_d;
        for (int i = 0; i < LANES; i++) arr_q[i] <= arr_d[i];
      end
    end
  end

  assign busy = state_q != IDLE;
  assign y = any_q;
endmodule
"""


@needs_verilator
def test_clean_idioms_are_not_flagged(tmp_path):
    report = lint.lint_files([sv_file(tmp_path, "idioms", CLEAN_IDIOMS)], run_tools=False)
    assert report.violations == [], [v.format() for v in report.violations]


@needs_verilator
def test_valid_not_flagged_when_ready_only_reaches_another_stream(tmp_path):
    path = sv_file(tmp_path, "relay", """module relay (
    input  logic in_valid,
    output logic in_ready,
    output logic out_valid,
    input  logic out_ready
);
  assign out_valid = in_valid;
  assign in_ready  = out_ready;
endmodule
""", latency="combinational")
    assert lint.lint_files([path], run_tools=False).ok


def test_preprocessor_takes_the_default_branch():
    lexed = svlex.lex("`ifdef FAST\nlogic a;\n`else\nlogic b; // c\n`endif\n"
                      "`ifndef SYNTHESIS\ninitial $display(\"x\");\n`endif\n")
    texts = [t.text for t in lexed.tokens]
    assert texts == ["logic", "b", ";"]
    assert lexed.comments[0].text == " c" and not lexed.comments[0].standalone
    assert {1, 2, 3, 4, 5, 6, 7, 8} <= lexed.code_lines


@needs_verilator
def test_unparseable_file_is_a_note_not_a_guess(tmp_path):
    path = sv_file(tmp_path, "broken", "module broken (\n  input logic a\n")
    report = lint.lint_files([path], run_tools=False)
    assert report.ok
    assert any("could not read the module outline" in n for n in report.notes)
    if HAVE_VERILATOR:  # Verilator rejects it too: its tree rules are a gap, not a pass
        assert report.gaps and "S1, S3-S7, S9 and S10 not checked" in report.gaps[0]


# -- S11 tools ----------------------------------------------------------------------------------


@pytest.mark.skipif(not HAVE_VERILATOR, reason="verilator not available")
def test_verilator_warning_is_s11(tmp_path):
    path = sv_file(tmp_path, "unused", "module unused (\n    input  logic a,\n    input  logic b,"
                   "\n    output logic y\n);\n  assign y = a;\nendmodule\n",
                   latency="combinational")
    report = lint.lint_files([path], run_tools=True)
    hits = [v for v in report.violations if v.rule == "S11"]
    assert hits and any("UNUSEDSIGNAL" in v.message for v in hits)
    assert rules_of(report) == {"S11"}


@pytest.mark.skipif(not HAVE_VERIBLE, reason="verible-verilog-format not available")
def test_verible_format_is_s11(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "verilator", lambda *a, **k: ([], [], None))
    path = sv_file(tmp_path, "messy", "module messy (input logic a, output logic y);\n"
                   "assign y=a;\nendmodule\n", latency="combinational")
    report = lint.lint_files([path], run_tools=True)
    assert rules_of(report) == {"S11"} and "verible" in report.violations[0].message


@pytest.mark.skipif(not HAVE_VERIBLE, reason="verible-verilog-format not available")
def test_verible_parse_failure_is_a_note(tmp_path, monkeypatch):
    # verible cannot parse an `ifdef around an always_ff header, echoes the input and exits
    # 0; that must not count as "formatted".
    monkeypatch.setattr(tools, "verilator", lambda *a, **k: ([], [], None))
    path = sv_file(tmp_path, "ifdefd", """module ifdefd (
    input  logic clk,
    input  logic rst_n,
    input  logic a,
    output logic y
);
  logic a_q;
`ifdef ASYNC
  always_ff @(posedge clk or negedge rst_n) begin
`else
  always_ff @(posedge clk) begin
`endif
    if (!rst_n) a_q <= 1'b0;
    else a_q <= a;
  end
  assign y = a_q;
endmodule
""")
    report = lint.lint_files([path], run_tools=True)
    assert report.ok, [v.format() for v in report.violations]
    assert any("cannot parse" in n and "format not checked" in n for n in report.notes)


def test_absent_tools_are_notes(tmp_path, monkeypatch):
    monkeypatch.setattr(tools, "find", lambda *a: None)
    report = lint.lint_study(GOOD, run_tools=True)
    assert report.ok
    assert report.tools == {"verilator": "absent", "verible_format": "absent",
                            "yosys": "absent"}
    assert any("verilator not found" in n for n in report.notes)
    assert any("verible-verilog-format not found" in n for n in report.notes)
    assert report.gaps == ["verilator not found (site config `verilator`, PATH): S1, S3-S7, "
                           "S9 and S10 not checked"]


@pytest.mark.parametrize("broken", [False, True])
def test_missing_or_broken_verilator_leaves_the_tree_rules_a_gap(tmp_path, monkeypatch,
                                                                 broken):
    """Without Verilator's tree S1, S3-S7, S9 and S10 are a gap (exit 3): never a clean
    pass and never a finding charged to the study, even with --no-tools."""
    bad = FIX / "bad_S4"  # findings on the tree only (S4 naming)
    if broken:
        monkeypatch.setattr(tools, "verilator_broken", lambda exe: "--version failed")
    else:
        real = tools.find
        monkeypatch.setattr(tools, "find", lambda n, b: None if n == "verilator" else real(n, b))
    report = lint.lint_files([bad], run_tools=False)
    assert report.ok and report.gaps, report.violations
    assert any("S1, S3-S7, S9 and S10" in n for n in report.notes)
    monkeypatch.chdir(tmp_path)
    assert cli.main(["lint", "--files", str(bad), "--no-tools"]) == 3
    assert cli.main(["lint", "--files", str(bad), "--no-tools", "--strict"]) != 0


# -- CLI ----------------------------------------------------------------------------------------


def test_cli_rules_lists_every_rule(capsys):
    assert cli.main(["lint", "--rules"]) == 0
    out = capsys.readouterr().out
    for rule in BY_ID:
        assert f"\n{rule} " in "\n" + out
    assert "limits:" in out


@needs_verilator
def test_cli_json_and_exit_codes(capsys, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["lint", "--json", "--no-tools", "--files", str(FIX / "bad_S5")]) == 1
    data = json.loads(capsys.readouterr().out)
    assert data["ok"] is False and data["counts"] == {"S5": 2}
    assert {"file", "line", "rule", "message", "waived"} <= set(data["violations"][0])
    assert cli.main(["lint", "--no-tools", "--files", str(FIX / "bad_S5")]) == 1
    out = capsys.readouterr().out.splitlines()
    assert any(line.endswith("S5 clocked on `clock`; the clock is `clk`") for line in out)
    assert ":16: S5 " in out[0]
    assert out[-1].startswith("lint: 1 modules checked")
    assert cli.main(["-C", str(GOOD), "lint", "--no-tools"]) == 0
    assert cli.main(["lint", "--files", str(tmp_path / "missing.sv")]) == 2
    assert cli.main(["-C", str(tmp_path), "lint"]) == 2  # no study.toml


def _hls_study(tmp_path: Path) -> Path:
    root = tmp_path / "hls_study"
    (root / "hw").mkdir(parents=True)
    shutil.copytree(GOOD_HLS, root / "hw" / "hls")
    (root / "study.toml").write_text('[study]\nname = "x"\ntop = "sparsify_hls"\nflavor = "hls"\n')
    (root / "model").mkdir()
    (root / "model" / "config.py").write_text('PARAMS = {"DATA_W": 16, "COUNT_W": 32}\n')
    (root / "model" / "sparsify.py").write_text("def gate_vector(x, threshold):\n"
                                                "    return [v if abs(v) >= threshold else 0"
                                                " for v in x]\n")
    (root / "model" / "test_sparsify.py").write_text(
        "from sparsify import gate_vector\n\n\ndef test_gate():\n"
        "    assert gate_vector([3, -1], 2) == [3, 0]\n")
    (root / "tb" / "hls").mkdir(parents=True)
    (root / "tb" / "hls" / "tb_sparsify_hls.cpp").write_text("// reads golden vectors\n")
    (root / "walkthrough.md").write_text("# x\n\n## gate_stage\n\nOne element per cycle.\n")
    return root


def test_hls_study_mode(tmp_path):
    root = _hls_study(tmp_path)
    report = lint.lint_study(root, run_tools=False)
    assert report.violations == [], [v.format() for v in report.violations]
    assert (report.modules, report.golden_found, report.walkthrough_sections) == (1, 1, 1)
    (root / "tb" / "hls" / "tb_sparsify_hls.cpp").unlink()
    (root / "walkthrough.md").write_text("# x\n\n## gate_stage\n\nFast.\n")
    report = lint.lint_study(root, run_tools=False)
    assert rules_of(report) == {"G3", "G4"}
