"""One exit code for "passed, but a tool was missing" across the commands (exits.py):
0 passed in full, 1 failed, 2 could not start, 3 passed with gaps; ``--strict`` turns 3
into 1. And ``asp check`` probes every tool the flows launch, calling a binary that is
on disk but fails its version call BROKEN, not found."""

from __future__ import annotations

import json
from pathlib import Path

from test_flow import study  # noqa: F401  (fixture)
from test_regress_skips import SKIPPING

from agentsparse import cli, exits
from agentsparse.flow import check, regress
from agentsparse.hwtools._probe import probe

LIB_RAM = Path(__file__).resolve().parents[1] / "agentsparse" / "harness" / "lib" / "rtl" \
    / "asp_ram_sdp.sv"


def test_the_codes():
    assert (exits.OK, exits.FAILED, exits.USAGE, exits.GAPS) == (0, 1, 2, 3)
    assert exits.code(True, False) == 0 and exits.code(False, True) == 1
    assert exits.code(True, True) == 3 and exits.code(True, True, strict=True) == 1


def test_regress_with_a_gap_exits_3_and_strict_fails(study, monkeypatch, capsys):  # noqa: F811
    monkeypatch.delenv("ASP_INJECTOR_PYTHON", raising=False)
    monkeypatch.setattr(regress, "injector_python", lambda: None)
    base = ["-C", str(study), "regress", "--through", "golden", "--no-record"]
    assert cli.main(base) == 0
    (study / "model" / "test_agree.py").write_text(SKIPPING)
    assert cli.main(base) == 3
    assert "REGRESS PASSED WITH GAPS" in capsys.readouterr().out
    assert cli.main([*base, "--strict"]) == 1
    capsys.readouterr()
    assert cli.main([*base, "--json"]) == 3
    assert json.loads(capsys.readouterr().out)["gaps"] == ["golden 1 test(s) SKIPPED"]


def test_lint_without_its_tools_exits_3(monkeypatch, capsys):
    monkeypatch.setattr("agentsparse.lint.tools.find", lambda *a, **k: None)
    assert cli.main(["lint", "--files", str(LIB_RAM)]) == 3
    out = capsys.readouterr().out
    assert "LINT PASSED WITH GAPS: verible_format, verilator, yosys absent" in out
    assert cli.main(["lint", "--files", str(LIB_RAM), "--strict"]) == 1
    # --no-tools asks the tool checks away, not the rules on Verilator's tree
    assert cli.main(["lint", "--files", str(LIB_RAM), "--no-tools"]) == 3
    assert "S1, S3-S7, S9 and S10 not checked" in capsys.readouterr().out


def test_asic_gls_mutate_equiv_skips_exit_3(study, monkeypatch):  # noqa: F811
    skipped = {"ok": False, "skipped": True, "error": "tool not found"}
    monkeypatch.setattr("agentsparse.asic.cli._run", lambda *a, **k: skipped)
    monkeypatch.setattr("agentsparse.verify.gls.run", lambda **k: skipped)
    monkeypatch.setattr("agentsparse.verify.mutate.run", lambda **k: skipped)
    monkeypatch.setattr("agentsparse.verify.equiv.tool_path", lambda name: None)
    c = ["-C", str(study)]
    assert cli.main([*c, "asic"]) == 3
    assert cli.main([*c, "asic", "--strict"]) == 1
    assert cli.main([*c, "gls", "--no-record"]) == 3
    assert cli.main([*c, "mutate", "--no-record", "--strict"]) == 1
    # equiv: no yosys is a skip, not a failure (it used to exit 1, "FAILED")
    assert cli.main([*c, "equiv", "unit", "--no-record"]) == 3


def test_probe_reports_a_failing_version_call(tmp_path):
    fake = tmp_path / "fakever"
    fake.write_text("#!/bin/sh\necho 'license checkout failed' >&2\nexit 3\n")
    fake.chmod(0o755)
    got = probe("fakever", ["--version"], path=str(fake))
    assert got["ok"] is False and "exited 3" in got["error"] and got["path"] == str(fake)
    good = tmp_path / "goodver"
    good.write_text("#!/bin/sh\necho 'goodver 1.2'\n")
    good.chmod(0o755)
    assert probe("goodver", ["--version"], path=str(good))["version"] == "goodver 1.2"


def test_check_probes_every_flow_tool_and_says_broken(monkeypatch, tmp_path):
    names = {n for tools in check.FLOW_TOOLS.values() for n, _, _ in tools}
    assert {"openroad", "sta", "v++", "xclbinutil", "xsim", "dot", "verilator", "yosys",
            "vivado"} <= names
    fake = tmp_path / "verilator"
    fake.write_text("#!/bin/sh\nexit 3\n")
    fake.chmod(0o755)
    monkeypatch.setattr(check, "_resolve", lambda name: str(fake) if name == "verilator"
                        else None)
    monkeypatch.setattr(check, "commands", lambda: {})
    text = check.render(check.run())
    line = next(ln for ln in text.splitlines() if " verilator " in ln)
    assert "BROKEN" in line and "found" not in line
    assert "MISSING" in next(ln for ln in text.splitlines() if " openroad " in ln)
