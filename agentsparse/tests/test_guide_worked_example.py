"""`asp next` and the template's worked example: a file counts as the example only while
it is the template's unmodified copy, unplanned and unused, so a study that adopted an
example module (a top-k study kept and edited `abs_mag`, which `topk_select` instantiates)
is never told to `git rm` it; and a replay study that already has its own cells is not
sent to `asp harness init`."""

from __future__ import annotations

import subprocess
from pathlib import Path

from test_guide import harness_study, make_study

from agentsparse import guide
from agentsparse.guide.state import worked_example

EXAMPLE_SV = "module abs_mag (\n    input logic a,\n    output logic y\n);\nendmodule\n"
USER_SV = ("module my_top (\n    input logic a,\n    output logic y\n);\n"
           "  abs_mag u_abs_mag (\n      .a(a),\n      .y(y)\n  );\nendmodule\n")


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t",
                    *args], check=True, capture_output=True)


def _asp_new_study(tmp_path: Path) -> Path:
    """A study whose root commit is the one `asp new` makes, holding two example files."""
    root = make_study(tmp_path, git=False)
    for rel, text in (("hw/rtl/abs_mag.sv", EXAMPLE_SV),
                      ("hw/rtl/keep_filter.sv", "module keep_filter;\nendmodule\n"),
                      ("tb/abs_mag/test_abs_mag.py", "# tb\n"),
                      ("tb/keep_filter/test_keep_filter.py", "# tb\n")):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    subprocess.run(["git", "-C", str(root), "init", "-q", "-b", "main"], check=True)
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "Study tiny created by asp new (rtl) from template abc1234")
    return root


def _rm_step(root: Path):
    return next((s for s in guide.steps(guide.read(root, lint=False))
                 if s.title == "Replace the template's worked example"), None)


def test_unmodified_unused_example_is_flagged_with_only_its_own_testbenches(tmp_path):
    root = _asp_new_study(tmp_path)
    assert worked_example(root) == ["hw/rtl/abs_mag.sv", "hw/rtl/keep_filter.sv"]
    step = _rm_step(root)
    assert step is not None and step.commands == [
        "git rm -r hw/rtl/abs_mag.sv hw/rtl/keep_filter.sv tb/abs_mag tb/keep_filter"]


def test_example_module_instantiated_by_the_study_is_its_own(tmp_path):
    root = _asp_new_study(tmp_path)
    (root / "hw" / "rtl" / "my_top.sv").write_text(USER_SV)
    assert worked_example(root) == ["hw/rtl/keep_filter.sv"]
    assert _rm_step(root).commands == ["git rm -r hw/rtl/keep_filter.sv tb/keep_filter"]


def test_example_module_edited_or_planned_is_its_own(tmp_path):
    root = _asp_new_study(tmp_path)
    (root / "hw" / "rtl" / "abs_mag.sv").write_text(EXAMPLE_SV.replace("a,", "a,  // in"))
    assert worked_example(root) == ["hw/rtl/keep_filter.sv"]
    root2 = _asp_new_study(tmp_path / "planned")
    assert worked_example(root2, ["keep_filter"]) == ["hw/rtl/abs_mag.sv"]


def test_the_template_copy_is_the_reference_without_an_asp_new_commit(tmp_path, monkeypatch):
    template = tmp_path / "template"
    (template / "hw" / "rtl").mkdir(parents=True)
    (template / "hw" / "rtl" / "abs_mag.sv").write_text(EXAMPLE_SV)
    monkeypatch.setattr("agentsparse.flow.new.template_dir", lambda explicit: template)
    root = make_study(tmp_path / "s", git=False)
    (root / "hw" / "rtl" / "abs_mag.sv").write_text(EXAMPLE_SV)
    assert worked_example(root) == ["hw/rtl/abs_mag.sv"]
    (root / "hw" / "rtl" / "abs_mag.sv").write_text(EXAMPLE_SV + "// changed\n")
    assert worked_example(root) == []


def test_replay_study_with_its_own_cells_is_not_sent_to_the_starter(tmp_path):
    root = harness_study(tmp_path, "replay", unit=None)
    for path in (root / "hw" / "rtl").glob("*.sv"):
        path.unlink()
    _git(root, "commit", "-qam", "no rtl")
    state = guide.read(root, lint=False)
    assert not state.harness_ready
    assert any("asp harness init" in c for s in guide.steps(state) for c in s.commands)
    (root / "hw" / "rtl" / "mul_mine.sv").write_text(
        "// Module: mul_mine\nmodule mul_mine (\n    input logic a,\n    output logic y\n);\n"
        "  assign y = a;\nendmodule\n")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "a cell of its own")
    state = guide.read(root, lint=False)
    assert state.harness_ready
    assert not any(c == "asp harness init" for s in guide.steps(state) for c in s.commands)
