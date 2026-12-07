"""``asp harness init`` in a stream or memory-path study replaces the template's worked
example, as the replay and operator starters already did.

``asp new --harness stream`` copies the template's ``sparsify_unit`` example with
``[study] top = "sparsify_unit"``; ``asp harness init`` wrote the stream unit beside it and
left the 13 example files and the top, so ``asp regress`` built the example and its golden
test broke (``KeyError: 'DATA_W'``) as soon as the study's config.py became the study's
own. Only while ``[study] top`` is the example's; a changed module stays with its bench,
property file and the golden model; outside git nothing goes.
"""

import re
import subprocess
from pathlib import Path

import pytest

from agentsparse import cli
from agentsparse import study as study_mod
from agentsparse.flow import new, regress
from agentsparse.harness.replay.starter import WORKED_EXAMPLE

OWN_CONFIG = '''PARAMS = {"IN_W": 32, "OUT_W": 64, "CFG_W": 32}

from agentsparse.flow.params import finalize

finalize(globals())
'''


def _template() -> Path:
    tpl = Path(__file__).resolve().parents[2] / "agentsparse-hw-template"
    if (tpl / "template.toml").is_file():
        return tpl
    try:
        return new.template_dir(None)
    except new.NewError as exc:
        pytest.skip(f"no study template: {exc}")


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root,
                   check=True, capture_output=True)


def _new(tmp_path: Path, harness: str, git: bool = True) -> Path:
    study = tmp_path / "vsc"
    new.create(study, flavor="rtl", harness=harness, template=_template(), git=git)
    assert study_mod.load(study).top == "sparsify_unit"
    assert all((study / rel).is_file() for rel in WORKED_EXAMPLE)
    return study


def _init(study: Path, monkeypatch, capsys) -> str:
    monkeypatch.chdir(study.parent)
    capsys.readouterr()
    assert cli.main(["-C", str(study), "harness", "init", "vsc_unit"]) == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("harness", ["stream", "memory-path"])
def test_init_replaces_the_unmodified_worked_example(tmp_path, monkeypatch, capsys, harness):
    study = _new(tmp_path, harness)
    _init(study, monkeypatch, capsys)
    left = [rel for rel in WORKED_EXAMPLE if (study / rel).exists()]
    assert left == [], left
    named = [str(p.relative_to(study)) for p in study.rglob("*") if p.is_file()
             and ".git" not in p.parts
             and re.search("sparsify|abs_mag|keep_filter|kept_counter", p.name)]
    assert named == [], named  # by name, not by the list the starter uses
    assert study_mod.load(study).top == "vsc_unit"
    assert "sparsify_unit" not in (study / "walkthrough.md").read_text()
    assert "## vsc_unit" in (study / "walkthrough.md").read_text()
    if harness == "stream":  # the study's own parameters: the example no longer reads them
        (study / "model" / "config.py").write_text(OWN_CONFIG)
        out = regress.Run(study, through="golden", regen=True, record=False,
                          echo=None).run()
        golden = out["steps"][-1]
        assert golden["name"] == "golden" and golden["status"] == "pass", golden


@pytest.mark.parametrize("how", ["modified", "staged", "untracked"])
def test_a_changed_example_module_stays_with_its_bench_and_golden(tmp_path, monkeypatch,
                                                                   capsys, how):
    study = _new(tmp_path, "stream")
    rel = "hw/rtl/keep_filter.sv"
    if how == "untracked":
        _git(study, "rm", "-q", "--cached", rel)
    else:
        (study / rel).write_text((study / rel).read_text() + "// the researcher's edit\n")
        if how == "staged":
            _git(study, "add", rel)
    out = _init(study, monkeypatch, capsys)
    stays = [rel, "tb/keep_filter/test_keep_filter.py", "hw/fv/keep_filter_props.sv",
             "model/sparsify.py", "model/test_sparsify.py"]
    assert [r for r in stays if not (study / r).is_file()] == [], out
    assert not (study / "hw/rtl/abs_mag.sv").exists()  # an unchanged module still goes
    assert f"kept (modified): {rel}" in out, out
    walk = (study / "walkthrough.md").read_text()
    assert "sparsify_unit" in walk and "## vsc_unit" in walk  # not restarted over it


def test_a_study_with_its_own_top_keeps_the_example_modules(tmp_path, monkeypatch, capsys):
    """The study's top instantiates the example's abs_mag: nothing of the example is
    removed while [study] top is not the example's."""
    study = _new(tmp_path, "stream")
    (study / "hw/rtl/my_top.sv").write_text("module my_top;\n  abs_mag u_abs ();\nendmodule\n")
    toml = study / "study.toml"
    toml.write_text(toml.read_text().replace('top        = "sparsify_unit"',
                                             'top        = "my_top"'))
    assert study_mod.load(study).top == "my_top"
    _git(study, "add", "-A")
    _git(study, "commit", "-qm", "own top")
    out = _init(study, monkeypatch, capsys)
    assert all((study / rel).is_file() for rel in WORKED_EXAMPLE), out
    assert study_mod.load(study).top == "my_top"


def test_outside_git_nothing_is_removed(tmp_path, monkeypatch, capsys):
    study = _new(tmp_path, "memory-path", git=False)
    out = _init(study, monkeypatch, capsys)
    assert all((study / rel).is_file() for rel in WORKED_EXAMPLE)
    assert "not a git work tree" in out, out
    assert study_mod.load(study).top == "sparsify_unit"


@pytest.mark.parametrize(("body", "want"), [
    ("import a_module_that_is_not_there\n\n\ndef test_a():\n    pass\n", "collecting"),
    ("def test_a():\n    assert False\n", "0 passed, 1 failed"),
])
def test_the_golden_step_says_why_no_test_passed(tmp_path, body, want):
    """A test file that does not import (pytest exit 2) and a test that fails (exit 1) were
    both reported as 'no golden tests collected under model/'."""
    root = tmp_path / "s"
    (root / "model").mkdir(parents=True)
    (root / "study.toml").write_text('[study]\nname = "s"\nflavor = "rtl"\ntop = "u"\n')
    (root / "model" / "config.py").write_text(OWN_CONFIG)
    (root / "model" / "test_x.py").write_text(body)
    out = regress.Run(root, through="golden", regen=True, record=False, echo=None).run()
    golden = out["steps"][-1]
    assert golden["status"] == "fail" and want in golden["detail"], golden["detail"]
    assert "no golden tests collected" not in golden["detail"]
