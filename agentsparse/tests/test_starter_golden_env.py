"""The golden step of a freshly initialised harness study runs where `asp regress` runs it:
the package's own interpreter, which need not have cocotb (cocotb belongs to the simulation
environment). A cold-start user's `asp regress --through golden` failed right after
`asp harness init --harness stream` with ``No module named 'cocotb'``: the starter's
golden test imported its parameters from the cocotb drivers.

Each test shadows cocotb (and cocotbext, cocotb_tools) on PYTHONPATH with a package whose
import fails as a missing module does, then runs the golden step of a new study of each
harness, and the shipped stream example's golden tests."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from agentsparse import cli
from agentsparse import study as study_mod
from agentsparse.flow import new, regress

PKG = Path(__file__).resolve().parents[1]
BLOCKED = ("cocotb", "cocotbext", "cocotb_tools")


def _template() -> Path:
    tpl = PKG.parent / "agentsparse-hw-template"
    if (tpl / "template.toml").is_file():
        return tpl
    try:
        return new.template_dir(None)
    except new.NewError as exc:
        pytest.skip(f"no study template: {exc}")


@pytest.fixture
def no_cocotb(tmp_path, monkeypatch):
    """A PYTHONPATH entry that makes ``import cocotb`` fail as in an environment without
    it; returns the directory."""
    shadow = tmp_path / "no_cocotb"
    for name in BLOCKED:
        (shadow / name).mkdir(parents=True)
        (shadow / name / "__init__.py").write_text(
            f"raise ModuleNotFoundError(\"No module named '{name}'\", name={name!r})\n")
    old = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(shadow), *([old] if old else [])]))
    return shadow


def _blocked_here(shadow: Path) -> bool:
    """The shadow really hides cocotb from a child interpreter (else the test proves
    nothing)."""
    env = dict(os.environ)
    proc = subprocess.run([sys.executable, "-c", "import cocotb"], env=env,
                          capture_output=True, text=True)
    return proc.returncode != 0 and "No module named 'cocotb'" in proc.stderr


HARNESSES = [("stream", ["vsc_unit"]), ("memory-path", ["vsc_unit"]),
             ("operator", ["vsc_unit"]), ("mem-ctrl", ["vsc_unit"]), ("replay", [])]


@pytest.mark.parametrize("harness, args", HARNESSES, ids=[h for h, _ in HARNESSES])
def test_fresh_harness_golden_step_needs_no_cocotb(tmp_path, monkeypatch, capsys, no_cocotb,
                                                   harness, args, request):
    if harness == "replay":  # `asp harness init` of replay asks for the injector
        # (bridge.injector): without one (the ci phase hides it) the case skips, naming
        # why; it failed there whenever a template checkout sat beside the tree (found by
        # the hosted phase's first gate, 2026-11-26: worktrees usually have none beside)
        request.getfixturevalue("needs_injector")
    assert _blocked_here(no_cocotb)
    study = tmp_path / "vsc"
    new.create(study, flavor="rtl", harness=harness, template=_template(), git=True)
    monkeypatch.chdir(tmp_path)
    assert cli.main(["-C", str(study), "harness", "init", *args]) == 0, capsys.readouterr()
    assert study_mod.load(study).harness["name"] == harness
    out = regress.Run(study, through="golden", regen=True, record=False, echo=None).run()
    golden = next(s for s in out["steps"] if s["name"] == "golden")
    log = (study / "build" / "regress" / "golden.log")
    text = log.read_text() if log.is_file() else ""
    if not text:
        found = list(study.rglob("golden.log"))
        text = found[0].read_text() if found else ""
    assert "No module named 'cocotb" not in text, text[-2000:]
    assert golden["status"] == "pass", (golden, text[-2000:])


def test_shipped_stream_example_golden_tests_need_no_cocotb(no_cocotb):
    assert _blocked_here(no_cocotb)
    model = PKG / "agentsparse" / "harness" / "stream" / "example" / "model"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([env["PYTHONPATH"], str(model), str(PKG)])
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           str(model)], env=env, capture_output=True, text=True, cwd=model)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]


def test_replay_init_without_the_injector_says_so_in_one_line(tmp_path, monkeypatch, capsys):
    """On a host without the injector (a hosted runner, a fresh clone)
    `asp new --harness replay` succeeded and `asp harness init` then ended in a traceback.
    It is one line naming what is missing, exit 2, and the study is left as it was."""
    import sys

    from agentsparse.bridge import injector

    study = tmp_path / "rep"
    new.create(study, flavor="rtl", harness="replay", template=_template(), git=True)
    before = sorted(p.relative_to(study) for p in study.rglob("*") if ".git" not in p.parts)
    # as without it: not importable, no checkout, the modules that import it not loaded yet
    monkeypatch.setitem(sys.modules, injector.PACKAGE, None)
    monkeypatch.setattr(injector, "candidates", lambda: [])
    for name in [m for m in sys.modules if m.startswith(("agentsparse.bridge.spec",
                                                         "agentsparse.harness.replay"))]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.chdir(tmp_path)
    assert cli.main(["-C", str(study), "harness", "init"]) == 2
    out = capsys.readouterr()
    assert "Traceback" not in out.out + out.err
    lines = [ln for ln in out.out.splitlines() if ln.strip()]
    assert len(lines) == 1 and lines[0].startswith(
        "asp harness init: the replay starter needs the torch-model-injector"), out.out
    assert sorted(p.relative_to(study) for p in study.rglob("*")
                  if ".git" not in p.parts) == before
