"""The bridge parses ``spec.json`` with the injector's own parser (one reader for both
tools), found without torch (track C item 1)."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from agentsparse import bridge
from agentsparse.bridge import injector, quant

bspec = importlib.import_module("agentsparse.bridge.spec")  # the module, not bridge.spec()

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.usefixtures("needs_injector")  # the injector's spec parser (conftest)
def test_the_parser_is_the_injectors():
    sp = injector.module("torch_model_injector.sharedspec")
    s = bspec.parse({"format": 1, "quant": {"input": {"scale": "per_row_absmax"},
                                            "weight": {}}})
    assert isinstance(s, sp.SharedSpec) and bspec.Spec is sp.SharedSpec
    assert s.input.as_dict() == {"dtype": "int8", "scheme": "symmetric",
                                 "scale": "per_row_absmax"}
    assert quant.scale_of.__module__ == "agentsparse.bridge.quant"
    with pytest.raises(bridge.BridgeError, match="unknown keys"):
        bspec.parse({"format": 1, "quant_typo": {}})


def test_found_without_torch_or_an_install():
    """In a process where torch cannot be imported and the injector is not installed,
    ``ensure`` finds the checkout beside this one and its torch-free modules import."""
    probe = (
        "import sys; sys.modules['torch'] = None\n"
        "import importlib.util as u\n"
        "if u.find_spec('torch_model_injector') is not None:\n"
        "    print('INSTALLED'); raise SystemExit(0)\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "import importlib; from agentsparse.bridge import injector\n"
        "spec = importlib.import_module('agentsparse.bridge.spec')\n"
        "root = injector.ensure()\n"
        "injector.ensure(studies=True); from tmi_studies.units import spa_frame\n"
        "print(root.name, spec.parse({'format': 1}).describe(), spa_frame.BEAT)\n")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(Path.home())}
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                         env=env, timeout=120)
    if out.returncode != 0 and "no checkout was found" in out.stderr:
        pytest.skip("no torch-model-injector checkout beside this one")
    if out.stdout.strip() == "INSTALLED":  # the premise: not installed (an installed one,
        # as CI's pip install makes, is found as installed and has no studies tree)
        pytest.skip("the injector is installed in this environment: no checkout is looked for")
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split()[-1] == "32" and "params only" in out.stdout


def test_missing_injector_is_a_bridge_error(monkeypatch, tmp_path):
    monkeypatch.setenv(injector.ENV, str(tmp_path / "nowhere"))
    monkeypatch.setattr(injector, "candidates", lambda: [tmp_path / "nowhere"])
    monkeypatch.setattr(injector.importlib.util, "find_spec", lambda name: None)
    monkeypatch.delitem(sys.modules, injector.PACKAGE, raising=False)
    with pytest.raises(bridge.BridgeError, match="not importable"):
        injector.ensure()


NO_INJECTOR = (  # this interpreter, with the injector unimportable and no checkout found
    "import sys; sys.modules['torch_model_injector'] = None; sys.modules['torch'] = None\n"
    f"sys.path.insert(0, {str(ROOT)!r})\n"
    "from agentsparse.bridge import injector; injector.candidates = lambda: []\n")


def test_a_regress_without_a_replay_needs_no_injector(tmp_path):
    """``asp regress`` imports ``bridge.replay`` for its recorder, replay or not. Until
    2026-11-26 that module imported the injector's ``Spec`` class (an annotation only) at
    import, so a host without the injector failed the first step of every regress
    (``mirror``: "the injector ... is not importable"). The parser now loads on use."""
    probe = NO_INJECTOR + (
        "from agentsparse.bridge import replay\n"
        "from agentsparse.bridge.errors import BridgeError\n"
        f"rec = replay.recorder(__import__('pathlib').Path({str(tmp_path)!r}), {{'N': 8}},"
        " enabled=False)\n"
        "print(type(rec).__name__)\n"
        "import importlib; spec = importlib.import_module('agentsparse.bridge.spec')\n"
        "try:\n"
        "    spec.parse({'format': 1})\n"
        "except BridgeError as exc:\n"
        "    print('parse refused:', 'not importable' in str(exc))\n")
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    out = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True,
                         env=env, cwd=tmp_path, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    # the recorder needs no injector; parsing a spec (a replay run) still says it does
    assert out.stdout.splitlines() == ["Recorder", "parse refused: True"]
