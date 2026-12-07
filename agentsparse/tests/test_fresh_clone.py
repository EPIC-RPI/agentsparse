"""The suite passes on a fresh clone with nothing around it (docs/testing.md, "A fresh
clone"): no workspace ``.card.lock`` above the checkout, no injector or template checkout
beside it, no site file, an empty home directory and a working directory elsewhere.

On 2026-11-26 a clone outside the workspace failed 37 tests of the ``ci`` tier that every
run inside the workspace passed (``CardLockError``: the foreign runner asked for the
workspace lock even when given its own), and without the injector checkout 11 test files
failed collection (so the whole ``ci`` run) and ``asp regress`` failed its first step. This
test copies the tree to a temporary directory and runs the files of those three causes
there, in the ``ci`` tier's selection.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# a file of each cause: the card lock, the injector at import, `asp regress`
FILES = ("tests/test_foreign_repairs.py", "tests/test_bridge.py", "tests/test_flow.py")


def _runner():
    spec = importlib.util.spec_from_file_location("run_tests", ROOT / "scripts" /
                                                  "run_tests.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_tests"] = mod  # its dataclasses look their module up
    spec.loader.exec_module(mod)
    return mod


def _injector_importable() -> bool:
    return importlib.util.find_spec("torch_model_injector") is not None


_CACHES = shutil.ignore_patterns(".git", "__pycache__", "*.pyc", ".pytest_cache",
                                 ".ruff_cache", "*.egg-info")


def _not_copied(directory: str, names: list[str]) -> set[str]:
    """Caches anywhere; the run outputs ``build/`` and ``results/`` at the top only. Until
    2026-11-26 ``results`` was dropped at every level, the package ``agentsparse/results``
    with it: the copy imported it from the original tree through the editable install of
    the environment running the test, and failed where the package is installed as a copy
    (the merge tier's hosted phase)."""
    out = set(_CACHES(directory, names))
    if Path(directory) == ROOT:
        out |= {n for n in names if n in ("build", "results")}
    return out


def test_the_copy_keeps_the_packages_named_like_run_outputs():
    kept = _not_copied(str(ROOT / "agentsparse"), ["results", "build", "__pycache__"])
    assert kept == {"__pycache__"}
    assert _not_copied(str(ROOT), ["results", "build", "agentsparse"]) == {"results", "build"}


def test_a_copy_with_nothing_around_it_passes_the_ci_selection(tmp_path):
    rt = _runner()
    clone = tmp_path / "clone" / "agentsparse"
    if any((p / ".card.lock").exists() for p in clone.parents):
        pytest.skip(f"a .card.lock above {tmp_path}: this host's temporary directory sits "
                    "inside a workspace, so the copy is not outside one")
    shutil.copytree(ROOT, clone, ignore=_not_copied)
    home, elsewhere, tmp = tmp_path / "home", tmp_path / "elsewhere", tmp_path / "t"
    for d in (home, elsewhere, tmp):
        d.mkdir()
    # only what a fresh shell on a bare runner has: no AGENTSPARSE_SITE (and no site file
    # in the empty home), no ASP_INJECTOR, no ASP_CARD_LOCK, no tool on PATH
    env = {"HOME": str(home), "PATH": rt.sanitized_path(os.environ.get("PATH", "")),
           "LANG": os.environ.get("LANG", "C.UTF-8"), "PYTHONPATH": str(clone),
           "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(tmp)}
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
         "-m", rt.CI_EXPR, f"--basetemp={tmp_path / 'bt'}", "--rootdir", str(clone),
         *(str(clone / f) for f in FILES)],
        cwd=elsewhere, env=env, capture_output=True, text=True, timeout=240)
    tail = out.stdout[-3000:] + out.stderr[-2000:]
    assert out.returncode == 0, tail
    last = out.stdout.strip().splitlines()[-1]
    assert " passed" in last and "failed" not in last and "error" not in last, tail
    if not _injector_importable():  # the file that needs it at import says so, and why
        assert "SKIPPED [1]" in out.stdout and "needs the torch-model-injector" in \
            out.stdout, tail
    # nothing of the run landed in the copy's tree or the working directory
    assert not list(elsewhere.iterdir())
