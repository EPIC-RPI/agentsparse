"""The suite-wide guards of tests/conftest.py: the working
directory comes back after every test, and a test without the ``vendor`` marker cannot
launch a vendor tool."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


def _guards():
    return sys.modules["asp_suite_conftest"]  # tests/conftest.py (its SUITE_CONFTEST)


INNER = """import os

LEFT = {}


def test_moves(tmp_path):
    LEFT["cwd"] = os.getcwd()
    os.chdir(tmp_path)  # as cli.main(["-C", ...]) does, never restored here
    LEFT["moved"] = str(tmp_path)


def test_starts_where_the_last_one_did():
    assert os.getcwd() == LEFT["cwd"] != LEFT["moved"]
"""


def test_the_working_directory_comes_back_after_a_test(tmp_path):
    """Two tests in order under this suite's conftest: the second starts in the directory
    the first started in, not where the first left the process (the leak that made
    test_foreign_xclbin.py fail after test_migrate_records_v1.py)."""
    (tmp_path / "conftest.py").write_text(Path(_guards().__file__).read_text())
    (tmp_path / "test_inner.py").write_text(INNER)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ASP_TEST_", "PYTEST"))}
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          "-p", "no:randomly", "test_inner.py"], cwd=tmp_path,
                         capture_output=True, text=True, env=env, timeout=120)
    assert "2 passed" in out.stdout, out.stdout[-2000:] + out.stderr[-2000:]


def test_an_unmarked_test_cannot_launch_a_vendor_tool(tmp_path, monkeypatch):
    """The launch is blocked, the test is failed even if code caught it, and the audit
    records the attempt (code that turned it into a skip once left no trace). The
    audit goes to this test's own file: the attempt here is the test's, not a finding."""
    import json

    guards = _guards()
    assert guards.AUDITED["xclbinutil"] == "vendor"
    audit = tmp_path / "audit.jsonl"
    monkeypatch.setenv(guards.AUDIT_ENV, str(audit))
    try:
        with pytest.raises(guards.VendorLaunchError, match="vendor tool xclbinutil"):
            subprocess.run(["xclbinutil", "--info", "--input", "x.xclbin"],
                           capture_output=True, env={**os.environ, "PATH": str(tmp_path)})
        assert guards._current.get("vendor")  # the test is failed even if code caught it
    finally:
        guards._current.pop("vendor", None)  # this test asked for it
    rows = [json.loads(ln) for ln in audit.read_text().splitlines()]
    assert [(r["tool"], r.get("blocked")) for r in rows] == [("xclbinutil", True)]


def test_a_version_probe_and_a_stand_in_are_not_launches(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake = bin_dir / "vivado"
    fake.write_text("#!/bin/sh\necho stand-in\n")
    fake.chmod(0o755)
    env = {**os.environ, "PATH": f"{bin_dir}:{os.environ.get('PATH', '')}"}
    out = subprocess.run(["vivado", "-mode", "batch"], capture_output=True, text=True,
                         env=env)
    assert out.stdout.strip() == "stand-in"
    assert not _guards()._current.get("vendor")
    # a stand-in by where it lives: the temporary directory, or a --basetemp elsewhere
    assert any(Path(fake).resolve().is_relative_to(r) for r in _guards()._STAND_IN_ROOTS)


STAND_IN = """import os, subprocess


def test_runs_its_stand_in(tmp_path):
    fake = tmp_path / "vivado"
    fake.write_text("#!/bin/sh\\necho stand-in\\n")
    fake.chmod(0o755)
    out = subprocess.run([str(fake), "-mode", "batch"], capture_output=True, text=True)
    assert out.stdout.strip() == "stand-in"
"""


def test_a_stand_in_under_a_basetemp_outside_the_temporary_directory_is_one(tmp_path):
    """``pytest --basetemp=DIR`` with DIR outside ``$TMPDIR``: a test's stand-in Vivado
    under its ``tmp_path`` is still a stand-in (before 2026-11-26 the guard took it for the
    real tool and failed the test: 11 tests of a ci-selection run with such a basetemp)."""
    (tmp_path / "conftest.py").write_text(Path(_guards().__file__).read_text())
    (tmp_path / "test_inner.py").write_text(STAND_IN)
    tmpdir, basetemp = tmp_path / "t", tmp_path / "bt"
    tmpdir.mkdir()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ASP_TEST_", "PYTEST"))}
    env["TMPDIR"] = str(tmpdir)
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          "-p", "no:randomly", f"--basetemp={basetemp}", "test_inner.py"],
                         cwd=tmp_path, capture_output=True, text=True, env=env, timeout=120)
    assert "1 passed" in out.stdout, out.stdout[-2000:] + out.stderr[-2000:]



LEAKS = """import os


def test_exports(monkeypatch):
    os.environ["ASP_ST_PARAMS"] = '{"n": 3}'  # as harness/stream/host/run_point.main does
    os.environ["ASP_TEST_LEAK_PROBE"] = "1"   # a variable nobody had before


def test_after_it():
    assert os.environ.get("ASP_ST_PARAMS") == os.environ.get("ASP_TEST_OUTER_ST")
    assert "ASP_TEST_LEAK_PROBE" not in os.environ
"""


def test_a_variable_a_test_exports_is_gone_after_it(tmp_path):
    """Not only ASP_ROLE, ASP_VARIANT and ASP_MP_MEMORY: any variable a test (or an entry
    point it calls in-process) sets or changes is put back after it (the stream host's main
    left ASP_ST_PARAMS for every later test of a whole-tree run). Two tests in order under
    this suite's conftest, in their own session, so the check needs no other test here."""
    (tmp_path / "conftest.py").write_text(Path(_guards().__file__).read_text())
    (tmp_path / "test_inner.py").write_text(LEAKS)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("ASP_TEST_", "PYTEST"))}
    env["ASP_ST_PARAMS"] = env["ASP_TEST_OUTER_ST"] = '{"n": 8}'  # a value to come back to
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                          "-p", "no:randomly", "test_inner.py"], cwd=tmp_path,
                         capture_output=True, text=True, env=env, timeout=120)
    assert "2 passed" in out.stdout, out.stdout[-2000:] + out.stderr[-2000:]
