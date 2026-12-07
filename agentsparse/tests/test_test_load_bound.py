"""The per-test bound of a CPU-bound tool run grows with the host's load (tests/conftest.py,
``load_scaled``). 2026-11-27: a formal proof of about 160 s on an idle host ran past the
merge tier's 300 s in gates run while several agents loaded the host, and passed alone."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap

from _bounds import load_scaled_extra


def test_the_bound_grows_by_the_load_per_cpu_up_to_the_tools_own():
    assert load_scaled_extra(300, 300, 1020, load=4, ncpu=8) == 0  # idle: the bound stands
    assert load_scaled_extra(300, 300, 1020, load=16, ncpu=8) == 300  # twice the CPUs
    assert load_scaled_extra(300, 300, 1020, load=80, ncpu=8) == 720  # capped by the tool's
    assert load_scaled_extra(300, 1020, 1020, load=80, ncpu=8) == 0


def test_a_marked_test_outlives_its_bound_on_a_loaded_host(tmp_path):
    """The hook: an unmarked test that outlives the bound fails; a marked one on a host
    whose load is above its CPUs is given the extra time (the load is faked)."""
    here = os.path.dirname(os.path.abspath(__file__))
    (tmp_path / "conftest.py").write_text(textwrap.dedent(f"""
        import importlib.util, os, sys
        sys.path.insert(0, {here!r})
        spec = importlib.util.spec_from_file_location("suite_conftest",
                                                      {os.path.join(here, "conftest.py")!r})
        suite = importlib.util.module_from_spec(spec)
        sys.modules["suite_conftest"] = suite
        spec.loader.exec_module(suite)
        pytest_runtest_call = suite.pytest_runtest_call  # the hook under test
        os.getloadavg = lambda: (0.0, 1000.0 * (os.cpu_count() or 1), 0.0)
        """))
    (tmp_path / "test_x.py").write_text(textwrap.dedent("""
        import time
        import pytest

        @pytest.mark.load_scaled(cap_s=30)
        def test_marked():
            time.sleep(2.5)

        def test_plain():
            time.sleep(2.5)
        """))
    env = {**os.environ, "ASP_TEST_TIMEOUT_S": "1"}
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                           "-W", "ignore::pytest.PytestUnknownMarkWarning", str(tmp_path)],
                          capture_output=True, text=True, env=env, cwd=tmp_path, timeout=120)
    out = proc.stdout + proc.stderr
    assert "1 failed, 1 passed" in out, out
    assert "test_plain" in out and "ran past 1 s" in out
