"""The `asp` entry point: every subcommand is wired, and the parser builds without NumPy."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from agentsparse import cli

ROOT = Path(cli.__file__).resolve().parents[1]


def _help(capsys, *argv: str) -> str:
    with pytest.raises(SystemExit) as exc:
        cli.main([*argv, "--help"])
    assert exc.value.code == 0
    return capsys.readouterr().out


def test_replay_commands_are_wired(capsys):
    out = _help(capsys, "replay")
    for name in ("cells", "characterize", "synthetic", "run", "table"):
        assert name in out
    assert "replay" in _help(capsys)


def test_replay_cells_runs_from_asp(capsys):
    assert cli.main(["replay", "cells"]) == 0
    assert "mul_exact" in capsys.readouterr().out


def test_parser_builds_without_numpy():
    """`asp --help` must work on a host without NumPy: subcommand registration imports
    nothing heavy; handlers import what they need when they run."""
    script = textwrap.dedent("""
        import sys

        class Blocker:
            def find_spec(self, name, path=None, target=None):
                if name == "numpy" or name.startswith("numpy."):
                    raise ImportError("numpy blocked by the test")
                return None

        sys.meta_path.insert(0, Blocker())
        from agentsparse import cli
        parser = cli.build_parser()
        names = parser._subparsers._group_actions[0].choices
        assert "numpy" not in sys.modules
        print(" ".join(sorted(names)))
    """)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH",
                                                                                  "")]))
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True,
                          env=env, cwd=ROOT, timeout=120)
    assert proc.returncode == 0, proc.stderr
    names = proc.stdout.split()
    for name in ("bridge", "replay", "lint", "harness", "deploy", "results", "regress"):
        assert name in names


def test_bridge_names_still_resolve():
    """The lazy bridge package keeps its public names (and `spec` is the function)."""
    from agentsparse import bridge

    assert callable(bridge.spec) and not isinstance(bridge.spec, type(sys))
    assert bridge.load.__module__ == "agentsparse.bridge.capture"
    assert bridge.quantize.__module__ == "agentsparse.bridge.quant"
    with pytest.raises(AttributeError):
        bridge.no_such_name  # noqa: B018
