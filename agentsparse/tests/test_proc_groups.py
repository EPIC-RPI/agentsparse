"""No simulation outlives its limit or the tool that started it (hwtools.proc).

Found 2026-11-22: 26 ``Vtop`` processes with parent 1 spinning for 2.5 days, left by
``asp mutate`` and a pytest testbench. ``subprocess.run(timeout=...)`` kills ``make`` and
leaves its child running; a run in its own session also survives an interrupted parent.
Each test starts a command whose grandchild would run for minutes and asserts that no
process carrying the test's token is left afterwards."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import pytest

from agentsparse.flow import rtl
from agentsparse.harness.lib import cocotb_run
from agentsparse.hwtools import proc

FIX = Path(__file__).parent / "fixtures" / "hang"
PKG = Path(__file__).resolve().parents[1]


def _survivors(token: str) -> list[int]:
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == os.getpid():
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if token in cmd and "pytest" not in cmd:
            out.append(int(d.name))
    return out


def _gone(token: str, within: float) -> list[int]:
    end = time.monotonic() + within
    while time.monotonic() < end:
        if not _survivors(token):
            return []
        time.sleep(0.2)
    left = _survivors(token)
    for pid in left:  # never leave them behind, even when the test fails
        os.kill(pid, signal.SIGKILL)
    return left


def _spawner(token: str) -> list[str]:
    """A shell whose child (the grandchild of the caller) sleeps for five minutes."""
    return ["sh", "-c", f'"{sys.executable}" -c "import time; time.sleep(300)" {token} & wait']


def test_run_kills_the_grandchild_at_the_limit():
    token = f"asp-proc-{uuid.uuid4().hex}"
    with pytest.raises(subprocess.TimeoutExpired):
        proc.run(_spawner(token), timeout=1)
    assert _gone(token, 5) == []


def _leaver(token: str) -> list[str]:
    """A shell that starts a five-minute child with its output elsewhere and exits at once:
    the child stays in the group after the command has returned."""
    return ["sh", "-c", f'"{sys.executable}" -c "import time; time.sleep(300)" {token} '
            ">/dev/null 2>&1 </dev/null & echo started"]


def test_a_command_that_returns_leaves_no_process_of_its_group():
    """asp slots run around a flow script: the script returned and a simulator it started
    ran on, orphaned (the group was killed only while its leader was alive)."""
    token = f"asp-proc-{uuid.uuid4().hex}"
    r = proc.run(_leaver(token), timeout=60)
    assert r.returncode == 0 and "started" in r.stdout
    assert _gone(token, 5) == []


def test_watched_run_kills_the_group_when_the_wait_is_interrupted(monkeypatch):
    token = f"asp-proc-{uuid.uuid4().hex}"
    calls = {"n": 0}
    real_wait = subprocess.Popen.wait

    def interrupted(self, timeout=None):
        calls["n"] += 1
        if calls["n"] == 2:  # the parent is interrupted while it waits
            raise KeyboardInterrupt
        return real_wait(self, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", interrupted)
    with pytest.raises(KeyboardInterrupt):
        rtl._run_watched(_spawner(token), Path.cwd(), dict(os.environ), 60, None, "t",
                         heartbeat_s=0.3)
    monkeypatch.undo()
    assert _gone(token, 5) == []


@pytest.mark.parametrize("how", [signal.SIGTERM, signal.SIGKILL], ids=["term", "kill"])
def test_no_child_survives_a_killed_parent(how, tmp_path):
    """SIGTERM: the parent kills its groups at once. SIGKILL: nothing in the parent runs;
    GNU timeout, the wrapper of every command, still ends the group at its limit."""
    token = f"asp-proc-{uuid.uuid4().hex}"
    script = tmp_path / "parent.py"
    script.write_text("import sys\nfrom agentsparse.hwtools import proc\n"
                      f"proc.run({_spawner(token)!r}, timeout=2)\n")
    env = {**os.environ, "PYTHONPATH": str(PKG)}
    parent = subprocess.Popen([sys.executable, str(script)], env=env)
    end = time.monotonic() + 20
    while not _survivors(token) and time.monotonic() < end:
        time.sleep(0.1)
    assert _survivors(token), "the grandchild never started"
    parent.send_signal(how)
    parent.wait(timeout=30)
    assert _gone(token, 2 + 5 + proc.KILL_AFTER_S + 5 if how == signal.SIGKILL else 5) == []


AVAILABLE, WHY = cocotb_run.available()


@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
def test_a_hanging_cocotb_testbench_leaves_no_vtop(tmp_path):
    """The testbench waits for an edge that never comes, so Vtop runs until killed."""
    out = cocotb_run.run(top="spin", sources=[FIX / "spin.sv"], test_module="test_spin",
                         test_dir=FIX, build_dir=tmp_path, timeout=45)
    assert out["ok"] is False and "timed out" in out["error"], out
    assert _gone(str(tmp_path), 5) == []


def test_a_mutant_that_hangs_counts_as_killed_by_timeout(tmp_path, monkeypatch):
    from agentsparse.verify import mutate

    src = tmp_path / "hw" / "rtl" / "m.sv"
    src.parent.mkdir(parents=True)
    src.write_text("module m; endmodule\n")
    seen = {}

    def hung(root, mod, srcs, inc, work, values, timeout=None, echo=None):
        seen["timeout"] = timeout
        return {"ok": False, "module": mod, "timed_out": True,
                "error": f"simulation of {mod} did not finish within {timeout} s"}

    monkeypatch.setattr(mutate.rtl, "run_cocotb", hung)
    m = mutate.Mutant(id="m0001", file="hw/rtl/m.sv", line=1, op="const", original="m",
                      replacement="m", start=7, end=8)
    out = mutate.run_mutant(tmp_path, m, [src], tmp_path, tmp_path / "mut", {}, ["m"], 77)
    assert (out.status, out.timed_out, seen["timeout"]) == ("killed", True, 77)
    assert "killed by timeout after 77 s" in out.detail
