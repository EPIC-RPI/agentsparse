"""A named card lock never bypasses the workspace lock.

On a host with a workspace card lock W, a card user given another lock file F
(``asp xclbin run --lock F``, a runtime session's ``lock_path``, ``asp deploy run --lock
F``) used to take F alone: it excluded none of W's users, so two sessions could drive the
one card at once. It now takes W first and then F (``runtime.card.card_locks``); a host
without a workspace lock takes F alone, as before. Each test here runs two processes on
lock files in a temporary directory: no card, no XRT.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

from agentsparse.foreign import runner
from agentsparse.harness import cli as hcli
from agentsparse.runtime import card as rcard

ROOT = Path(__file__).resolve().parents[1]

# The other process: takes a lock the way a card user does, says "held", keeps it until
# its stdin closes. argv: mode (cardlock: the foreign runner's CardLock with a named lock
# or none; flock: one file, as a shell under `flock FILE` would), path, and "1" for a
# host without a workspace lock.
HOLDER = """
import sys
from agentsparse.runtime import card
mode, path, no_ws = sys.argv[1], sys.argv[2], sys.argv[3] == "1"
if no_ws:
    def none():
        raise card.CardLockError("this host has no workspace lock")
    card.default_lock_path = none
if mode == "cardlock":
    from agentsparse.foreign.runner import CardLock
    held = CardLock(path or None, 30.0).__enter__().held
else:
    card.take_lock(path, 30.0)
    held = path
print("held", held, flush=True)
sys.stdin.read()
"""


class Holder:
    """The other process, holding its lock(s) from ``__enter__`` to ``__exit__``."""

    def __init__(self, tmp: Path, mode: str, path: str | Path | None, no_ws: bool) -> None:
        script = tmp / "holder.py"
        script.write_text(HOLDER)
        env = {k: v for k, v in os.environ.items() if k != runner.LOCK_HELD_ENV}
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT), env.get("PYTHONPATH", "")])
        self.cmd = [sys.executable, str(script), mode, str(path or ""), "1" if no_ws else "0"]
        self.env = env

    def __enter__(self) -> Holder:
        self.proc = subprocess.Popen(self.cmd, env=self.env, stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, text=True)
        line = self.proc.stdout.readline()
        assert line.startswith("held"), line
        self.held = line.split(" ", 1)[1].strip()
        return self

    def __exit__(self, *exc: object) -> None:
        self.proc.stdin.close()
        self.proc.wait(30)


@pytest.fixture
def locks(tmp_path, monkeypatch):
    """W (this test's workspace lock, ``$ASP_CARD_LOCK``) and two named locks."""
    monkeypatch.delenv(runner.LOCK_HELD_ENV, raising=False)
    w = tmp_path / "workspace.lock"
    monkeypatch.setenv(rcard.CARD_LOCK_ENV, str(w))
    return w, tmp_path / "f1.lock", tmp_path / "f2.lock"


@pytest.fixture
def no_workspace(monkeypatch):
    """A host without a workspace lock (no variable, no site key, no ``.card.lock``)."""
    def none():
        raise rcard.CardLockError("this host has no workspace lock")

    monkeypatch.delenv(rcard.CARD_LOCK_ENV, raising=False)
    monkeypatch.setattr(rcard, "default_lock_path", none)


def refused(named: Path | None) -> str:
    """The message of a CardLock that could not be taken within 0.6 s."""
    t0 = time.monotonic()
    with pytest.raises(runner.RunError, match="still held") as e, runner.CardLock(
            str(named) if named else None, 0.6):
        pass
    assert time.monotonic() - t0 < 5
    return str(e.value)


def free(path: Path) -> bool:
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o664)
    try:
        import fcntl

        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        os.close(fd)


# ── the order and the configurations ──────────────────────────────────────────────────


def test_a_named_lock_comes_after_the_workspace_lock(locks, tmp_path):
    w, f1, _ = locks
    assert rcard.card_locks(str(f1)) == [str(w), str(f1)]
    assert rcard.card_locks(None) == [str(w)]
    assert rcard.card_locks(str(w)) == [str(w)]  # the workspace lock named: once
    link = tmp_path / "link.lock"
    w.touch()
    link.symlink_to(w)
    assert rcard.card_locks(str(link)) == [str(link)]  # the same file through a link


def test_without_a_workspace_lock_a_named_lock_is_alone(locks, no_workspace):
    _, f1, _ = locks
    assert rcard.card_locks(str(f1)) == [str(f1)]
    with pytest.raises(rcard.CardLockError):
        rcard.card_locks(None)


# ── asp xclbin run (foreign/runner.py CardLock), two processes ────────────────────────


def test_a_named_lock_waits_for_a_shell_under_the_workspace_lock(locks, tmp_path):
    """The workspace rule's own user (``flock W <card command>``) excludes ``--lock F``."""
    w, f1, _ = locks
    with Holder(tmp_path, "flock", w, no_ws=False):
        assert str(w) in refused(f1)
        assert free(f1)  # nothing is left held by the refused attempt
    with runner.CardLock(str(f1), 5.0) as lk:
        assert lk.held == f"taken: the workspace card lock and {f1}"
        assert not free(w) and not free(f1)
    assert free(w) and free(f1)


def test_a_workspace_user_waits_for_a_run_under_a_named_lock(locks, tmp_path):
    w, f1, _ = locks
    with Holder(tmp_path, "cardlock", f1, no_ws=False) as h:
        assert h.held == f"taken: the workspace card lock and {f1}"
        assert str(w) in refused(None)


def test_two_runs_under_different_named_locks_exclude_each_other(locks, tmp_path):
    _, f1, f2 = locks
    with Holder(tmp_path, "cardlock", f1, no_ws=False):
        refused(f2)
        assert free(f2)


def test_a_failed_second_lock_gives_the_first_back(locks, tmp_path):
    """W taken, F held by another (an old-style ``flock F`` user): the attempt times out
    and W is free again, not kept by the refused run."""
    w, f1, _ = locks
    with Holder(tmp_path, "flock", f1, no_ws=False):
        assert str(f1) in refused(f1)
        assert free(w)


def test_without_a_workspace_lock_named_locks_behave_as_before(locks, no_workspace,
                                                               tmp_path):
    """The same named lock excludes; different ones do not (there is nothing shared)."""
    _, f1, f2 = locks
    with Holder(tmp_path, "cardlock", f1, no_ws=True) as h:
        assert h.held == f"taken: {f1}"
        assert str(f1) in refused(f1)
        with runner.CardLock(str(f2), 1.0) as lk:
            assert lk.held == f"taken: {f2}"


def test_held_by_the_caller_means_the_workspace_lock_only(locks, monkeypatch):
    """``ASP_CARD_LOCK_HELD=1`` has one meaning: the caller holds W, so W is not
    taken and a named F still is; with no lock named, nothing is taken."""
    w, f1, _ = locks
    monkeypatch.setenv(runner.LOCK_HELD_ENV, "1")
    with runner.CardLock(str(f1), 1.0) as lk:
        assert free(w) and not free(f1)
        assert lk.held == (f"taken: {f1}; the workspace card lock not taken: "
                           f"{runner.LOCK_HELD_ENV}=1 (a parent holds it)")
    with runner.CardLock(None, 1.0) as lk:
        assert free(w) and lk.held == f"not taken: {runner.LOCK_HELD_ENV}=1 (a parent holds it)"
    assert free(f1)


@pytest.mark.parametrize("value", ["0", "no", "", "true", "yes"])
def test_only_the_value_1_says_the_caller_holds_the_lock(locks, monkeypatch, value):
    """``ASP_CARD_LOCK_HELD=0`` (meant as "not held") made every runtime
    session open the card with no lock at all; the runtime and the deploy shell read any
    value as true, ``asp xclbin run`` only ``1``. Every path reads only ``1`` now."""
    w, f1, _ = locks
    monkeypatch.setenv(runner.LOCK_HELD_ENV, value)
    assert not rcard.lock_held_by_caller()
    both = [str(w), str(f1)]
    assert runner.CardLock(str(f1), 1.0).paths == both
    assert list(rcard._Card._lock_files(True, str(f1))) == [os.path.realpath(p) for p in both]
    assert list(rcard._Card._lock_files(True, None)) == [os.path.realpath(w)]
    assert rcard.flock_prefix(str(f1))[5::6] == both  # the paths of the flock commands
    monkeypatch.setenv(runner.LOCK_HELD_ENV, "1")
    assert rcard._Card._lock_files(True, None) == ()
    assert list(rcard._Card._lock_files(True, str(f1))) == [os.path.realpath(f1)]
    assert rcard.flock_prefix(str(f1))[5::6] == [str(f1)]


# ── a parent that already holds the lock ─────────────────────────────────────────────

# The parent: takes FILE's flock, runs the child code given, passes its output through.
PARENT = """
import fcntl, os, subprocess, sys
fd = os.open(sys.argv[1], os.O_RDWR | os.O_CREAT, 0o664)
fcntl.flock(fd, fcntl.LOCK_EX)
proc = subprocess.run([sys.executable, "-c", sys.argv[2]], capture_output=True, text=True)
sys.stdout.write(proc.stdout + proc.stderr)
sys.exit(proc.returncode)
"""


def under_parent(holding: Path, child: str, env: dict[str, str] | None = None
                 ) -> subprocess.CompletedProcess[str]:
    """Run ``child`` (Python) in a child of a process that holds ``holding``'s flock, as
    ``flock W <command>`` does."""
    full = dict(os.environ, **(env or {}))
    full["PYTHONPATH"] = os.pathsep.join([str(ROOT), full.get("PYTHONPATH", "")])
    return subprocess.run([sys.executable, "-c", PARENT, str(holding), child], env=full,
                          capture_output=True, text=True, timeout=60)


CHILD_RUN = """
import time
from agentsparse.foreign import runner
t0 = time.monotonic()
try:
    with runner.CardLock({f!r}, 20.0) as lk:
        print("HELD", lk.held)
except runner.RunError as exc:
    print("REFUSED", round(time.monotonic() - t0, 1), exc)
"""


def test_a_run_under_a_parent_holding_the_workspace_lock_is_refused_at_once(locks):
    """``flock W asp xclbin run --lock F`` waited on its own parent until the timeout. It is
    refused at once, the message naming ASP_CARD_LOCK_HELD=1; with it exported, F alone is
    taken and the run goes on."""
    w, f1, _ = locks
    out = under_parent(w, CHILD_RUN.format(f=str(f1)))
    assert out.stdout.startswith("REFUSED"), out.stdout
    secs = float(out.stdout.split()[1])
    assert secs < 5 and f"{runner.LOCK_HELD_ENV}=1" in out.stdout and "a parent" in out.stdout
    assert len(out.stdout.strip().splitlines()) == 1  # one line
    out = under_parent(w, CHILD_RUN.format(f=str(f1)), {runner.LOCK_HELD_ENV: "1"})
    assert out.stdout.startswith(f"HELD taken: {f1}"), out.stdout


def test_a_named_lock_a_parent_holds_is_refused_too(locks):
    _, f1, _ = locks
    out = under_parent(f1, CHILD_RUN.format(f=str(f1)), {runner.LOCK_HELD_ENV: "1"})
    assert out.stdout.startswith("REFUSED") and "do not run the command under flock" in \
        out.stdout, out.stdout


def test_the_deploy_shell_under_a_parent_holding_the_workspace_lock_stops_at_once(locks):
    w, f1, _ = locks
    child = ("from agentsparse.harness import cli\n"
             f"print(cli.card_lock_shell({str(f1)!r}, 'echo ran', 5.0))\n")
    out = under_parent(w, child)
    assert out.returncode != 0 and "asp deploy run: card lock" in out.stdout and \
        f"{runner.LOCK_HELD_ENV}=1" in out.stdout, out.stdout
    out = under_parent(w, child, {runner.LOCK_HELD_ENV: "1"})
    assert out.returncode == 0 and str(w) not in out.stdout and str(f1) in out.stdout


# ── asp deploy run --lock F (memory-path and stream harnesses: a flock'd shell) ───────


def _flock(path: Path, secs: str = "600") -> list[str]:
    return ["flock", "-w", secs, "-E", str(rcard.LOCK_WAIT_EXIT), str(path)]


def test_the_deploy_shell_takes_the_workspace_lock_first(locks, monkeypatch):
    w, f1, _ = locks
    assert rcard.flock_prefix(str(f1)) == _flock(w) + _flock(f1)
    assert rcard.flock_prefix(str(w)) == _flock(w)
    shell = hcli.card_lock_shell(str(f1), "echo ran", 30.0)
    assert shell == (f"exec flock -w 30 -E {rcard.LOCK_WAIT_EXIT} {w} "
                     f"flock -w 30 -E {rcard.LOCK_WAIT_EXIT} {f1} bash -c 'echo ran'")
    monkeypatch.setenv(runner.LOCK_HELD_ENV, "1")  # the caller holds W: F alone
    assert rcard.flock_prefix(str(f1)) == _flock(f1)
    assert hcli.card_lock_shell(str(w), "echo ran") == "echo ran"  # nothing left to take


def test_the_deploy_shell_without_a_workspace_lock_takes_the_named_one(locks, no_workspace):
    _, f1, _ = locks
    assert rcard.flock_prefix(str(f1)) == _flock(f1)


@pytest.mark.skipif(shutil.which("flock") is None, reason="no flock command (util-linux)")
def test_the_deploy_shell_wait_is_bounded(locks, tmp_path):
    """The shell's flocks had no -w, so a held lock kept each point
    waiting until the point's own timeout (600 s by default). The wait is --lock-timeout;
    the shell then exits LOCK_WAIT_EXIT and the point's note names the holder."""
    import argparse

    w, f1, _ = locks
    shell = hcli.card_lock_shell(str(f1), f"echo ran > {tmp_path / 'ran'}", 1.0)
    with Holder(tmp_path, "flock", w, no_ws=False):
        t0 = time.monotonic()
        proc = subprocess.run(["bash", "-c", shell], timeout=30)
        assert proc.returncode == rcard.LOCK_WAIT_EXIT and time.monotonic() - t0 < 10
        assert not (tmp_path / "ran").exists()
        note = hcli.card_lock_note(argparse.Namespace(lock=str(f1), lock_timeout=1.0), proc)
        assert "not taken within 1 s" in note and str(w) in note and "pid " in note


@pytest.mark.skipif(shutil.which("flock") is None, reason="no flock command (util-linux)")
def test_the_deploy_shell_waits_for_a_workspace_user(locks, tmp_path):
    """Two processes: the shell ``asp deploy run --lock F`` starts per point does not run
    while a workspace user holds W, and runs once W is free."""
    w, f1, _ = locks
    shell = hcli.card_lock_shell(str(f1), f"echo ran > {tmp_path / 'ran'}")
    with Holder(tmp_path, "cardlock", None, no_ws=False):
        proc = subprocess.Popen(["bash", "-c", shell], start_new_session=True)
        time.sleep(1.0)
        assert proc.poll() is None and not (tmp_path / "ran").exists()  # waiting on W
    assert proc.wait(10) == 0 and (tmp_path / "ran").read_text() == "ran\n"


# ── release ───────────────────────────────────────────────────────────────────────────


def test_every_lock_is_released_when_one_release_raises(locks, monkeypatch):
    """The unlock loop stopped at the first release that raised, leaving W held. Every lock
    is released and closed, and the first error is raised afterwards."""
    import fcntl

    w, f1, _ = locks
    fds, _ = rcard.take_locks([str(w), str(f1)], 1.0)
    real = fcntl.flock
    bad = fds[-1]  # F's, released first

    def flaky(fd, op):
        if fd == bad and op == fcntl.LOCK_UN:
            raise OSError("unlock failed (test)")
        return real(fd, op)

    monkeypatch.setattr(rcard.fcntl, "flock", flaky)
    with pytest.raises(OSError, match="unlock failed"):
        rcard.release_locks(fds)
    monkeypatch.setattr(rcard.fcntl, "flock", real)
    assert free(w) and free(f1)  # F's descriptor closed all the same
    for fd in fds:
        with pytest.raises(OSError):
            os.fstat(fd)
