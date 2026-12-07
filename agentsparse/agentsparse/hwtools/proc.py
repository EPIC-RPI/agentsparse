"""Child processes that cannot outlive their time limit or the tool that started them.

A simulation is ``make`` -> ``verilator``/``g++`` -> ``Vtop``. Killing ``make`` (what
``subprocess.run(timeout=...)`` does) leaves ``Vtop`` running with parent 1, and a
testbench waiting for an edge that never comes then spins at 100 % CPU for days (26 such
processes were found on 2026-11-22, left by ``asp mutate`` and a pytest testbench).
Every simulation the framework launches goes through :func:`run` or :func:`popen`:

- the command runs under GNU ``timeout -k`` (coreutils): a wall-clock limit that holds
  even when the Python parent is killed with SIGKILL, and that kills the command's whole
  process group (``timeout`` signals its group, so ``Vtop`` goes too);
- it runs in its own session and process group, and the whole group is killed when the
  limit passes, when the waiting call raises (an error, a test's own timeout,
  ``KeyboardInterrupt``), when the command returns (what it left running in its group goes
  with it) and when this process exits or receives SIGTERM.

Without ``timeout`` on the host the group is still killed from here; only a SIGKILL of the
parent then leaves the child unbounded.
"""

from __future__ import annotations

import atexit
import contextlib
import math
import os
import shutil
import signal
import subprocess
import threading
from collections.abc import Sequence
from typing import Any

KILL_AFTER_S = 10  # SIGKILL this long after the SIGTERM ``timeout`` sends at the limit
TIMEOUT_EXIT = 124  # GNU timeout's exit code when the limit passed

_LIVE: set[int] = set()  # process-group ids of children still running
_LOCK = threading.Lock()
_handlers_installed = False


def wrap(cmd: Sequence[str], timeout: float | None) -> list[str]:
    """``cmd`` under ``timeout -k KILL_AFTER_S <timeout>`` (unchanged when ``timeout`` is
    None or GNU timeout is absent)."""
    exe = shutil.which("timeout")
    if timeout is None or exe is None:
        return list(cmd)
    return [exe, "-k", str(KILL_AFTER_S), str(max(1, math.ceil(timeout))), *cmd]


def kill_group(proc: subprocess.Popen[Any]) -> None:
    """SIGKILL the process group of ``proc`` (its own, see :func:`popen`) and reap it,
    also when ``proc`` itself has already exited: a process it started that is still in
    the group (a simulator a flow script left running, its output sent elsewhere) is
    killed with it. Linux keeps a group's id reserved while any member lives, so the
    signal reaches only those; an empty group's id is free, and the signal (sent right
    after the wait) then finds nothing (ESRCH, ignored). A job the command started in the
    background (``&``, ``nohup``) ends here too; one meant to outlive it starts its own
    session (``setsid``), which no group signal reaches."""
    with contextlib.suppress(OSError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(Exception):
        proc.wait(timeout=30)
    with _LOCK:
        _LIVE.discard(proc.pid)


def kill_all() -> None:
    """SIGKILL every process group started here that is still registered."""
    with _LOCK:
        groups = list(_LIVE)
        _LIVE.clear()
    for pgid in groups:
        with contextlib.suppress(OSError):
            os.killpg(pgid, signal.SIGKILL)


def _on_sigterm(signum: int, frame: Any) -> None:
    kill_all()
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    os.kill(os.getpid(), signal.SIGTERM)


def _install_handlers() -> None:
    global _handlers_installed
    if _handlers_installed:
        return
    _handlers_installed = True
    atexit.register(kill_all)
    # SIGTERM's default action ends Python without running atexit; take it over only when
    # nobody else has (a test runner or a tool with its own handler keeps it)
    if (threading.current_thread() is threading.main_thread()
            and signal.getsignal(signal.SIGTERM) in (signal.SIG_DFL, None)):
        with contextlib.suppress(ValueError):
            signal.signal(signal.SIGTERM, _on_sigterm)


def popen(cmd: Sequence[str], *, timeout: float | None, **kw: Any) -> subprocess.Popen[Any]:
    """``subprocess.Popen`` of ``cmd`` under a wall-clock limit (:func:`wrap`), in its own
    session and process group, registered so that this process's exit kills it. The
    caller waits for it and calls :func:`kill_group` in a ``finally``."""
    _install_handlers()
    kw.setdefault("start_new_session", True)
    proc = subprocess.Popen(wrap(cmd, timeout), **kw)
    with _LOCK:
        _LIVE.add(proc.pid)
    return proc


def timed_out(returncode: int | None) -> bool:
    """The command was stopped at its limit by ``timeout`` (exit 124, or 137 after the
    SIGKILL that follows)."""
    return returncode in (TIMEOUT_EXIT, 128 + signal.SIGKILL, -signal.SIGKILL)


def run(cmd: Sequence[str], *, timeout: float, input: str | None = None,
        **kw: Any) -> subprocess.CompletedProcess[Any]:
    """``subprocess.run(cmd, timeout=timeout, capture_output=True, text=True, ...)`` that
    kills the whole process group, not only the direct child, whenever it returns early
    (``subprocess.TimeoutExpired`` at the limit, or any exception while waiting)."""
    kw.setdefault("stdout", subprocess.PIPE)
    kw.setdefault("stderr", subprocess.PIPE)
    kw.setdefault("text", True)
    if input is not None:
        kw["stdin"] = subprocess.PIPE
    proc = popen(cmd, timeout=timeout + 5, **kw)  # the in-process limit acts first
    try:
        out, err = proc.communicate(input=input, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        kill_group(proc)
        raise subprocess.TimeoutExpired(cmd, timeout, exc.output, exc.stderr) from None
    except BaseException:
        kill_group(proc)
        raise
    kill_group(proc)  # reaped: unregisters it
    return subprocess.CompletedProcess(list(cmd), proc.returncode, out, err)
