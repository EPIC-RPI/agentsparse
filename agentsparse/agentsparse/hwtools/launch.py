"""The one place the framework starts a program: every EDA tool, vendor tool, git, make
and child Python goes through a function here (``docs/tools.md`` lists who calls which).

Every launch gets, from :func:`run`:

- its own session and process group under a wall-clock limit (:mod:`.proc`): the whole
  group is killed at the limit or when the waiting call raises, so no ``Vtop``,
  ``vivado`` or ``yosys`` outlives the command that started it;
- the site environment (:func:`.site.subprocess_env`: ``path_prepend`` and ``env`` of
  ``site.json``) unless the caller passes its own ``env``;
- the binary from the site config, then the site ``PATH`` (:func:`find`);
- a :class:`Run` result that never raises for the three things a caller must handle:
  the tool is **missing** (``missing``: a gap, exit code 3 of the command, ``--strict``
  makes it a failure; :func:`gap_code`), it **timed out** (``timed_out``), or it could
  not be **started** (``error``). ``returncode`` is None in those three cases, so
  ``run.ok`` (exit 0) is False;
- with ``log=``, the command line and its whole output written to that file.

One function per tool keeps "where is Vivado started" one grep: :func:`vivado`,
:func:`vpp`, :func:`vitis_hls`, :func:`xsim`, :func:`yosys` (``asic=True``: the ASIC
yosys), :func:`verilator`, :func:`sby`, :func:`openroad`, :func:`sta`, :func:`git`,
:func:`make` (simulation makefiles), :func:`python`, :func:`shell`, :func:`program` (an
executable the flow built), and :func:`tool` for the rest (``xbutil``, ``xclbinutil``,
``dot``, ``netlistsvg``, ``verible_*``, ``g++``).
"""

from __future__ import annotations

import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import proc
from .site import subprocess_env, tool_path

DEFAULT_TIMEOUT_S = 3600.0
# A launch with no natural bound (a bitstream link, a whole sweep, a model evaluation)
# still gets one: two days, so a hung child cannot run for weeks.
LONG_TIMEOUT_S = 48 * 3600.0
GIT_TIMEOUT_S = 60.0
VERSION_TIMEOUT_S = 30.0
LOG_TAIL_LINES = 40
STDOUT = subprocess.STDOUT  # ``stderr=launch.STDOUT``: stderr into stdout (a log file)


@dataclass
class Run:
    """The result of one launch. ``returncode`` is None when the program did not run to
    an exit: ``missing`` (not found: a gap), ``timed_out``, ``error`` (could not be
    started), or ``stopped`` (ended by the caller's watchdog, :func:`watch`)."""

    tool: str
    cmd: list[str]
    returncode: int | None = None
    stdout: Any = ""  # str; bytes with ``text=False``
    stderr: Any = ""
    seconds: float = 0.0
    log: Path | None = None
    missing: bool = False
    timed_out: bool = False
    error: str | None = None
    timeout: float | None = None
    stopped: str | None = None  # why the caller's watchdog ended it (watch(stop=...))
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Ran and exited 0."""
        return self.returncode == 0

    @property
    def ran(self) -> bool:
        """The program started and exited by itself (whatever its exit code)."""
        return self.returncode is not None

    @property
    def output(self) -> str:
        return _text(self.stdout) + _text(self.stderr)

    def tail(self, lines: int = LOG_TAIL_LINES) -> str:
        return "\n".join(self.output.splitlines()[-lines:])

    def why(self) -> str:
        """One line: why the launch did not succeed ("" when it did)."""
        if self.missing:
            return self.error or f"{self.tool} not found (site config or PATH)"
        if self.timed_out:
            return f"{self.tool} timed out after {self.timeout:g} s"
        if self.stopped:
            return f"{self.tool} stopped: {self.stopped}"
        if self.error:
            return f"{self.tool} could not be started: {self.error}"
        if self.returncode not in (0, None):
            return f"{self.tool} exited {self.returncode}"
        return ""

    def check(self) -> Run:
        """``self`` when it exited 0; otherwise :class:`ToolError` with the reason and the
        output's tail."""
        if not self.ok:
            raise ToolError(f"{self.why()}: {shlex.join(self.cmd)}\n{self.tail(12)}")
        return self


class ToolError(RuntimeError):
    """A launch that had to succeed (:meth:`Run.check`) did not."""


def gap_code(run: Run, strict: bool = False) -> int | None:
    """The ``asp`` exit code a missing tool maps to (``agentsparse.exits``): 3 (a gap),
    or 1 with ``--strict``; None when the tool was found."""
    from agentsparse import exits

    if not run.missing:
        return None
    return exits.FAILED if strict else exits.GAPS


# ── locating ─────────────────────────────────────────────────────────────────────────


def find(name: str, *fallbacks: str) -> str | None:
    """The binary of tool ``name`` (site config ``tools.<name>``, then the site PATH),
    else of the first fallback name that resolves."""
    for n in (name, *fallbacks):
        path = tool_path(n)
        if path:
            return path
    return None


def _resolve(exe: str, env: Mapping[str, str] | None) -> str | None:
    """``exe`` as an executable path, or None when it is not one."""
    if os.sep in exe:
        return exe if os.path.isfile(exe) and os.access(exe, os.X_OK) else None
    path = (env or subprocess_env()).get("PATH")
    return shutil.which(exe, path=path)


def _missing(tool: str, cmd: list[str], why: str | None = None) -> Run:
    return Run(tool=tool, cmd=cmd, missing=True,
               error=why or f"{tool} not found (site config `tools.{tool}` or PATH)")


def _write_log(log: Path, r: Run, cwd: str | Path | None) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    head = f"$ {shlex.join(r.cmd)}\n# cwd {cwd or os.getcwd()}\n"
    tail = f"\n# {r.why() or 'exit 0'} ({r.seconds:.1f} s)\n"
    log.write_text(head + r.output + tail)


# ── launching ────────────────────────────────────────────────────────────────────────


def run(tool: str, args: Sequence[str | os.PathLike[str]], *, exe: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_S, cwd: str | Path | None = None,
        env: Mapping[str, str] | None = None, log: str | Path | None = None,
        input: str | None = None, stdout: Any = None, stderr: Any = None,
        text: bool = True) -> Run:
    """Start ``exe`` (default: tool ``tool`` from the site config or PATH) with ``args``
    and wait for it, under ``timeout`` seconds. Output is captured (``stdout`` /
    ``stderr`` may redirect it, e.g. to a file or ``subprocess.STDOUT``); ``env`` replaces
    the site environment when given."""
    env = dict(env) if env is not None else subprocess_env()
    binary = exe if exe is not None else find(tool)
    argv = [str(a) for a in args]
    if binary is None:
        return _missing(tool, [tool, *argv])
    resolved = _resolve(str(binary), env)
    cmd = [str(binary), *argv]
    if resolved is None:
        return _missing(tool, cmd, f"{tool} not found or not executable: {binary}")
    kw: dict[str, Any] = {"cwd": cwd, "env": env, "text": text}
    if stdout is not None:
        kw["stdout"] = stdout
    if stderr is not None:
        kw["stderr"] = stderr
    started = time.monotonic()
    r = Run(tool=tool, cmd=cmd, timeout=timeout)
    try:
        p = proc.run(cmd, timeout=timeout, input=input, **kw)
    except subprocess.TimeoutExpired as exc:
        r.timed_out = True
        r.stdout = _text(exc.output)
        r.stderr = _text(exc.stderr)
    except OSError as exc:
        r.error = str(exc)
    else:
        r.returncode = p.returncode
        if text:
            r.stdout, r.stderr = _text(p.stdout), _text(p.stderr)
        else:  # bytes as the program wrote them (``text=False``)
            r.stdout, r.stderr = p.stdout or b"", p.stderr or b""
        if proc.timed_out(p.returncode) and time.monotonic() - started >= timeout:
            r.timed_out, r.returncode = True, None
    r.seconds = round(time.monotonic() - started, 1)
    if log is not None:
        r.log = Path(log)
        _write_log(r.log, r, cwd)
    return r


def _text(data: Any) -> str:
    if data is None:
        return ""
    return data.decode(errors="replace") if isinstance(data, bytes) else str(data)


def popen(tool: str, args: Sequence[str | os.PathLike[str]], *, exe: str | None = None,
          timeout: float = DEFAULT_TIMEOUT_S, env: Mapping[str, str] | None = None,
          **kw: Any) -> subprocess.Popen[Any] | None:
    """A long-lived child (a pipe the caller reads, a server it talks to) in its own
    process group under ``timeout``; None when the tool is missing. The caller waits for
    it and calls :func:`.proc.kill_group` in a ``finally``."""
    env = dict(env) if env is not None else subprocess_env()
    binary = exe if exe is not None else find(tool)
    if binary is None or _resolve(str(binary), env) is None:
        return None
    return proc.popen([str(binary), *map(str, args)], timeout=timeout, env=env, **kw)


def watch(tool: str, args: Sequence[str | os.PathLike[str]], *, exe: str | None = None,
          timeout: float, cwd: str | Path | None = None,
          env: Mapping[str, str] | None = None,
          on_line: Callable[[str], None] | None = None,
          heartbeat: Callable[[float], None] | None = None,
          heartbeat_s: float = 60.0, log: str | Path | None = None,
          stop: Callable[[float], str | None] | None = None,
          stop_poll_s: float = 5.0) -> Run:
    """:func:`run` for a long job whose output is read as it comes (``on_line`` per line,
    stdout and stderr merged) and which reports progress: ``heartbeat(elapsed)`` every
    ``heartbeat_s`` while it runs. The whole group is killed at ``timeout``. ``stop`` (a
    watchdog) is asked every ``stop_poll_s`` seconds: a reason it returns kills the whole
    group at once and is kept in ``Run.stopped`` (``returncode`` None)."""
    started = time.monotonic()
    p = popen(tool, args, exe=exe, timeout=timeout + 30, env=env, cwd=cwd,
              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    cmd = [str(exe or find(tool) or tool), *map(str, args)]
    if p is None:
        return _missing(tool, cmd)
    lines: list[str] = []

    def pump() -> None:
        assert p.stdout is not None
        for line in p.stdout:
            lines.append(line)
            if on_line is not None:
                on_line(line)

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    code: int | None = None
    stopped: str | None = None
    next_beat = heartbeat_s
    try:
        while True:
            elapsed = time.monotonic() - started
            step = min(next_beat - elapsed, timeout - elapsed,
                       stop_poll_s if stop is not None else heartbeat_s)
            try:
                code = p.wait(timeout=max(0.1, step))
                break
            except subprocess.TimeoutExpired:
                elapsed = time.monotonic() - started
                if elapsed >= timeout:
                    break
                if stop is not None and (stopped := stop(elapsed)):
                    break
                if elapsed >= next_beat:
                    next_beat += heartbeat_s
                    if heartbeat is not None:
                        heartbeat(elapsed)
    finally:  # at the limit, on a watchdog's stop, and on any exception while waiting
        proc.kill_group(p)
    reader.join(timeout=5)
    r = Run(tool=tool, cmd=cmd, timeout=timeout, stdout="".join(lines),
            seconds=round(time.monotonic() - started, 1))
    if stopped:
        r.stopped = stopped
    elif code is None or proc.timed_out(code):  # the limit acted
        r.timed_out = True
    else:
        r.returncode = code
    if log is not None:
        r.log = Path(log)
        _write_log(r.log, r, cwd)
    return r


def detach(tool: str, script: str | Path, *, cwd: str | Path,
           env: Mapping[str, str] | None = None, pass_fds: Sequence[int] = (),
           timeout: float = LONG_TIMEOUT_S) -> int | None:
    """Start ``script`` (a shell script that writes its own log) detached from this
    process (a session of its own, ``nohup``), for a job that outlives the command (a
    bitstream link), under GNU ``timeout`` (``timeout``, default two days), which holds
    without this process. Returns the pid of the job (``timeout``, which lives as long as
    the script), or None when it could not be started. (Before 2026-11-24 the command was
    ``setsid nohup ...`` in a new session: ``setsid`` forks when it already leads its
    group, so the pid returned, written to ``link_pid.txt``, had exited at once.)"""
    env = dict(env) if env is not None else subprocess_env()
    try:
        p = subprocess.Popen(["nohup", *proc.wrap([str(script)], timeout)],
                             cwd=cwd, env=env,
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             stdin=subprocess.DEVNULL, start_new_session=True,
                             pass_fds=tuple(pass_fds))
    except OSError:
        return None
    return p.pid


def finish(p: subprocess.Popen[Any] | None, wait_s: float = 5.0) -> None:
    """Close a :func:`popen` / :func:`git_batch` child: its stdin closed, a short wait for
    it to exit, then its whole group killed and reaped."""
    if p is None:
        return
    try:
        if p.stdin is not None:
            p.stdin.close()
        p.wait(timeout=wait_s)
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    finally:
        proc.kill_group(p)


# ── one function per tool ────────────────────────────────────────────────────────────


def yosys(args: Sequence[str | os.PathLike[str]], *, asic: bool = False,
          exe: str | None = None, **kw: Any) -> Run:
    """yosys: the site's (``tools.yosys``, built with the slang front end), or with
    ``asic`` the ASIC flow's (``tools.yosys_asic``, falling back to ``yosys``)."""
    if exe is None:
        exe = find("yosys_asic", "yosys") if asic else find("yosys")
    return run("yosys_asic" if asic else "yosys", args, exe=exe, **kw)


def vivado(tcl: str | Path, tclargs: Sequence[str | os.PathLike[str]] = (), *,
           log: str | Path, journal: str | Path | None = None, exe: str | None = None,
           timeout: float = DEFAULT_TIMEOUT_S, cwd: str | Path | None = None,
           env: Mapping[str, str] | None = None, capture_log: str | Path | None = None
           ) -> Run:
    """Vivado in batch mode: ``vivado -mode batch -log <log> -source <tcl> -tclargs ...``
    (``-nojournal`` unless ``journal`` names one). Vivado writes ``log`` itself;
    ``capture_log`` also keeps the captured output. The caller holds the vendor slot."""
    head = ["-mode", "batch"]
    head += ["-journal", str(journal)] if journal else ["-nojournal"]
    head += ["-log", str(log), "-source", str(tcl)]
    if tclargs:
        head += ["-tclargs", *map(str, tclargs)]
    return run("vivado", head, exe=exe, timeout=timeout, cwd=cwd, env=env, log=capture_log)


def vpp(args: Sequence[str | os.PathLike[str]], **kw: Any) -> Run:
    """Vitis ``v++`` (compile, link, package)."""
    return run("v++", args, **kw)


def vitis_hls(args: Sequence[str | os.PathLike[str]], **kw: Any) -> Run:
    """Vitis HLS (``vitis_hls -f script.tcl``)."""
    return run("vitis_hls", args, **kw)


def xsim(stage: str, args: Sequence[str | os.PathLike[str]], *, exe: str | None = None,
         **kw: Any) -> Run:
    """One Vivado simulator stage: ``xvlog``, ``xelab`` or ``xsim``, found beside the
    site's Vivado when not configured itself."""
    if stage not in ("xvlog", "xelab", "xsim"):
        raise ValueError(f"xsim stage must be xvlog, xelab or xsim, not {stage!r}")
    return run(stage, args, exe=exe or xsim_binary(stage), **kw)


def xsim_binary(stage: str) -> str | None:
    """``xvlog``/``xelab``/``xsim``: site config or PATH, else beside the site's Vivado."""
    found = tool_path(stage)
    if found:
        return found
    viv = tool_path("vivado")
    if viv:
        cand = Path(viv).parent / stage
        if cand.is_file():
            return str(cand)
    return None


def verilator(args: Sequence[str | os.PathLike[str]], **kw: Any) -> Run:
    """Verilator (lint, ``--json-only``, ``--binary``/``--cc --build``)."""
    return run("verilator", args, **kw)


def sby(args: Sequence[str | os.PathLike[str]], *, python_exe: str | None = None,
        exe: str | None = None, **kw: Any) -> Run:
    """SymbiYosys. With ``python_exe``, the ``sby`` script runs on that interpreter (its
    shebang may name another environment's Python)."""
    exe = exe or find("sby")
    if python_exe and exe:
        return run("sby", [exe, *map(str, args)], exe=python_exe, **kw)
    return run("sby", args, exe=exe, **kw)


def openroad(args: Sequence[str | os.PathLike[str]], **kw: Any) -> Run:
    """OpenROAD (``openroad -no_init -exit script.tcl``)."""
    return run("openroad", args, **kw)


def sta(args: Sequence[str | os.PathLike[str]], **kw: Any) -> Run:
    """OpenSTA (``sta -exit script.tcl``)."""
    return run("sta", args, **kw)


def git(args: Sequence[str | os.PathLike[str]], *, cwd: str | Path | None = None,
        timeout: float = GIT_TIMEOUT_S, input: str | None = None,
        env: Mapping[str, str] | None = None, text: bool = True) -> Run:
    """git, with the caller's environment (not the site's: git is no EDA tool)."""
    return run("git", args, exe=shutil.which("git") or "git", cwd=cwd, timeout=timeout,
               input=input, env=dict(os.environ) if env is None else env, text=text)


def git_batch(args: Sequence[str], *, cwd: str | Path,
              timeout: float = LONG_TIMEOUT_S) -> subprocess.Popen[bytes] | None:
    """A long-lived ``git`` reading requests on stdin (``cat-file --batch``), in binary
    mode, in its own process group; None when git is missing. The caller closes it with
    :func:`.proc.kill_group`."""
    return popen("git", args, exe=shutil.which("git") or "git", timeout=timeout,
                 env=dict(os.environ), cwd=cwd, stdin=subprocess.PIPE,
                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


def make(args: Sequence[str | os.PathLike[str]], **kw: Any) -> Run:
    """``make`` (cocotb simulation makefiles: make -> verilator -> ``Vtop``)."""
    return run("make", args, exe=kw.pop("exe", None) or find("make") or "make", **kw)


def python(args: Sequence[str | os.PathLike[str]], *, exe: str | None = None,
           **kw: Any) -> Run:
    """A child Python (this interpreter unless ``exe``): pytest, a study script, a model
    evaluation in another environment."""
    return run("python", args, exe=exe or sys.executable, **kw)


def shell(script: str, **kw: Any) -> Run:
    """``bash -c script`` (a host command line the site or the user wrote)."""
    return run("bash", ["-c", script], exe=shutil.which("bash") or "/bin/bash", **kw)


def program(path: str | Path, args: Sequence[str | os.PathLike[str]] = (), **kw: Any) -> Run:
    """An executable the flow built (a Verilator model, a C simulation, a host program)."""
    return run(Path(path).name, args, exe=str(path), **kw)


def tool(name: str, args: Sequence[str | os.PathLike[str]], **kw: Any) -> Run:
    """Any other site tool by its site-config name (``xbutil``, ``xclbinutil``, ``dot``,
    ``netlistsvg``, ``verible_format``, ``g++``, ...)."""
    return run(name, args, **kw)


def version(name: str, args: Sequence[str] = ("--version",), *, exe: str | None = None,
            timeout: float = VERSION_TIMEOUT_S) -> str | None:
    """The first output line of ``<tool> --version`` holding a dotted number (None when
    the tool is missing or prints none). :func:`.probe.probe` is the check form."""
    import re

    r = run(name, args, exe=exe, timeout=timeout)
    return next((ln.strip() for ln in r.output.splitlines() if re.search(r"\d+\.\d+", ln)),
                None)


__all__ = [
    "DEFAULT_TIMEOUT_S", "LONG_TIMEOUT_S", "STDOUT", "Run", "ToolError", "detach", "find",
    "finish", "gap_code",
    "git", "git_batch", "make", "openroad", "popen", "program", "python", "run", "sby",
    "shell", "sta", "tool", "verilator", "version", "vitis_hls", "vivado", "vpp", "watch",
    "xsim", "xsim_binary", "yosys",
]
