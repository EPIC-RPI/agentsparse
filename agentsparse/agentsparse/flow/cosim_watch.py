"""The co-simulation watchdog: ends a Vitis co-simulation that has stopped making progress.

Vitis' co-simulation runs the C testbench (writing each call's inputs under the solution's
``sim/tv/``), compiles the generated RTL, and simulates it in xsim. Each time a call to the
top finishes, the RTL testbench appends that call's outputs to the transaction files
(``sim/tv/rtldatafile/*.dat``) and prints ``// RTL Simulation : k / N [..] @ "t"``. Between
two finished calls it writes nothing, except that it prints the same line again, with the
same ``k``, every 10,000,000 simulated cycles (the testbench's ``PROGRESS_TIMEOUT``). A
design that deadlocks keeps the clock running, so the simulator runs on until the Vitis
time limit (2026-11-29: a deadlocked dataflow variant ran with no deadlock report until it
was killed by hand).

**Progress** is therefore any of: a file under the solution's ``sim/`` directory created,
grown or rewritten, other than a log; a new line of Vitis' output or of a log under
``sim/`` (every ``*.log``: the simulator writes its output to both ``xsim.log`` and
``temp.log``, and the compile writes ``xelab.log``), other than the testbench's progress
line repeating a count of finished calls already seen. A progress line with a higher count (a
call finished) is progress. :class:`Watch` ends the run when there has been none for
``silence_s`` seconds.

**The silence allowed** (:func:`default_silence_s`): one call's worth of simulation, since
the testbench reports progress once per finished call: ``MARGIN`` times csynth's
worst-case latency of one call, simulated at ``SIM_CYCLES_PER_S`` (a slow xsim rate), never
below ``FLOOR_S`` (Vitis' start-up, the C testbench and the RTL compile write steadily, but
not every second). The number of calls does not enter it: the silence between two
progress events is one call, however many calls the testbench makes; the record states
how many of them finished (``calls_done`` of ``calls``).

**Long compute phases.** A call whose simulation takes longer than the allowed silence
(a long compute phase with no call finishing) is ended as a hang: the repeated progress
line is not progress, because a deadlocked design prints it too. A study whose calls are
that long raises ``[cosim] watchdog_s`` in ``study.toml``, or sets it to 0 (no watchdog;
the wall limit ``[cosim] timeout`` still holds). The verdict says which it was.
"""

from __future__ import annotations

import math
import re
import threading
import time
from pathlib import Path
from typing import Any

FLOOR_S = 120.0  # never less silence than this is called a hang
MARGIN = 4.0  # times one call's estimated simulation time
SIM_CYCLES_PER_S = 1000.0  # a slow xsim rate for a small design, cycles a second
TIMEOUT_S = 7200  # the wall limit of one Vitis co-simulation (backstop)
POLL_S = 5.0  # how often the watchdog looks
HEARTBEAT_S = 60.0  # how often the step prints how far the co-simulation got

# the testbench's progress line: finished calls / calls
PROGRESS_LINE = re.compile(r"//\s*RTL Simulation\s*:\s*(\d+)\s*/\s*(\d+)")
# logs are read by line (the testbench's repeated progress line filtered out): the
# simulator copies its output to xsim.log and temp.log (2026-11-29: with only xsim.log
# read so, temp.log's growth kept a deadlocked co-simulation alive); every other file
# under sim/ counts by its size and modification time
LOG_SUFFIX = ".log"
SUGGESTION = ("a hang? run asp harness stall on the generated RTL (docs/verification.md), "
              "or record it: a [stall] section in study.toml runs the stall step of asp "
              "regress; a call that is simply this slow: raise [cosim] watchdog_s in "
              "study.toml")


def default_silence_s(latency_cycles: Any) -> float:
    """The silence allowed when the study sets none: ``MARGIN`` times one call's worst-case
    latency (csynth's estimate) at ``SIM_CYCLES_PER_S``, at least ``FLOOR_S``. A latency
    that is no number (csynth's "undef") gives the floor."""
    if isinstance(latency_cycles, bool) or not isinstance(latency_cycles, int | float) \
            or latency_cycles <= 0:
        return FLOOR_S
    return max(FLOOR_S, float(math.ceil(MARGIN * latency_cycles / SIM_CYCLES_PER_S)))


def settings(section: Any, latency_cycles: Any) -> tuple[float, float, str]:
    """``(silence_s, timeout_s, source)`` from ``study.toml [cosim]`` (``watchdog_s``: the
    silence allowed, 0 for no watchdog; ``timeout``: the wall limit), defaults otherwise;
    ``source`` says where the silence came from. A bad value raises ValueError."""
    sec = section if isinstance(section, dict) else {}
    unknown = sorted(set(sec) - {"watchdog_s", "timeout"})
    if unknown:
        raise ValueError(f"study.toml [cosim]: unknown key(s) {unknown} (watchdog_s, timeout)")
    for key, least in (("watchdog_s", "a number >= 0 (0: no watchdog)"),
                       ("timeout", "a number > 0 (the wall limit stays)")):
        v = sec.get(key)
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int | float) or v < 0 or (
                key == "timeout" and v == 0):
            raise ValueError(f"study.toml [cosim] {key} = {v!r}: seconds, {least}")
    timeout = float(sec["timeout"]) if sec.get("timeout") is not None else float(TIMEOUT_S)
    if "watchdog_s" in sec:
        return float(sec["watchdog_s"]), timeout, "study.toml [cosim] watchdog_s"
    src = (f"default: {MARGIN:g} x csynth's worst-case latency {latency_cycles} cycles at "
           f"{SIM_CYCLES_PER_S:g} cycles/s, at least {FLOOR_S:g} s"
           if isinstance(latency_cycles, int | float) and not isinstance(latency_cycles, bool)
           else f"default: the floor {FLOOR_S:g} s (csynth gave no latency)")
    return default_silence_s(latency_cycles), timeout, src


class Watch:
    """Progress of one co-simulation: :meth:`line` takes each line of Vitis' output,
    :meth:`__call__` (``hwtools.launch.watch``'s ``stop``) looks at ``sim_dir`` and
    returns the reason to stop once there was no progress for ``silence_s`` seconds
    (never, with ``silence_s`` 0)."""

    def __init__(self, sim_dir: Path, silence_s: float,
                 clock: Any = time.monotonic) -> None:
        self.sim_dir = Path(sim_dir)
        self.silence_s = float(silence_s)
        self.clock = clock
        self.last = clock()
        self.last_what = "start"
        self.done = -1  # finished calls seen in a progress line
        self.calls: int | None = None
        self.fired = False
        self.quiet_s = 0.0
        self._files: dict[str, tuple[int, int]] = {}
        self._offsets: dict[str, int] = {}
        self._lock = threading.Lock()

    def _progress(self, what: str) -> None:
        self.last, self.last_what = self.clock(), what

    def _text(self, text: str) -> bool:
        """Whether a line is progress (and the call count it carries)."""
        m = PROGRESS_LINE.search(text)
        if m is None:
            return bool(text.strip())
        k, n = int(m.group(1)), int(m.group(2))
        self.calls = n
        if k > self.done:
            self.done = k
            return True
        return False

    def line(self, text: str) -> None:
        with self._lock:
            if self._text(text):
                self._progress("Vitis output")

    def _scan(self) -> None:
        if not self.sim_dir.is_dir():
            return
        for f in sorted(self.sim_dir.rglob("*")):
            try:
                st = f.stat()
            except OSError:
                continue
            if not f.is_file():
                continue
            key = str(f.relative_to(self.sim_dir))
            if f.suffix == LOG_SUFFIX:
                self._read_log(f, key, st.st_size)
                continue
            sig = (st.st_size, st.st_mtime_ns)
            if self._files.get(key) != sig:
                self._files[key] = sig
                self._progress(key)

    def _read_log(self, f: Path, key: str, size: int) -> None:
        start = self._offsets.get(key, 0)
        if size < start:
            start = 0  # rewritten
        if size == start:
            return
        try:
            with f.open("rb") as fh:
                fh.seek(start)
                data = fh.read(size - start)
        except OSError:
            return
        # whole lines only: a line still being written is read next time
        cut = data.rfind(b"\n") + 1
        self._offsets[key] = start + cut
        # every line read (each may carry the count of finished calls), then the verdict
        seen = [self._text(ln) for ln in data[:cut].decode(errors="replace").splitlines()]
        if any(seen):
            self._progress(key)

    def __call__(self, elapsed: float = 0.0) -> str | None:
        with self._lock:
            self._scan()
            self.quiet_s = self.clock() - self.last
            if self.silence_s <= 0 or self.quiet_s < self.silence_s:
                return None
            self.fired = True
            return self.reason()

    def reason(self) -> str:
        done = (f"{max(self.done, 0)} of {self.calls} call(s) finished"
                if self.calls is not None else "no call finished")
        return (f"co-simulation made no progress for {self.quiet_s:.0f} s (watchdog "
                f"{self.silence_s:g} s; {done}; last progress: {self.last_what}): "
                + SUGGESTION)

    def verdict(self) -> dict[str, Any]:
        """The watchdog's verdict for the record: fired or not, its threshold, the calls
        seen to finish."""
        return {"fired": self.fired, "silence_s": self.silence_s,
                "quiet_s": round(self.quiet_s, 1), "calls_done": max(self.done, 0),
                "calls": self.calls, "last_progress": self.last_what,
                **({"reason": self.reason()} if self.fired else {})}
