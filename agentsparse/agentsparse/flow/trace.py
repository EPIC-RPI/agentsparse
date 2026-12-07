"""``asp trace <vcd> [--around CYCLE] [--signals GLOB] [--json]``: the signals of a
waveform around one cycle, as a text table (or JSON), for a bench failure (``asp sim
--trace-on-fail``), a gate-level mismatch (``asp gls`` prints the command) or a proof's
counterexample (``asp prove`` prints it).

The reader is the design browser's (``hwdoc/vcd.py``, imported, not copied). Cycle ``k``
is the clock period that begins at rising edge ``k`` (counted from 0, the first edge in
the file) and its value is the last one before the next edge, what a flip-flop samples
there, so a combinational glitch never shows. This is a sby trace's step numbering (step
``k`` of a counterexample is cycle ``k``) and a register's value in cycle ``k`` is what it
took at edge ``k``. The scope is the first one holding the clock (``--scope`` to
choose; the scopes are listed in the JSON and on an error). ``--around`` takes a cycle,
``end`` (the last cycle: where a proof's counterexample fails and where a cocotb test
stopped) or a simulated time with its unit (``1250ns``, from a cocotb failure message).
Signals are dotted paths below the scope (``u_fifo.count_q``); ``--signals`` takes
comma-separated globs (``'*valid*,*ready*'``); without it, the scope's own signals.
Values are hex for buses and 0/1 for bits (``x`` where unknown); a ``*`` marks the cycle
asked for and ``|`` the cycles where a value changes. An FST file (Verilator
``--trace-fst``) needs ``fst2vcd`` (GTKWave), which this host does not provide; ``asp sim
--trace-on-fail`` writes VCD.
"""

from __future__ import annotations

import fnmatch
import re
import tempfile
from pathlib import Path
from typing import Any

from agentsparse.hwdoc import vcd

DEFAULT_WINDOW = 8  # cycles shown on each side
MAX_SIGNALS = 60  # rows without --signals
_TIME = re.compile(r"^(\d+(?:\.\d+)?)\s*(s|ms|us|ns|ps|fs)$")
_HIDDEN = ("_witness_",)  # sby's free-input witnesses


class TraceError(ValueError):
    """The trace cannot be read as asked (no clock, unknown scope, an FST without fst2vcd)."""


def scopes(path: Path) -> list[tuple[str, list[str]]]:
    """Every scope of a VCD's header (dotted path) with the names of its variables."""
    out: dict[str, list[str]] = {}
    stack: list[str] = []
    with Path(path).open(errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if line.startswith("$scope"):
                stack.append(line.split()[2])
                out.setdefault(".".join(stack), [])
            elif line.startswith("$upscope"):
                if stack:
                    stack.pop()
            elif line.startswith("$var"):
                parts = line.split()
                out.setdefault(".".join(stack), []).append(parts[4])
            elif line.startswith("$enddefinitions"):
                break
    return list(out.items())


def _vcd_of(path: Path, workdir: Path | None) -> Path:
    if path.suffix.lower() != ".fst":
        return path
    from agentsparse.hwtools import launch
    from agentsparse.hwtools.site import tool_path

    exe = tool_path("fst2vcd")
    if exe is None:
        raise TraceError(f"{path} is an FST file; reading it needs fst2vcd (GTKWave), which "
                         "is not installed here. asp sim --trace-on-fail writes VCD; a "
                         "Verilator build with --trace (not --trace-fst) does too")
    out = Path(workdir or tempfile.mkdtemp(prefix="asp-trace-")) / (path.stem + ".vcd")
    r = launch.tool("fst2vcd", [str(path), "-o", str(out)], exe=exe, timeout=600)
    if not out.is_file():
        raise TraceError(f"fst2vcd could not convert {path}: {r.why() or r.tail(5)}")
    return out


def _choose_scope(path: Path, scope: str | None, clock: str) -> str:
    found = scopes(path)
    names = [s for s, _ in found]
    if scope:
        for s in names:
            if s == scope or s.split(".")[-1] == scope:
                return s
        raise TraceError(f"no scope {scope!r} in {path}; scopes: {', '.join(names[:20])}")
    # Verilator's $rootio (the top's pins, no hierarchy below) only when nothing else has
    # the clock: the design's own scope has its internals too
    for s, vars_ in sorted(found, key=lambda sv: sv[0].split(".")[-1].startswith("$")):
        if clock in vars_ and not any(h in s for h in _HIDDEN):
            return s
    raise TraceError(f"no scope of {path} holds a signal named {clock!r} (--clock); "
                     f"scopes: {', '.join(names[:20])}")


def _cycle(around: str | int | None, edges: list[int], unit_ns: float) -> int:
    n = len(edges)  # cycles 0 .. n - 1 (vcd.per_cycle: cycle k is sampled at edge k)
    if around is None or around == "end":
        return n - 1
    if isinstance(around, int) or str(around).lstrip("-").isdigit():
        k = int(around)
        return n + k if k < 0 else k  # -1: the last cycle
    m = _TIME.match(str(around).strip())
    if not m:
        raise TraceError(f"--around {around!r}: a cycle, 'end' or a time with its unit "
                         "(1250ns)")
    t_ns = float(m.group(1)) * vcd._UNITS[m.group(2)]
    t = t_ns / unit_ns
    import bisect

    return max(0, bisect.bisect_right(edges, t) - 1)  # the last edge at or before t


def _sample(changes: list[tuple[int, str]], edges: list[int], k: int) -> str:
    """The value in cycle ``k``: the last change before edge ``k + 1`` (for the last
    cycle, the last change of the file). ``vcd.per_cycle`` stops at the last edge, which
    is the failing step of a proof's counterexample, so it is not used here."""
    import bisect

    if not changes:
        return "x"
    times = [t for t, _ in changes]
    i = (bisect.bisect_left(times, edges[k + 1]) if k + 1 < len(edges) else len(times)) - 1
    return changes[i][1] if i >= 0 else "x"


def _fmt(v: str, width: int) -> str:
    if width <= 1:
        return v if v in ("0", "1") else "x"
    n = vcd.as_int(v.zfill(width) if v and set(v) <= {"0", "1"} else v)
    if n is None:
        return "x"
    return format(n, "x")


def read(path: str | Path, *, around: str | int | None = "end", window: int = DEFAULT_WINDOW,
         signals: str | list[str] | None = None, scope: str | None = None,
         clock: str = "clk", workdir: Path | None = None) -> dict[str, Any]:
    """The table of a trace around one cycle: ``{"file", "scope", "clock", "cycles",
    "focus", "last_cycle", "signals": [{"name", "width", "values"}], "truncated",
    "omitted"}``."""
    src = Path(path)
    if not src.is_file():
        raise TraceError(f"no such trace: {src}")
    file = _vcd_of(src, workdir)
    sc = _choose_scope(file, scope, clock)
    top = sc.split(".")[-1]
    globs = ([g.strip() for g in signals.split(",") if g.strip()]
             if isinstance(signals, str) else list(signals or []))

    def want(p: str) -> bool:
        if p == clock:
            return True
        if any(h in p for h in _HIDDEN):
            return False
        if globs:
            return any(fnmatch.fnmatchcase(p, g) for g in globs)
        return "." not in p  # the scope's own signals

    tr = vcd.read(file, top, want)
    edges = vcd.rising_edges(tr, clock)
    if not edges:
        raise TraceError(f"{clock!r} in scope {sc} has no rising edge in {src}")
    focus = _cycle(around, edges, tr.unit_ns)
    last = len(edges) - 1
    focus = max(0, min(focus, last))
    lo, hi = max(0, focus - window), min(last, focus + window)
    cycles = list(range(lo, hi + 1))
    names = sorted(p for p in tr.vars if p.split(".")[-1] != clock)
    omitted = 0
    if not globs and len(names) > MAX_SIGNALS:
        omitted = len(names) - MAX_SIGNALS
        names = names[:MAX_SIGNALS]
    rows = []
    for p in names:
        code, width = tr.vars[p]
        ch = tr.changes.get(code, [])
        rows.append({"name": p, "width": width,
                     "values": [_fmt(_sample(ch, edges, k), width) for k in cycles]})
    return {"file": str(src), "scope": sc, "clock": clock, "cycles": cycles, "focus": focus,
            "last_cycle": last, "unit_ns": tr.unit_ns, "signals": rows,
            "truncated": tr.truncated, "omitted": omitted,
            "matched": len(rows), "globs": globs}


def render(t: dict[str, Any]) -> list[str]:
    """The table as text: one row per signal, one column per cycle."""
    cycles = t["cycles"]
    rows = t["signals"]
    name_w = max([len("cycle"), *(len(r["name"]) for r in rows)])
    # a list, so a table without rows (nothing matched) still has its column widths
    col = [max([len(str(c)) + (1 if c == t["focus"] else 0),
                *(len(r["values"][i]) for r in rows)]) for i, c in enumerate(cycles)]
    head = " ".join(f"{(str(c) + ('*' if c == t['focus'] else '')):>{w}}"
                    for c, w in zip(cycles, col, strict=True))
    lines = [f"trace {t['file']}: scope {t['scope']}, clock {t['clock']}, cycles "
             f"{cycles[0]}..{cycles[-1]} of {t['last_cycle']} (* = cycle {t['focus']}; "
             "cycle k: the period after rising edge k, its value as the next edge samples it)",
             f"{'cycle':<{name_w}} | {head}"]
    for r in rows:
        cells = []
        for i, w in enumerate(col):
            v = r["values"][i]
            changed = i > 0 and r["values"][i - 1] != v
            cells.append(("|" if changed else " ") + f"{v:>{w}}")
        lines.append(f"{r['name']:<{name_w}} |" + "".join(cells))
    if not rows:
        what = ", ".join(t["globs"]) or f"among the own signals of scope {t['scope']}"
        lines.append(f"(no signal matched {what}: choose the scope with --scope, the "
                     "signals with --signals GLOB)")
    if t["omitted"]:
        lines.append(f"... {t['omitted']} more signals: name them with --signals GLOB")
    if t["truncated"]:
        lines.append("WARNING: the trace was read only up to the change budget; later "
                     "cycles are missing")
    return lines
