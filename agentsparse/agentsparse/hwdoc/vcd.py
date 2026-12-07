"""Reading a VCD trace: the value changes of chosen signals under the design-under-test's
scope, and their values per clock cycle.

A cycle is the clock period that ends at a rising edge; its value is the one a flip-flop
samples at that edge (the last change strictly before it). Changes inside one cycle
collapse to the last, so a combinational glitch never shows. Signals are named by their
dotted path below the DUT scope (``start``, ``u_hist.rd_bin``, ``g_topk.u_select.sel_en``);
Verilator's ``name(3)`` for an array element is read as ``name[3]``.
"""

from __future__ import annotations

import bisect
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

MAX_CHANGES = 4_000_000  # value changes kept from one trace before reading stops
_UNITS = {"s": 1e9, "ms": 1e6, "us": 1e3, "ns": 1.0, "ps": 1e-3, "fs": 1e-6}


@dataclass
class Trace:
    vars: dict[str, tuple[str, int]] = field(default_factory=dict)  # path -> (code, width)
    changes: dict[str, list[tuple[int, str]]] = field(default_factory=dict)  # code -> (t, v)
    unit_ns: float = 1.0  # one VCD time unit in ns
    end: int = 0  # the last time read
    truncated: bool = False  # stopped at the change budget
    scopes: list[str] = field(default_factory=list)  # instance paths below the DUT
    scope_prefix: str = ""  # the scopes above the DUT's own names (``TOP.topk_select``)
    raw: dict[str, str] = field(default_factory=dict)  # path -> the dotted name in the file

    def code(self, path: str) -> str | None:
        v = self.vars.get(path)
        return v[0] if v else None

    def width(self, path: str) -> int:
        v = self.vars.get(path)
        return v[1] if v else 0


def _norm(name: str) -> str:
    return re.sub(r"\((\d+)\)", r"[\1]", name)


def read(path: Path, top: str, want: Callable[[str], bool] | None = None, *,
         until: int | None = None, max_changes: int = MAX_CHANGES) -> Trace:
    """The variables under the first scope named ``top`` whose path ``want`` accepts (all
    when None), with their value changes. Streams the file; stops after time ``until``
    or once ``max_changes`` changes are kept (``truncated``)."""
    tr = Trace()
    stack: list[str] = []
    raw_stack: list[str] = []
    base: int | None = None  # depth of the DUT scope in ``stack``
    header = True
    t = 0
    kept = 0
    ts_words: list[str] | None = None
    with Path(path).open(errors="replace") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if header:
                if ts_words is not None:
                    ts_words += line.split()
                    if "$end" in ts_words:
                        tr.unit_ns = _unit(ts_words)
                        ts_words = None
                    continue
                if line.startswith("$timescale"):
                    ts_words = line.split()[1:]
                    if "$end" in ts_words:
                        tr.unit_ns = _unit(ts_words)
                        ts_words = None
                elif line.startswith("$scope"):
                    raw_stack.append(line.split()[2])
                    stack.append(_norm(raw_stack[-1]))
                    if base is None and stack[-1] == top:
                        base = len(stack)
                        tr.scope_prefix = ".".join(raw_stack)
                    elif base is not None and len(stack) > base:
                        tr.scopes.append(".".join(stack[base:]))
                elif line.startswith("$upscope"):
                    stack.pop()
                    raw_stack.pop()
                    if base is not None and len(stack) < base:
                        base = -1  # the DUT scope is closed; a second one is not read
                elif line.startswith("$var"):
                    parts = line.split()
                    if base is None or base < 0 or len(stack) < base:
                        continue
                    width, code, name = int(parts[2]), parts[3], _norm(parts[4])
                    p = ".".join(stack[base:] + [name])
                    if p not in tr.vars and (want is None or want(p)):
                        tr.vars[p] = (code, width)
                        tr.raw[p] = ".".join(raw_stack[base:] + [parts[4]])
                        tr.changes.setdefault(code, [])
                elif line.startswith("$enddefinitions"):
                    header = False
                continue
            c = line[0]
            if c == "#":
                t = int(line[1:])
                tr.end = t
                if until is not None and t > until:
                    break
                continue
            if c == "$":
                continue
            if c in "bBrR":
                val, _, code = line[1:].partition(" ")
            else:
                val, code = c, line[1:]
            ch = tr.changes.get(code)
            if ch is None:
                continue
            ch.append((t, val.lower()))
            kept += 1
            if kept >= max_changes:
                tr.truncated = True
                break
    return tr


def _unit(words: list[str]) -> float:
    text = "".join(w for w in words if w != "$end")
    m = re.match(r"(\d+)\s*([a-z]+)", text)
    if not m:
        return 1.0
    return int(m.group(1)) * _UNITS.get(m.group(2), 1.0)


def rising_edges(tr: Trace, clk: str = "clk") -> list[int]:
    code = tr.code(clk)
    if code is None:
        return []
    out, prev = [], "x"
    for t, v in tr.changes.get(code, []):
        if v == "1" and prev != "1":
            out.append(t)
        prev = v
    return out


def step_points(tr: Trace, inputs: list[str]) -> list[int]:
    """For a design without a clock: one sample per distinct time at which an input
    changes, taken just before the next such time (the settled response)."""
    times = sorted({t for p in inputs if (c := tr.code(p)) for t, _ in tr.changes.get(c, [])})
    if not times:
        return []
    return times[1:] + [max(tr.end, times[-1]) + 1]


def per_cycle(changes: list[tuple[int, str]], edges: list[int]) -> list[tuple[int, str]]:
    """Changes in time -> changes in cycles: ``[(k, v)]``, the value from cycle ``k`` on
    (sampled at edge ``k``), equal neighbours merged. Cycle 0 holds the value before the
    first edge (``x`` when nothing was written)."""
    out: list[tuple[int, str]] = [(0, "x")]
    n = len(edges)
    for t, v in changes:
        k = bisect.bisect_right(edges, t)
        if k >= n:
            break
        if out[-1][0] == k:
            out[-1] = (k, v)
        else:
            out.append((k, v))
    merged: list[tuple[int, str]] = []
    for k, v in out:
        if merged and merged[-1][1] == v:
            continue
        merged.append((k, v))
    return merged


def value_at(cyc: list[tuple[int, str]], k: int) -> str:
    i = bisect.bisect_right(cyc, (k, "￿")) - 1
    return cyc[i][1] if i >= 0 else "x"


def as_int(v: str) -> int | None:
    """A binary value as an unsigned integer; None when it holds x or z."""
    if not v or any(ch not in "01" for ch in v):
        return None
    return int(v, 2)
