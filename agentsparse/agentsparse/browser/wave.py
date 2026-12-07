"""Waveforms per testbench test, from a real simulation.

With ``asp doc --waves`` each module with a testbench (``tb/<module>/test_<module>.py``) is
simulated once more with a VCD trace (cocotb + Verilator, ``VERILATOR_TRACE=1``, a fixed
``COCOTB_RANDOM_SEED`` recorded on the page). The trace is split at the test boundaries
cocotb writes to ``results.xml`` (``sim_time_start`` / ``sim_time_stop`` of each test), so
every test gets its own waveform, named by the test, captioned by its docstring.

What is kept, per test, is a list of value changes per signal (not a picture): every
cycle when the test is short, else windows around its events (``bench.mark`` markers when
the testbench writes them, the first input transfer, every state change, the first
output of each burst), up to a cycle budget and a byte budget. Between windows a gap keeps
only how many times each signal changed. Signals are the module's ports grouped by its
``Interfaces:`` groups, then its state registers (enum names), its other registers, its
children's ports and its internal nets: all read from the trace, named as in the source.

Nothing is drawn by hand. When the simulator, the testbench or the trace is missing, the
module has no waveform and the page says why.
"""

from __future__ import annotations

import ast
import fnmatch
import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Any

from agentsparse.hwdoc import vcd

from .diagram import GLOBAL

SEED = 1  # COCOTB_RANDOM_SEED for every traced run (recorded on the page)
KEEP = 384  # cycles kept per test at full resolution (before the byte budget)
MIN_KEEP = 48
TEST_BYTES = 64 * 1024  # per test, value data
MODULE_BYTES = 256 * 1024  # per module, all its tests
PAGE_BYTES = 2 * 1024 * 1024  # per page, all waveform data
SHORT = 1024  # a test this short (in cycles) is kept whole when it fits the byte budget
LEAD = 6  # cycles kept before an event
TAIL = 14  # cycles kept after an event
FIRST_TAIL = 40  # after the first input event: a transaction's start is the thing to read
MERGE = 6  # windows closer than this merge
MAX_INTERNAL = 32  # internal nets shown (the rest are counted)
MAX_ARRAY = 8  # array elements shown per array
KEEP_VCD_MB = 256  # a larger trace is deleted after reading (no reuse)
WIDE = 48  # wider values are stored as hex strings

QUAL = re.compile(r"(valid|_en|^start|_start|^done|_done|^go|_req|^clear|_clear)$")
DONE = re.compile(r"(^done|_done)$")
START = re.compile(r"(^start|_start|^go)$")


# ── the testbench and its results ───────────────────────────────────────────────────────


@dataclass
class TbTest:
    name: str
    doc: str = ""
    line: int = 0
    skip: str = ""  # the decorator's skip expression, as written


def tb_tests(text: str) -> list[TbTest]:
    """The cocotb tests of a testbench file in definition order (``@cocotb.test()``)."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    out = []
    for node in tree.body:
        if not isinstance(node, (ast.AsyncFunctionDef, ast.FunctionDef)):
            continue
        for d in node.decorator_list:
            f = d.func if isinstance(d, ast.Call) else d
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name != "test":
                continue
            skip = ""
            if isinstance(d, ast.Call):
                for kw in d.keywords:
                    if kw.arg == "skip":
                        skip = ast.unparse(kw.value)
            doc = ast.get_docstring(node) or ""
            line = min([node.lineno] + [x.lineno for x in node.decorator_list])
            out.append(TbTest(node.name, doc.strip(), line, skip))
            break
    return out


def tb_summary(text: str) -> str:
    """The testbench file's own docstring (what it checks), first paragraph."""
    try:
        doc = ast.get_docstring(ast.parse(text)) or ""
    except SyntaxError:
        return ""
    return re.sub(r"\s+", " ", doc.split("\n\n")[0]).strip()


def timing_checks(text: str) -> list[tuple[int, str]]:
    """Lines of the testbench that assert on a cycle count: ``(line, text)``."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        s = line.strip()
        if s.startswith("assert") and re.search(r"cycle", s):
            out.append((n, s[:110]))
    return out


@dataclass
class Result:
    name: str
    status: str  # pass, fail, skip
    message: str = ""
    start_ns: float = 0.0
    stop_ns: float = 0.0
    seed: str = ""


def read_results(path: Path) -> list[Result]:
    """Each test of cocotb's ``results.xml`` in run order, with its simulated time span."""
    try:
        tree = ET.parse(path)
    except (ET.ParseError, OSError):
        return []
    out = []
    for case in tree.iter("testcase"):
        props = {p.get("name"): p.get("value") for p in case.iter("property")}
        fail = case.find("failure")
        if fail is None:
            fail = case.find("error")
        status = "skip" if case.find("skipped") is not None else "fail" if fail is not None \
            else "pass"
        out.append(Result(case.get("name", ""), status,
                          (fail.get("message") or "")[:300] if fail is not None else "",
                          float(props.get("sim_time_start") or 0),
                          float(props.get("sim_time_stop") or 0),
                          props.get("random_seed") or ""))
    return out


def read_marks(path: Path) -> list[dict[str, Any]]:
    """``bench.mark()`` lines of the run's ``tb_report.jsonl`` (``{mark, cycle, time_ns}``)."""
    out = []
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return out
    for line in lines:
        try:
            e = json.loads(line)
        except ValueError:
            continue
        if isinstance(e, dict) and "mark" in e and "time_ns" in e:
            out.append(e)
    return out


# ── signals ─────────────────────────────────────────────────────────────────────────────


@dataclass
class Sig:
    path: str  # in the trace, below the DUT scope
    label: str
    width: int
    group: int  # index into the module's groups
    kind: str  # in, out, state, reg, child, net, reset
    states: dict[str, str] = field(default_factory=dict)  # code (MSB first) -> state name


@dataclass
class Group:
    label: str
    kind: str  # the interface kind when the header gives one, else a section name
    open: bool = True


@dataclass
class Signals:
    sigs: list[Sig] = field(default_factory=list)
    groups: list[Group] = field(default_factory=list)
    hidden: int = 0  # internal nets not shown

    def index(self) -> dict[str, int]:
        return {s.path: i for i, s in enumerate(self.sigs)}


def interface_groups(md: Any) -> list[tuple[str, str, list[str]]]:
    """(label, kind, ports) of the module's ``Interfaces:`` groups: the structured grammar's
    groups when the header record carries them, else the groups derived from free-form
    prose (``ModuleDoc.interfaces``)."""
    ports = [p.name for p in md.views[0][1].ports] if md.views else []
    g05 = md.header.get("interface_groups")
    if g05:
        out = []
        for g in g05:
            names = g.get("ports") or []
            if not names:
                for n in g.get("names", []):
                    if n.endswith("*"):
                        names += [p for p in ports if fnmatch.fnmatchcase(p, n)
                                  and p not in names]
                    elif n in ports and n not in names:
                        names.append(n)
            out.append((g.get("label", ""), g.get("kind", ""), names))
        return out
    return [(g["name"], "", list(g["ports"])) for g in md.interfaces]


def signals(md: Any, tr: vcd.Trace) -> Signals:
    """The rows of the module's waveform, in reading order, from what the trace holds."""
    out = Signals()
    view = md.views[0][1]
    have = tr.vars
    taken: set[str] = set()

    def group(label: str, kind: str, open_: bool = True) -> int:
        out.groups.append(Group(label, kind, open_))
        return len(out.groups) - 1

    def add(path: str, kind: str, g: int, label: str | None = None,
            states: dict[str, str] | None = None) -> None:
        if path in taken or path not in have:
            return
        taken.add(path)
        out.sigs.append(Sig(path, label or path, have[path][1], g, kind, states or {}))

    direction = {p.name: p.direction for p in view.ports}
    resets = [p.name for p in view.ports if GLOBAL.match(p.name) and "rst" in p.name]
    if resets:
        g = group("reset", "reset")
        for r in resets:
            add(r, "reset", g)
    for label, kind, members in interface_groups(md):
        g = group(label, kind)
        for p in members:
            add(p, "in" if direction.get(p) == "input" else "out", g)
    rest = [p.name for p in view.ports if p.name not in taken and not GLOBAL.match(p.name)]
    if rest:
        g = group("other ports", "")
        for p in rest:
            add(p, "in" if direction.get(p) == "input" else "out", g)
    enum_regs = [r for r in view.registers if r.states]
    if enum_regs:
        g = group("state", "state")
        for r in enum_regs:
            add(r.name, "state", g, states=r.states)
    plain = [r for r in view.registers if not r.states]
    if plain:
        g = group("registers", "reg")
        for r in plain:
            if r.count > 1:
                for k in range(min(r.count, MAX_ARRAY)):
                    add(f"{r.name}[{k}]", "reg", g)
            add(r.name, "reg", g)
    dg = md.diagram
    for inst in view.instances:
        node = next((n for n in dg.nodes if n.id == f"inst:{inst.name}"), None) if dg else None
        rows = [r for r in node.rows] if node else []
        ports = [m for r in rows for m in (r.members or [r.port])]
        paths = [f"{inst.name}.{p}" for p in ports if f"{inst.name}.{p}" in have]
        if not paths:
            continue
        g = group(f"{inst.name} ({inst.module})", "child", False)
        for p in paths:
            add(p, "child", g)
    nets = sorted(p for p in have if "." not in p and p not in taken
                  and not GLOBAL.match(p) and not re.search(r"\[\d+\]$", p))
    params = [p for p in nets if p.isupper() and len(tr.changes.get(have[p][0], [])) <= 1]
    nets = [p for p in nets if p not in params]
    if nets:
        g = group("internal nets", "net", False)
        for p in nets[:MAX_INTERNAL]:
            add(p, "net", g)
        out.hidden = max(0, len(nets) - MAX_INTERNAL)
    if params:  # Verilator traces parameters as constant nets
        g = group("parameters (constant)", "param", False)
        for p in params:
            add(p, "param", g)
    return out


def wanted(md: Any) -> Any:
    """A path filter for the trace reader: the DUT scope's own nets and its children's
    ports (deeper scopes are the children's own pages)."""
    child_ports: set[str] = set()
    dg = md.diagram
    for inst in (md.views[0][1].instances if md.views else []):
        node = next((n for n in dg.nodes if n.id == f"inst:{inst.name}"), None) if dg else None
        for r in (node.rows if node else []):
            for m in (r.members or [r.port]):
                child_ports.add(f"{inst.name}.{m}")

    def want(path: str) -> bool:
        return "." not in path or path in child_ports

    return want


# ── cycle-domain helpers ────────────────────────────────────────────────────────────────


Cyc = list[tuple[int, str]]  # [(cycle, value)], the value from that cycle on


def ones(cyc: Cyc, n: int) -> list[tuple[int, int]]:
    """Intervals ``[a, b)`` (cycles < n) in which a one-bit signal is 1."""
    out = []
    for i, (k, v) in enumerate(cyc):
        end = cyc[i + 1][0] if i + 1 < len(cyc) else n
        if v == "1" and k < n:
            out.append((k, min(end, n)))
    return out


def both(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out, i, j = [], 0, 0
    while i < len(a) and j < len(b):
        lo, hi = max(a[i][0], b[j][0]), min(a[i][1], b[j][1])
        if lo < hi:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def without(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """``a`` minus ``b``."""
    out = []
    for lo, hi in a:
        cur = lo
        for blo, bhi in b:
            if bhi <= cur or blo >= hi:
                continue
            if blo > cur:
                out.append((cur, blo))
            cur = max(cur, bhi)
        if cur < hi:
            out.append((cur, hi))
    return out


def handshakes(sig: Signals) -> list[tuple[int, int, str]]:
    """(valid index, ready index, stream name) for every valid/ready pair of one scope
    (``in_valid``/``in_ready``, AXI ``m_arvalid``/``m_arready``)."""
    idx = sig.index()
    out = []
    for i, s in enumerate(sig.sigs):
        if s.width != 1 or not s.path.endswith("valid"):
            continue
        stem = s.path[:-5]
        j = idx.get(stem + "ready")
        if j is not None:
            out.append((i, j, stem.rstrip("_").split(".")[-1] or s.path))
    return out


@dataclass
class Event:
    k: int
    label: str
    kind: str  # mark, in, out, state, xfer, lat, tour
    prio: int
    span: tuple[int, int] = (LEAD, TAIL)  # cycles kept before and after (a tour step's window)


def events(sig: Signals, cyc: list[Cyc], n: int, marks: list[tuple[int, str]]
           ) -> list[Event]:
    """What happens in one test: markers, transfers (burst starts), qualifier pulses and
    state changes, in time order."""
    out = [Event(k, lbl, "mark", 0) for k, lbl in marks]
    paired: set[int] = set()
    for v, r, name in handshakes(sig):
        paired |= {v, r}
        s = sig.sigs[v]
        if "." in s.path:
            continue  # a child's stream: shown, not an event of this module
        direction = "in" if s.kind == "in" else "out"
        for lo, _ in both(ones(cyc[v], n), ones(cyc[r], n)):
            out.append(Event(lo, f"{name} transfer", direction, 1 if direction == "in" else 3))
    for i, s in enumerate(sig.sigs):
        if i in paired or s.width != 1 or s.kind not in ("in", "out"):
            continue
        if not QUAL.search(s.path):
            continue
        for lo, _ in ones(cyc[i], n):
            out.append(Event(lo, f"{s.path} high", s.kind, 1 if s.kind == "in" else 3))
    for i, s in enumerate(sig.sigs):
        if s.kind != "state":
            continue
        for k, v in cyc[i][1:]:
            if k < n:
                out.append(Event(k, f"{s.path} → {s.states.get(v, v)}", "state", 2))
    out.sort(key=lambda e: (e.k, e.prio, e.label))
    return out


def windows(evs: list[Event], n: int, keep: int) -> list[tuple[int, int]]:
    """Cycle ranges ``[a, b)`` kept at full resolution: everything when ``n <= keep``;
    else the windows of the tour's steps (always, whatever the budget), the first input
    event (or marker) with a longer tail, then windows around the other events by priority
    and time, until ``keep`` cycles are taken."""
    if n <= keep:
        return [(0, n)]
    chosen: list[tuple[int, int]] = []
    total = 0

    def take(a: int, b: int, force: bool = False) -> bool:
        nonlocal total
        a, b = max(0, a), min(n, b)
        if a >= b:
            return True
        merged = _merge(chosen + [(a, b)])
        size = sum(y - x for x, y in merged)
        if size > keep and chosen and not force:
            return False
        chosen[:] = merged
        total = size
        return True

    for e in evs:
        if e.kind == "tour":
            take(e.k - e.span[0], e.k + e.span[1] + 1, force=True)

    anchor = next((e for e in evs if e.kind == "mark"), None) or next(
        (e for e in evs if e.kind == "in"), None) or (evs[0] if evs else None)
    if anchor is None:
        return [(0, min(n, keep))]
    take(anchor.k - LEAD, anchor.k + FIRST_TAIL)
    # Transaction by transaction: the events of the first one (from its input event to
    # the next), all of them, before anything of the second.
    import bisect

    starts = sorted({e.k for e in evs if e.kind == "in"})

    def job(e: Event) -> int:
        return max(0, bisect.bisect_right(starts, e.k) - 1)

    for e in [e for e in evs if e.kind == "lat"]:
        take(e.k - LEAD, e.k + TAIL)
    for e in sorted(evs, key=lambda e: (job(e), e.prio, e.k)):
        if total >= keep:
            break
        take(e.k - LEAD, e.k + TAIL)
    return chosen


def _merge(ws: list[tuple[int, int]]) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for a, b in sorted(ws):
        if out and a <= out[-1][1] + MERGE:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


# ── encoding ────────────────────────────────────────────────────────────────────────────


def encode_value(v: str, width: int) -> int | str:
    """A sampled value for the page: an integer, a ``0x`` hex string for a wide value,
    ``"x"`` when any bit is unknown."""
    n = vcd.as_int(v)
    if n is None:
        return "x"
    return n if width <= WIDE else f"0x{n:x}"


def decode_value(e: int | str) -> int | None:
    if isinstance(e, int):
        return e
    return int(e, 16) if e.startswith("0x") else None


def encode_changes(cyc: Cyc, width: int, segs: list[tuple[int, int]]) -> list[int | str]:
    """``[dk, v, dk, v, ...]``: the value at the start of every kept segment and each
    change inside one, cycles as deltas."""
    out: list[int | str] = []
    last = 0
    for a, b in segs:
        out += [a - last, encode_value(vcd.value_at(cyc, a), width)]
        last = a
        for k, v in cyc:
            if a < k < b:
                out += [k - last, encode_value(v, width)]
                last = k
    return out


def decode_changes(flat: list[int | str]) -> list[tuple[int, int | str]]:
    out, k = [], 0
    for i in range(0, len(flat), 2):
        k += int(flat[i])
        out.append((k, flat[i + 1]))
    return out


def gap_counts(cyc: list[Cyc], a: int, b: int) -> list[int]:
    """``[signal, changes, ...]`` for each signal that changes inside the gap ``(a, b)``."""
    out = []
    for i, c in enumerate(cyc):
        n = sum(1 for k, _ in c if a < k < b)
        if n:
            out += [i, n]
    return out


# ── one module ──────────────────────────────────────────────────────────────────────────


@dataclass
class TestWave:
    name: str
    doc: str
    line: int
    status: str
    message: str
    cycles: int
    t0_ns: float
    period_ns: float
    segs: list[tuple[int, int]]
    vals: list[list[int | str]]
    gaps: list[list[Any]]
    marks: list[tuple[int, str]]
    events: list[tuple[int, str, str]]
    latency: dict[str, Any] = field(default_factory=dict)
    total_events: int = 0

    def as_json(self) -> dict[str, Any]:
        return {"name": self.name, "doc": self.doc, "line": self.line, "status": self.status,
                "msg": self.message, "n": self.cycles, "t0": self.t0_ns,
                "period": self.period_ns, "segs": [list(s) for s in self.segs],
                "vals": self.vals, "gaps": self.gaps,
                "marks": [list(m) for m in self.marks],
                "events": [list(e) for e in self.events], "latency": self.latency,
                "nevents": self.total_events}


@dataclass
class ModuleWave:
    signals: Signals
    tests: list[TestWave]
    unit: str  # "cycle" or "step"
    seed: str
    source: str  # where the trace came from
    skipped: list[str] = field(default_factory=list)  # tests with no trace span
    binding: dict[str, Any] = field(default_factory=dict)
    timing: list[tuple[int, str]] = field(default_factory=list)  # tb timing asserts
    timing_golden: str = ""
    truncated: bool = False
    vcd: Path | None = None  # the trace file (deleted after reading when it is too large)
    scope: str = ""  # the trace's scope above the module (``TOP.topk_select``)
    raw: dict[str, str] = field(default_factory=dict)  # path -> name as written in the VCD
    unit_ns: float = 1.0

    def as_json(self) -> dict[str, Any]:
        sig = self.signals
        return {
            "unit": self.unit, "seed": self.seed, "source": self.source,
            "sigs": [{"p": s.path, "w": s.width, "g": s.group, "k": s.kind,
                      **({"st": s.states} if s.states else {})} for s in sig.sigs],
            "groups": [{"l": g.label, "k": g.kind, "o": g.open} for g in sig.groups],
            "hidden": sig.hidden, "tests": [t.as_json() for t in self.tests],
            "bind": self.binding, "skipped": self.skipped,
        }

    def size(self) -> int:
        return len(json.dumps(self.as_json(), separators=(",", ":")))


def extract(md: Any, tr: vcd.Trace, results: list[Result], tb_text: str,
            marks: list[dict[str, Any]], *, keep: int = KEEP, seed: str = "",
            source: str = "", point: dict[str, Any] | None = None,
            pins: Any = None) -> ModuleWave | None:
    """Split one module's trace per test and keep each test's windows, within the
    per-test and per-module byte budgets. ``pins(test, signals, per-cycle values, cycles)``
    gives ``(cycle, before, after, label)`` windows that are always kept (a tour's
    anchors, ``tour.pins``)."""
    view = md.views[0][1]
    sig = signals(md, tr)
    if not sig.sigs:
        return None
    clocked = any(p.name == "clk" for p in view.ports)
    if clocked:
        edges = vcd.rising_edges(tr, "clk")
    else:
        edges = vcd.step_points(tr, [p.name for p in view.ports if p.direction == "input"])
    if not edges:
        return None
    unit = tr.unit_ns
    cyc_all = [vcd.per_cycle(tr.changes[tr.vars[s.path][0]], edges) for s in sig.sigs]
    defs = {t.name: t for t in tb_tests(tb_text)}
    prepared: list[tuple[TestWave, list[Cyc], list[Event]]] = []
    skipped = []
    for res in results:
        d = defs.get(res.name, TbTest(res.name))
        if res.status == "skip" or res.stop_ns <= res.start_ns:
            skipped.append(res.name)
            continue
        t0, t1 = res.start_ns / unit, res.stop_ns / unit
        k0 = _first_at_or_after(edges, t0)
        k1 = _first_at_or_after(edges, t1 + 1e-9)
        if k1 <= k0:
            skipped.append(res.name)
            continue
        n = k1 - k0
        cyc = [_shift(c, k0, n) for c in cyc_all]
        tmarks = [(_first_at_or_after(edges, float(m["time_ns"]) / unit) - k0, str(m["mark"]))
                  for m in marks if t0 <= float(m["time_ns"]) / unit <= t1]
        evs = events(sig, cyc, n, tmarks)
        if pins is not None:
            for k, before, after, label in pins(res.name, sig, cyc, n):
                evs.append(Event(k, label, "tour", 0, (before, after)))
        period = (edges[k0 + 1] - edges[k0]) * unit if clocked and k0 + 1 < len(edges) else 0.0
        lat = latency(md, sig, cyc, n, evs, point or {}) if clocked else {}
        if "to" in lat:  # the measured transaction's end is always kept
            evs.append(Event(lat["to"][0], f"{lat['to'][1]} (latency end)", "lat", 1))
        base = TestWave(res.name, d.doc, d.line, res.status, res.message, n, edges[k0] * unit,
                        period, [], [], [], tmarks, [], lat, len(evs))
        tw = _keep(base, cyc, evs, sig, keep if n > SHORT else max(keep, n))
        while _bytes(tw) > TEST_BYTES and _kept(tw) > MIN_KEEP:
            tw = _keep(base, cyc, evs, sig, max(MIN_KEEP, int(_kept(tw) * 0.6)))
        prepared.append((tw, cyc, evs))
    while sum(_bytes(t) for t, _, _ in prepared) > MODULE_BYTES:
        i = max(range(len(prepared)), key=lambda j: _bytes(prepared[j][0]))
        tw, cyc, evs = prepared[i]
        if _kept(tw) <= MIN_KEEP:
            break
        prepared[i] = (_keep(tw, cyc, evs, sig, max(MIN_KEEP, int(_kept(tw) * 0.6))), cyc, evs)
    mw = ModuleWave(sig, [t for t, _, _ in prepared], "cycle" if clocked else "step", seed,
                    source, skipped, truncated=tr.truncated)
    mw.timing = timing_checks(tb_text)
    gt = md.golden_timing
    if gt and not gt.get("error") and gt.get("function") and gt["function"] in tb_text:
        mw.timing_golden = f"{gt['rel']}::{gt['function']}"
    from . import bind

    mw.binding = bind.binding(md, sig)
    return mw


def _keep(t: TestWave, cyc: list[Cyc], evs: list[Event], sig: Signals, budget: int
          ) -> TestWave:
    """``t`` with the windows a budget of ``budget`` cycles keeps."""
    segs = windows(evs, t.cycles, budget)
    return TestWave(t.name, t.doc, t.line, t.status, t.message, t.cycles, t.t0_ns,
                    t.period_ns, segs,
                    [encode_changes(c, s.width, segs) for c, s in zip(cyc, sig.sigs,
                                                                       strict=True)],
                    [[a, b, gap_counts(cyc, a, b)] for a, b in _gaps(segs, t.cycles)],
                    t.marks, [(e.k, e.label, e.kind) for e in evs if _inside(e.k, segs)],
                    t.latency, len(evs))


def _kept(t: TestWave) -> int:
    return sum(b - a for a, b in t.segs)


def _bytes(t: TestWave) -> int:
    return len(json.dumps(t.as_json(), separators=(",", ":")))


def _inside(k: int, segs: list[tuple[int, int]]) -> bool:
    return any(a <= k < b for a, b in segs)


def _gaps(segs: list[tuple[int, int]], n: int) -> list[tuple[int, int]]:
    out, last = [], 0
    for a, b in segs:
        if a > last:
            out.append((last, a))
        last = b
    if last < n:
        out.append((last, n))
    return out


def _first_at_or_after(edges: list[int], t: float) -> int:
    import bisect

    return bisect.bisect_left(edges, t)


def _shift(cyc: Cyc, k0: int, n: int) -> Cyc:
    """A signal's per-cycle changes for the cycles ``[k0, k0 + n)``, renumbered from 0."""
    first = vcd.value_at(cyc, k0)
    out = [(0, first)]
    for k, v in cyc:
        if k0 < k < k0 + n:
            out.append((k - k0, v))
    return out


# ── expected against observed latency ───────────────────────────────────────────────────


_FROM_TO = re.compile(r"\bfrom\s+([A-Za-z_]\w*)\s+(?:\w+\s+)?to\s+([A-Za-z_]\w*)")
_LAT = re.compile(r"^\s*(?P<expr>[A-Za-z0-9_+\-*/() ]+?)\s+cycles?\b")
_LAT_COMB = re.compile(r"^\s*(?:0\s*\(\s*combinational\s*\)|combinational\b)", re.I)


def latency_expr(header: dict[str, Any]) -> tuple[str | None, list[str]]:
    """The machine-readable leading expression of ``Latency:`` and its names: from the
    header record when lint provides it (hardware-style.md, L1), else read here with the
    same grammar. ``(None, [])`` for prose."""
    if "latency_expr" in header:
        return header.get("latency_expr"), list(header.get("latency_names") or [])
    text = str(header.get("latency", ""))
    try:  # lint's reader, once it is on this branch
        from agentsparse.lint import headers as lh

        parse = getattr(lh, "parse_latency", None)
        if parse is not None:
            lat = parse(text)
            return (lat.expr, list(lat.names)) if lat else (None, [])
    except ImportError:
        pass
    if _LAT_COMB.match(text):
        return "0", []
    m = _LAT.match(text)
    if not m:
        return None, []
    expr = m.group("expr").strip()
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None, []
    names = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            if not (isinstance(n.func, ast.Name) and n.func.id == "clog2"):
                return None, []
        elif isinstance(n, ast.Name) and n.id != "clog2":
            names.append(n.id)
        elif not isinstance(n, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
                                ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv,
                                ast.USub, ast.UAdd, ast.Load, ast.Name, ast.Call)):
            return None, []
    return expr, list(dict.fromkeys(names))


def eval_expr(expr: str, values: dict[str, int]) -> int:
    """The expression's value (``/`` rounds down, ``clog2``); KeyError for a name
    without a value."""
    import math

    def ev(n: ast.AST) -> int:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant):
            return int(n.value)
        if isinstance(n, ast.Name):
            return int(values[n.id])
        if isinstance(n, ast.UnaryOp):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        if isinstance(n, ast.Call):
            x = ev(n.args[0])
            return 0 if x <= 1 else math.ceil(math.log2(x))
        assert isinstance(n, ast.BinOp)
        a, b = ev(n.left), ev(n.right)
        if isinstance(n.op, ast.Add):
            return a + b
        if isinstance(n.op, ast.Sub):
            return a - b
        if isinstance(n.op, ast.Mult):
            return a * b
        return a // b

    return ev(ast.parse(expr, mode="eval"))


def latency(md: Any, sig: Signals, cyc: list[Cyc], n: int, evs: list[Event],
            point: dict[str, Any]) -> dict[str, Any]:
    """The first transaction's latency in the trace (from the input event to the output
    event the ``Latency:`` tag names with ``from X to Y``, else the first input transfer
    or pulse to the first ``done`` or output valid), and the tag's value at this point
    when it is machine-readable."""
    text = str(md.header.get("latency", ""))
    idx = sig.index()
    view = md.views[0][1]
    direction = {p.name: p.direction for p in view.ports}
    out: dict[str, Any] = {"text": text}
    m = _FROM_TO.search(text)
    src = dst = None
    if m and m.group(1) in idx and m.group(2) in idx:
        src, dst = m.group(1), m.group(2)
        out["named"] = True
    else:
        ins = [e for e in evs if e.kind == "in"]
        if ins:
            src = ins[0].label.split()[0]
        outs = [s.path for s in sig.sigs if s.kind == "out" and s.width == 1]
        dst = next((p for p in outs if DONE.search(p)), None) or next(
            (p for p in outs if p.endswith("valid")), None)
    anchor = next((e.k for e in evs if e.kind == "mark"), 0)
    if any(e.kind == "mark" for e in evs):
        out["marked"] = True  # measured from the bench's first mark, not the trace's start
    k_from = k_to = None
    if src:
        k_from = _first_event(src, sig, cyc, n, idx, anchor)
    if dst and k_from is not None:
        i = idx[dst]
        k_to = next((lo for lo, _ in ones(cyc[i], n) if lo >= k_from and
                     (lo > k_from or dst != src)), None)
    if k_from is not None and k_to is not None:
        out.update({"from": [k_from, src], "to": [k_to, dst], "measured": k_to - k_from})
    expr, names = latency_expr(md.header)
    if expr is not None:
        out["expr"] = expr
        values = {k: v for k, v in point.items() if isinstance(v, int)}
        values.update({k: v for k, v in view.params.items() if isinstance(v, int)})
        if k_from is not None:
            for name in names:
                if name in idx and direction.get(name) == "input":
                    v = vcd.as_int(str(vcd.value_at(cyc[idx[name]], k_from)))
                    if v is not None:
                        values[name] = v
        try:
            out["expected"] = eval_expr(expr, values)
        except KeyError as exc:
            out["why"] = f"`{exc.args[0]}` has no value at this point"
        except (ZeroDivisionError, ValueError, SyntaxError) as exc:
            out["why"] = str(exc)
    if "expected" in out and "measured" in out:
        out["agree"] = out["expected"] == out["measured"]
    return out


def latency_problem(test: str, lat: dict[str, Any]) -> str:
    """The warning for a test whose measured latency (:func:`latency`) disagrees with the
    ``Latency:`` tag. A measurement from the first input transfer (the tag names no ``from X
    to Y``, the bench marks no transaction) that is longer than the tag is what a unit
    that drops leading beats shows: the hint says how to anchor it."""
    text = (f"latency: `Latency:` gives {lat['expected']} cycles at this point; test "
            f"`{test}` measures {lat['measured']} ({lat['from'][1]} at cycle "
            f"{lat['from'][0]} to {lat['to'][1]} at cycle {lat['to'][0]})")
    if not lat.get("named") and not lat.get("marked") and lat["measured"] > lat["expected"]:
        text += (". It is measured from the first input transfer: if the unit drops leading "
                 "beats (a filter), name the endpoints in the tag (`... from <input> to "
                 "<output>`), start the test with a beat the unit keeps, or mark the "
                 "transaction's start in the bench (bench.mark)")
    return text


def _first_event(path: str, sig: Signals, cyc: list[Cyc], n: int, idx: dict[str, int],
                 anchor: int) -> int | None:
    """The first cycle at or after ``anchor`` at which ``path`` fires: a transfer when it
    is the stem of a valid/ready pair, else high."""
    for v, r, name in handshakes(sig):
        if name == path or sig.sigs[v].path == path:
            return next((lo for lo, _ in both(ones(cyc[v], n), ones(cyc[r], n))
                         if lo >= anchor), None)
    i = idx.get(path)
    if i is None:
        return None
    return next((lo for lo, _ in ones(cyc[i], n) if lo >= anchor), None)


# ── running the testbenches ─────────────────────────────────────────────────────────────


def _key(paths: list[Path], extra: str) -> str:
    h = hashlib.sha256(extra.encode())
    for p in sorted(set(paths)):
        h.update(str(p).encode())
        try:
            h.update(p.read_bytes())
        except OSError:
            h.update(b"-")
    return h.hexdigest()


def attach(site: Any, inp: Any) -> None:
    """Run each study module's testbench with a trace; attach its per-test waveforms."""
    from agentsparse.flow import regress, rtl

    if inp.root is None or not rtl.sim_tools()["ok"]:
        for md in site.modules.values():
            if md.testbench:
                md.wave_note = "no simulator on this host"
        return
    root = inp.root
    srcs = regress.design_sources(root)
    work = inp.work / "waves"
    saved = {k: os.environ.get(k) for k in ("VERILATOR_TRACE", "COCOTB_RANDOM_SEED")}
    os.environ["VERILATOR_TRACE"] = "1"  # cocotb's Makefile.verilator: --trace, dump.vcd
    os.environ["COCOTB_RANDOM_SEED"] = str(SEED)
    page_bytes = 0
    try:
        for name, md in sorted(site.modules.items()):
            if md.origin != "study" or not (root / "tb" / name / f"test_{name}.py").is_file():
                continue
            if not md.views:
                continue
            mod_work = work / "sim" / name
            inputs = list(srcs) + [f for d in inp.include_dirs for f in Path(d).glob("*.svh")]
            inputs += sorted((root / "tb").rglob("*.py")) + sorted((root / "model").glob("*.py"))
            key = _key(inputs, json.dumps({"point": inp.point, "seed": SEED, "v": 1},
                                          sort_keys=True, default=str))
            key_file = mod_work / "hwdoc_key.txt"
            dumps = sorted(mod_work.rglob("dump.vcd")) if mod_work.exists() else []
            reused = bool(dumps) and key_file.is_file() and key_file.read_text() == key and \
                (mod_work / "results.xml").is_file()
            if not reused:
                for old in dumps:
                    old.unlink()
                key_file.unlink(missing_ok=True)
                r = rtl.run_cocotb(root, name, srcs, inp.include_dirs, work, inp.point,
                                   timeout=1800)
                dumps = sorted(mod_work.rglob("dump.vcd"))
                if not dumps:
                    md.wave_note = "the traced simulation wrote no VCD" + (
                        f" ({r.get('error')})" if r.get("error") else "")
                    continue
                key_file.write_text(key)
            tr = vcd.read(dumps[0], name, wanted(md))
            results = read_results(mod_work / "results.xml")
            marks = read_marks(mod_work / "tb_report.jsonl")
            seed = next((x.seed for x in results if x.seed), str(SEED))
            from . import tour

            mw = extract(md, tr, results, md.testbench["text"] if md.testbench else "",
                         marks, seed=seed, point=inp.point,
                         source=f"tb/{name}/test_{name}.py", pins=tour.pins(site, md))
            if mw is not None:
                mw.vcd = dumps[0]
                mw.scope = tr.scope_prefix
                mw.raw = dict(tr.raw)
                mw.unit_ns = tr.unit_ns
            keep_mb = getattr(inp, "keep_vcd_mb", None) or KEEP_VCD_MB
            if dumps[0].stat().st_size > keep_mb * 1024 * 1024:
                dumps[0].unlink()
                key_file.unlink(missing_ok=True)
                if mw is not None:
                    mw.vcd = None
            if mw is None:
                md.wave_note = "the trace holds none of this module's signals"
                continue
            size = mw.size()
            if page_bytes + size > PAGE_BYTES:
                md.wave_note = (f"left out: the page's waveform budget "
                                f"({PAGE_BYTES // 1024} KiB) is spent")
                continue
            page_bytes += size
            md.wave = mw
            if md.logic is not None:  # the evaluator against the trace
                from . import logicdoc

                chk = logicdoc.check_trace(md.logic, mw)
                if chk["mismatches"]:
                    t, k, sig, ev, tr_v = chk["mismatches"][0]
                    md.warnings.append(
                        f"logic evaluator: `{sig}` evaluates to {ev:#x} but the trace has "
                        f"{tr_v:#x} in test `{t}`, cycle {k} ({len(chk['mismatches'])} "
                        f"disagreement(s) in {chk['compared']} compared values)")
                    from agentsparse.hwdoc import refs

                    site.problems.append(refs.Unresolved(name, "", md.warnings[-1]))
            for t in mw.tests:
                lat = t.latency
                if lat.get("agree") is False:
                    md.warnings.append(latency_problem(t.name, lat))
                    from agentsparse.hwdoc import refs

                    site.problems.append(refs.Unresolved(name, "", md.warnings[-1]))
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ── a static drawing (print, and pages read without script) ─────────────────────────────

CELL = 22.0
ROW_H = 22.0
LABEL_W = 132.0
STATIC_CYCLES = 24
STATIC_ROWS = 12


def static_svg(mw: ModuleWave, t: TestWave) -> str:
    """The first window of one test as an SVG (the viewer replaces it when script runs)."""
    a, b = t.segs[0]
    b = min(b, a + STATIC_CYCLES)
    rows = [(i, s) for i, s in enumerate(mw.signals.sigs)
            if mw.signals.groups[s.group].open][:STATIC_ROWS]
    count = b - a
    w = LABEL_W + CELL * count + 10
    h = ROW_H * (len(rows) + 1) + 8
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" class="wave" viewBox="0 0 {w:g} '
           f'{h:g}" width="{w:g}" height="{h:g}" role="img" aria-label="waveform of '
           f'{escape(t.name)}">']
    x0 = LABEL_W
    for k in range(count + 1):
        x = x0 + CELL * k
        out.append(f'<line class="grid" x1="{x:g}" y1="{ROW_H - 4:g}" x2="{x:g}" '
                   f'y2="{h - 4:g}"/>')
        if k < count and (a + k) % 4 == 0:
            out.append(f'<text class="sig" x="{x + 2:g}" y="12">{a + k}</text>')
    for r, (i, s) in enumerate(rows, 1):
        y = ROW_H * r + 4
        out.append(f'<text class="sig" x="4" y="{y + 12:g}">{escape(s.path[-18:])}</text>')
        ch = decode_changes(t.vals[i])
        seq = [_val(ch, a + k) for k in range(count)]
        if s.width == 1 and not s.states:
            pts = []
            for k, v in enumerate(seq):  # a point where the level changes, and at the ends
                yy = y + (3 if v == 1 else 15)
                if k == 0 or seq[k - 1] != v:
                    pts.append(f"{x0 + CELL * k:g},{yy:g}")
                if k == count - 1 or seq[k + 1] != v:
                    pts.append(f"{x0 + CELL * (k + 1):g},{yy:g}")
            out.append(f'<polyline class="w1" points="{" ".join(pts)}"/>')
            continue
        k = 0
        while k < count:
            j = k
            while j + 1 < count and seq[j + 1] == seq[k]:
                j += 1
            xa, xb = x0 + CELL * k + 1.5, x0 + CELL * (j + 1) - 1.5
            v = seq[k]
            cls = "wx" if v == "x" else "wbus"
            out.append(f'<polygon class="{cls}" points="{xa:g},{y + 9:g} {xa + 3:g},'
                       f'{y + 2:g} {xb - 3:g},{y + 2:g} {xb:g},{y + 9:g} '
                       f'{xb - 3:g},{y + 16:g} {xa + 3:g},{y + 16:g}"/>')
            text = _fmt(v, s)
            if (xb - xa) > 6.2 * len(text) + 6:
                out.append(f'<text class="val" x="{(xa + xb) / 2:g}" y="{y + 12.5:g}" '
                           f'text-anchor="middle">{escape(text)}</text>')
            k = j + 1
    out.append("</svg>")
    return "".join(out)


def _val(ch: list[tuple[int, int | str]], k: int) -> int | str:
    v: int | str = "x"
    for ck, cv in ch:
        if ck > k:
            break
        v = cv
    return v


def _fmt(v: int | str, s: Sig) -> str:
    n = decode_value(v) if isinstance(v, (int, str)) else None
    if n is None:
        return "x"
    if s.states:
        return s.states.get(format(n, f"0{s.width}b"), str(n))
    return str(n) if n < 10 else f"{n:x}"
