"""Two hang classes of HLS dataflow tasks, read statically from a build (``asp lint
--hls-build DIR``: a TAPA work directory, or a Vitis HLS solution: its ``syn/`` and its
``.autopilot/db/``, where Vitis HLS keeps the schedule reports).

Both were found in the RTL co-simulation of a composed kernel after every software
simulation, C simulation and stall-harness run had passed (2026-11-28; the audit behind
the rules: a decode kernel's command loops and request/answer tasks):

- **HS1, a stalled pipeline over commands.** A stall-style (or automatically) pipelined
  loop whose first iteration stalls on an empty input and whose output is written in a
  later iteration holds the word it read until the next input arrives. When that loop is
  its task's outer loop (the task has no loop of its own), the next input is the next
  command, which may depend on the held output: deadlock. Read from the generated RTL
  (``*_Pipeline_*.v``: an ``ap_block_state*_iter0`` term on ``*_empty_n == 0`` and a
  ``*_write``/``*_AWVALID``/``*_WVALID`` enabled at ``ap_enable_reg_pp0_iterK``, K >= 1),
  the task's loop table (its ``*_csynth.rpt`` says ``Loop: N/A``) and ``graph.json`` (the
  module is a task). A loop that ends with its frame (on ``last`` or a count, inside a task
  loop) drains at its end and is not reported.
- **HS2, a read scheduled before its request.** "Write the request, then read the
  answer" in straight-line code: the scheduler may put the blocking read in an earlier FSM
  state than the write (HS2a), or in the same state (HS2b, outside pipelined states). Read
  from ``*.verbose.sched.rpt``: FIFO reads and writes with their FSM state, their source
  call chain (compared outermost first) and their predicates. A call that passes one of
  the module's output FIFOs (its RTL ports say which) counts as a write on it from the
  call's first state (HS2a only; a call to a pipelined loop does not: a region of its own).
  A read inside a call is not counted: on a decode kernel's builds that gave ten findings
  on clean tasks and no hang the audit found. Not reported: pairs
  whose predicates cannot be true together, a write that one pass from the read's state
  does not reach (another branch, or the next iteration), a write of a value computed from
  the read, a read that comes first in the source.

What the scan cannot see: a hang through an m_axi port's own handshake, a read made
inside a sub-call, a request in one task answered through another, a dependence the
scheduler kept (a pair it reports in HS2b may be of that kind: a waiver records it),
inputs that span commands without the loop being its task's outer one. It reads one
compile: the next compile may schedule otherwise.
"""

from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

RULES = {
    "HS1": "a pipelined loop that is its task's outer loop stalls on an empty input at its "
           "first iteration and writes in a later one: it holds a word until the next command",
    "HS2a": "a blocking read scheduled in an earlier FSM state than a write that precedes it "
            "in the source (the answer read before its request is sent)",
    "HS2b": "one FSM state holds a blocking write on one channel and a blocking read on "
            "another that follows it in the source, with predicates that can be true together",
}


@dataclass
class Finding:
    rule: str
    module: str  # the function's name, HLS's template mangling dropped
    where: str  # the loop (HS1) or the states and channels (HS2)
    message: str
    file: str
    task: str = ""  # the TAPA task the module belongs to
    hls_module: str = ""  # the module's name as HLS wrote it
    waived: str = ""  # the waiver's reason

    def as_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("rule", "module", "task", "hls_module", "where",
                                               "message", "file", "waived")}

    def head(self) -> str:
        task = f" (task {self.task})" if self.task and self.task != self.module else ""
        return f"{self.rule} {self.module}{task}: {self.where}"


@dataclass
class Scan:
    findings: list[Finding]
    build: str
    kind: str  # "tapa" or "solution"
    rtl_modules: int
    pipelines: int
    schedules: int
    tasks: int
    unused_waivers: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> str:
        open_ = sum(1 for f in self.findings if not f.waived)
        return (f"asp lint --hls-build: read {self.rtl_modules} RTL modules ({self.pipelines} "
                f"pipelined loops), {self.schedules} schedule reports, {self.tasks} task(s) "
                f"of a {'TAPA work directory' if self.kind == 'tapa' else 'Vitis HLS solution'}"
                f"; {len(self.findings)} finding(s), {open_} not waived")

    def to_dict(self) -> dict[str, Any]:
        return {"build": self.build, "kind": self.kind, "rtl_modules": self.rtl_modules,
                "pipelines": self.pipelines, "schedules": self.schedules, "tasks": self.tasks,
                "findings": [f.as_dict() for f in self.findings],
                "unused_waivers": self.unused_waivers,
                "ok": not any(not f.waived for f in self.findings)}


def short_name(module: str) -> str:
    """The function's name without HLS's template mangling: ``build_job_tapa_stream_ap_uint
    _513_..._s`` -> ``build_job``; a pipelined loop keeps its ``_Pipeline_<loop>``."""
    base, sep, loop = module.partition("_Pipeline_")
    m = re.match(r"^([A-Za-z]\w*?)_(?:(?:tapa|hls)_stream_|stream_|ap_u?int_\d)", base)
    if m:
        base = m.group(1)
    return base + (sep + loop if sep else "")


# ── HS1: the generated RTL ───────────────────────────────────────────────────────────────


def _iter0_empties(text: str) -> list[str]:
    out = []
    for m in re.finditer(r"ap_block_state\d+_pp0_stage\d+_iter0 = (.*?);", text):
        out += re.findall(r"(\w+?)_empty_n == 1'b0", m.group(1))
        out += re.findall(r"1'b0 == (\w+?)_empty_n", m.group(1))
    return sorted(set(out))


def _later_writes(text: str) -> list[str]:
    out = set()
    for m in re.finditer(r"always @ \(\*\) begin\s*\n\s*if \((.*?)\) begin\s*\n\s*"
                         r"(\w+?)(_write|_WVALID|_AWVALID) = 1'b1;", text, re.S):
        its = [int(x) for x in re.findall(r"ap_enable_reg_pp0_iter(\d+) == 1'b1", m.group(1))]
        if its and max(its) >= 1:
            out.add(m.group(2) + m.group(3))
    return sorted(out)


def _task_of(module: str, tasks: set[str]) -> str | None:
    return next((t for t in sorted(tasks, key=len, reverse=True)
                 if module == t or module.startswith(t + "_")), None)


def _no_loop(csynth: Path) -> bool | None:
    if not csynth.is_file():
        return None
    m = re.search(r"\* Loop:\s*\n\s*(\S.*)", csynth.read_text(errors="replace"))
    return bool(m) and m.group(1).strip() == "N/A"


def stalled_pipelines(hdl: Path, report: Path, tasks: set[str]) -> list[Finding]:
    out = []
    for f in sorted(hdl.glob("*_Pipeline_*.v")):
        text = f.read_text(errors="replace")
        empties, writes = _iter0_empties(text), _later_writes(text)
        if not empties or not writes:
            continue
        parent, _, loop = f.stem.partition("_Pipeline_")
        task = _task_of(parent, tasks)
        func = parent[len(task) + 1:] if task and parent != task else parent
        if func not in tasks or not _no_loop(report / f"{func}_csynth.rpt"):
            continue  # a frame loop inside its task's loop: it drains at its frame's end
        out.append(Finding(
            "HS1", func, loop,
            f"loop {loop} of task {func} is its task's outer loop, pipelined: its first "
            f"iteration stalls on empty {', '.join(empties)} and it writes "
            f"{', '.join(writes[:4])}{' ...' if len(writes) > 4 else ''} in a later one, so it "
            "holds the word it read until the next input comes. If that input waits for the "
            "held output: deadlock (co-simulation only). Fix: #pragma HLS pipeline off on "
            "the loop (or style=flp) and check the log's 'pipeline type' line; TAPA turns "
            "free-running pipelines off", str(f), task=func, hls_module=f.stem))
    return out


# ── predicates: a small parser, no eval ──────────────────────────────────────────────────

_CMP = re.compile(r"(\w+)\s*(==|!=)\s*(\d+)")
_TOK = re.compile(r"\s*([A-Za-z_]\w*|[()&|!]|\S)")


def _norm(e: str) -> str:
    return _CMP.sub(lambda m: ("!" if m.group(2) == "!=" else "")
                    + f"{m.group(1)}__eq_{m.group(3)}", e)


class _Unparsed(Exception):
    pass


def _parse(text: str) -> Any:
    """``a & !(b | c)``, ``true``, ``false`` -> a tree of tuples; anything else raises."""
    toks = _TOK.findall(text)
    pos = 0

    def peek() -> str | None:
        return toks[pos] if pos < len(toks) else None

    def take() -> str:
        nonlocal pos
        if pos >= len(toks):
            raise _Unparsed(text)
        pos += 1
        return toks[pos - 1]

    def expr() -> Any:
        node = term()
        while peek() == "|":
            take()
            node = ("or", node, term())
        return node

    def term() -> Any:
        node = factor()
        while peek() == "&":
            take()
            node = ("and", node, factor())
        return node

    def factor() -> Any:
        t = take()
        if t == "!":
            return ("not", factor())
        if t == "(":
            node = expr()
            if take() != ")":
                raise _Unparsed(text)
            return node
        if t == "true":
            return ("const", True)
        if t == "false":
            return ("const", False)
        if re.fullmatch(r"[A-Za-z_]\w*", t):
            return ("var", t)
        raise _Unparsed(text)

    node = expr()
    if pos != len(toks):
        raise _Unparsed(text)
    return node


def _value(node: Any, env: dict[str, bool]) -> bool:
    op = node[0]
    if op == "var":
        return env[node[1]]
    if op == "const":
        return node[1]
    if op == "not":
        return not _value(node[1], env)
    if op == "and":
        return _value(node[1], env) and _value(node[2], env)
    return _value(node[1], env) or _value(node[2], env)


def _names(node: Any) -> set[str]:
    if node[0] == "var":
        return {node[1]}
    if node[0] == "const":
        return set()
    return set().union(*(_names(n) for n in node[1:]))


def satisfiable(*exprs: str) -> bool:
    """Whether the predicates (``&``, ``|``, ``!``, comparisons with a number) can all be
    true at once; an expression it cannot parse, or more than 14 atoms: assumed so."""
    try:
        trees = [_parse(_norm(e)) for e in exprs]
    except _Unparsed:
        return True
    names = sorted(set().union(*(_names(t) for t in trees)))
    if len(names) > 14:
        return True
    groups: dict[str, list[str]] = {}  # x == a and x == b (a != b) are never both true
    for n in names:
        if "__eq_" in n:
            groups.setdefault(n.split("__eq_")[0], []).append(n)
    for vals in itertools.product((False, True), repeat=len(names)):
        env = dict(zip(names, vals, strict=True))
        if any(sum(env[a] for a in g) > 1 for g in groups.values()):
            continue
        if all(_value(t, env) for t in trees):
            return True
    return False


# ── HS2: the verbose schedule reports ────────────────────────────────────────────────────

_OP = re.compile(r'^ST_(\d+) : Operation (\d+) \[[^\]]*\][^"]*"(%?\S*) = (read|write) \S+ '
                 r'@_ssdm_op_(?:Read|Write)\.ap_fifo[^,]*, i\d+ %(\w+)([^"]*)"'
                 r'(?: \[([^\]]*)\])?.*?<Predicate = ([^>]*)>', re.M)
_CALL = re.compile(r'^ST_(\d+) : Operation (\d+) \[[^\]]*\][^"]*"(%?\S*) = call [^"@]*@'
                   r'(?!_ssdm_op_)([^"]*)"(?: \[([^\]]*)\])?.*?<Predicate = ([^>]*)>', re.M)
_DEF = re.compile(r'^ST_\d+ : Operation \d+ [^"]*"%(\w+) = ([^"]*)"', re.M)


def _chain(loc: str | None) -> list[tuple[str, int]]:
    """The user frames of a call chain (headers dropped), outermost first."""
    out = []
    for fr in (loc or "").split("->"):
        m = re.match(r"(.*):(\d+)$", fr.strip())
        if m and "/include/" not in m.group(1):
            out.append((m.group(1), int(m.group(2))))
    return out[::-1]


def _at(src: list[tuple[str, int]]) -> str:
    return f"{src[-1][0]}:{src[-1][1]}" if src else "?"


def _uses(text: str) -> dict[str, set[str]]:
    """Each value the schedule defines -> the values it is computed from."""
    out: dict[str, set[str]] = {}
    for m in _DEF.finditer(text):
        out.setdefault(m.group(1), set()).update(re.findall(r"%(\w+)", m.group(2)))
    return out


def _depends(uses: dict[str, set[str]], args: str, value: str) -> bool:
    """Whether the operands ``args`` are computed (transitively) from ``value``."""
    todo, seen = re.findall(r"%(\w+)", args), set()
    while todo:
        v = todo.pop()
        if v == value:
            return True
        if v not in seen:
            seen.add(v)
            todo += list(uses.get(v, ()))
    return False


def _forward(text: str) -> dict[int, set[int]]:
    """Each FSM state -> the states it reaches by forward edges only (to a state of a
    higher schedule value, ``<SV = n>``): one pass through the code, no loop back-edge."""
    sv = {int(a): int(b) for a, b in re.findall(r"^State (\d+) <SV = (\d+)>", text, re.M)}
    edges: dict[int, list[int]] = {}
    m = re.search(r"\* FSM state transitions:\s*\n(.*?)\n\s*\n", text, re.S)
    for line in (m.group(1) if m else "").splitlines():
        a, _, b = line.partition("-->")
        if a.strip().isdigit():
            edges[int(a)] = [int(x) for x in b.split()]
    reach: dict[int, set[int]] = {}
    for s0 in sv:
        seen, todo = set(), [s0]
        while todo:
            x = todo.pop()
            for y in edges.get(x, []):
                if sv.get(y, -1) > sv.get(x, -1) and y not in seen:
                    seen.add(y)
                    todo.append(y)
        reach[s0] = seen
    return reach


def _pipeline_states(text: str) -> set[int]:
    out: set[int] = set()
    for m in re.finditer(r"Pipeline-\d+ : II = \d+, D = \d+, States = \{([^}]*)\}", text):
        out |= {int(x) for x in m.group(1).split()}
    return out


_PORT = re.compile(r"\boutput\s+(?:wire\s+|reg\s+)?(?:\[[^\]]*\]\s*)?(\w+?)_(write|read)\s*[;,)]")


def rtl_directions(rtl: Path | None) -> dict[str, str]:
    """A module's FIFO channels -> ``write`` or ``read``, from its generated RTL's ports
    (``<chan>_write`` an output FIFO, ``<chan>_read`` an input)."""
    if rtl is None or not rtl.is_file():
        return {}
    return {m.group(1): m.group(2) for m in _PORT.finditer(rtl.read_text(errors="replace"))}


def _call_ops(text: str, dirs: dict[str, str]) -> list[dict[str, Any]]:
    """The calls that pass one of the module's output FIFOs, as writes from the call's
    first state."""
    # a call of several cycles is one operation a state ([2/2], [1/2]), the later ones
    # with predicate true: one call by its result and operands, its first state's predicate
    span: dict[tuple[str, str], dict[str, Any]] = {}
    for m in _CALL.finditer(text):
        callee = m.group(4).split(", i")[0]
        if "_Pipeline_" in callee:
            continue  # a loop of the task: a region of its own, entered in program order
        c = span.setdefault((m.group(3), m.group(4)), {
            "states": [], "res": m.group(3).lstrip("%"), "args": m.group(4),
            "src": _chain(m.group(5)), "pred": m.group(6), "callee": callee})
        c["states"].append(int(m.group(1)))
    out = []
    for c in span.values():
        for chan in dict.fromkeys(re.findall(r"%(\w+)", c["args"])):
            kind = dirs.get(chan)
            if kind != "write":
                continue  # a read inside a call: not counted (see the module docstring)
            out.append({"state": min(c["states"]),
                        "res": c["res"], "kind": kind, "chan": chan, "args": c["args"],
                        "src": c["src"], "pred": c["pred"], "via": c["callee"].strip()})
    return out


def _copy(read: str, write: str) -> bool:
    """HLS's own copy of a start value (``x`` read, ``x_c`` or ``x_c1`` written)."""
    return re.fullmatch(re.escape(read) + r"_c\d*", write) is not None


def schedule_findings(rpt: Path, rtl: Path | None = None, task: str = "") -> list[Finding]:
    text = rpt.read_text(errors="replace")
    module = rpt.name.removesuffix(".verbose.sched.rpt")
    if "_Pipeline_" in module:
        return []  # a loop's own schedule: iterations overlap, the states are not an order
    piped = _pipeline_states(text)
    uses = _uses(text)
    reach = _forward(text)
    ops = [{"state": int(m.group(1)), "res": m.group(3).lstrip("%"), "kind": m.group(4),
            "chan": m.group(5), "args": m.group(6), "src": _chain(m.group(7)),
            "pred": m.group(8), "via": ""} for m in _OP.finditer(text)]
    dirs = rtl_directions(rtl)
    for o in ops:  # the RTL absent: the module's own operations give the direction
        dirs.setdefault(o["chan"], o["kind"])
    ops += _call_ops(text, dirs)
    short = short_name(module)
    a_groups: dict[int, dict[str, Any]] = {}  # by the read's state: one finding a defect
    b_groups: dict[int, dict[str, Any]] = {}
    for w in ops:
        if w["kind"] != "write":
            continue
        for r in ops:
            if r["kind"] != "read" or r["chan"] == w["chan"] or _copy(r["chan"], w["chan"]):
                continue
            if not (w["src"] and r["src"] and w["src"] < r["src"]):
                continue  # the read comes first in the source: not the answer to the write
            if not satisfiable(w["pred"], r["pred"]):
                continue
            if r["state"] < w["state"] and w["state"] in reach.get(r["state"], ()):
                g = a_groups.setdefault(r["state"], {"r": {}, "w": {}, "ws": set()})
                g["r"].setdefault(r["chan"], r)
                g["w"].setdefault(w["chan"], w)
                g["ws"].add(w["state"])
            if (r["state"] == w["state"] and r["state"] not in piped and not r["via"]
                    and not w["via"] and not _depends(uses, w["args"], r["res"])):
                g = b_groups.setdefault(w["state"], {"r": {}, "w": {}})
                g["r"].setdefault(r["chan"], r)
                g["w"].setdefault(w["chan"], w)

    def ops_text(d: dict[str, dict[str, Any]]) -> str:
        return ", ".join(f"{c} ({_at(o['src'])}"
                         + (f", in {o['via'].split('<')[0]}" if o["via"] else "") + ")"
                         for c, o in d.items())

    out: list[Finding] = []
    for rs, g in sorted(a_groups.items()):
        ws = sorted(g["ws"])
        states = f"state {ws[0]}" if len(ws) == 1 else f"states {', '.join(map(str, ws))}"
        out.append(Finding(
            "HS2a", short, f"state {rs}: read {', '.join(g['r'])}; {states}: write "
            f"{', '.join(g['w'])}",
            f"the read of {ops_text(g['r'])} is scheduled in state {rs}, before the write of "
            f"{ops_text(g['w'])} in {states} that comes first in the source: if the read "
            "waits for an answer to that write, the task waits forever (co-simulation only). "
            "Fix: a real dependence (read in a separate loop or region after the write, a "
            "non-blocking poll entered after it, ap_wait())", str(rpt), task=task,
            hls_module=module))
    for s, g in sorted(b_groups.items()):
        out.append(Finding(
            "HS2b", short, f"state {s}: write {', '.join(g['w'])}, read {', '.join(g['r'])}",
            f"state {s} writes {ops_text(g['w'])} and reads {ops_text(g['r'])} together: the "
            "state waits for both, so a read of the answer to that write never completes "
            "(co-simulation only); waive it when the two channels are not a request and its "
            "answer", str(rpt), task=task, hls_module=module))
    return out


# ── the build, the waivers ───────────────────────────────────────────────────────────────


@dataclass
class Build:
    kind: str
    hdl: Path
    report: Path  # the csynth reports
    schedules: list[Path]
    tasks: set[str]


def build_dirs(path: str | Path) -> Build:
    """The layout of a TAPA work directory (``hdl/``, ``report/``, ``graph.json``) or of a
    Vitis HLS solution (``syn/verilog``, ``syn/report``, the schedule reports in
    ``.autopilot/db``; every function with a csynth report counts as a task)."""
    path = Path(path)
    if (path / "graph.json").is_file():
        tasks = set(json.loads((path / "graph.json").read_text()).get("tasks", {}))
        return Build("tapa", path / "hdl", path / "report",
                     sorted((path / "report").glob("*.verbose.sched.rpt")), tasks)
    sol = path.parent if path.name == "syn" else path
    syn = sol / "syn"
    if (syn / "verilog").is_dir() and (syn / "report").is_dir():
        tops = {f.name.removesuffix("_csynth.rpt") for f in (syn / "report").glob("*_csynth.rpt")
                if "_Pipeline_" not in f.name}
        rpts = {f.name: f for f in (sol / ".autopilot" / "db").glob("*.verbose.sched.rpt")}
        for f in (syn / "report").glob("*.verbose.sched.rpt"):
            rpts.setdefault(f.name, f)
        return Build("solution", syn / "verilog", syn / "report",
                     [rpts[k] for k in sorted(rpts)], tops)
    hint = _solutions_under(path)
    raise ValueError(f"{path}: not a TAPA work directory (graph.json, hdl/, report/) nor a "
                     "Vitis HLS solution (syn/verilog, syn/report)"
                     + (f"; the solution(s) under it: {', '.join(map(str, hint))}" if hint
                        else ""))


def _solutions_under(path: Path, depth: int = 3) -> list[Path]:
    """The Vitis HLS solutions below ``path`` (a project, or a study's build directory),
    nearest first: given the project, the error names ``<proj>/sol`` (2026-11-29, a
    fresh-user study passed the project and was told only what the path was not)."""
    out: list[Path] = []
    level = [path] if path.is_dir() else []
    for _ in range(depth):
        level = sorted(c for d in level for c in d.iterdir() if c.is_dir()
                       and not c.name.startswith("."))
        out += [c for c in level if (c / "syn" / "verilog").is_dir()]
        if out:
            return out[:4]
    return out


def _rtl_of(stems: set[str], hdl: Path, module: str, tasks: set[str]
            ) -> tuple[Path | None, str]:
    """The module's RTL file and its task (TAPA names a task's module ``<task>_<module>``;
    a Vitis HLS solution may prefix every module, ``config_rtl -module_prefix``)."""
    if module in stems:
        return hdl / f"{module}.v", module if module in tasks else ""
    for t in sorted(tasks, key=len, reverse=True):
        if f"{t}_{module}" in stems:
            return hdl / f"{t}_{module}.v", t
    hits = sorted(x for x in stems if x.endswith("_" + module))
    return (hdl / f"{hits[0]}.v", "") if hits else (None, "")


def _waives(w: dict[str, Any], f: Finding) -> bool:
    return (w["rule"] == f.rule and str(w["module"]) in (f.module, f.hls_module, f.task)
            and (not w.get("where") or str(w["where"]) in f.where))


def scan(path: str | Path, waivers: list[dict[str, Any]] | None = None) -> Scan:
    """The findings of a build. Refuses a build with no schedule report: HS2 could not
    look, and a scan that did not look must not report nothing."""
    b = build_dirs(path)
    rtl = sorted(b.hdl.glob("*.v"))
    if not rtl:
        raise ValueError(f"{path}: no generated RTL in {b.hdl}: HS1 cannot run")
    if not b.schedules:
        where = (f"{b.report}" if b.kind == "tapa"
                 else f"{b.hdl.parent.parent / '.autopilot' / 'db'} or {b.report}")
        raise ValueError(f"{path}: no schedule report (*.verbose.sched.rpt) in {where}: HS2a "
                         "and HS2b cannot run, so the scan refuses rather than report nothing")
    stems = {f.stem for f in rtl}
    found = stalled_pipelines(b.hdl, b.report, b.tasks)
    for rpt in b.schedules:
        module = rpt.name.removesuffix(".verbose.sched.rpt")
        f_rtl, task = _rtl_of(stems, b.hdl, module, b.tasks)
        found += schedule_findings(rpt, f_rtl, task)
    used = [False] * len(waivers or [])
    for f in found:
        for i, w in enumerate(waivers or []):
            if _waives(w, f):
                f.waived, used[i] = str(w["reason"]), True
                break
    return Scan(found, str(path), b.kind, len(rtl), sum("_Pipeline_" in f.name for f in rtl),
                len(b.schedules), len(b.tasks),
                [w for w, u in zip(waivers or [], used, strict=True) if not u])


def load_waivers(path: str | Path) -> list[dict[str, Any]]:
    """``[[waiver]]`` entries of a TOML file: ``rule``, ``module`` (the function's name as
    the finding prints it, HLS's own module name, or the task), optional ``where`` (text of
    the finding's location) and a ``reason``; an entry missing any of the three is refused."""
    import tomllib

    try:
        raw = tomllib.loads(Path(path).read_text()).get("waiver", [])
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path}: {exc}") from None
    for w in raw:
        if (not str(w.get("reason", "")).strip() or w.get("rule") not in RULES
                or not str(w.get("module", "")).strip()):
            raise ValueError(f"{path}: waiver {w}: needs rule (one of {', '.join(RULES)}), "
                             "module and a reason")
    return raw
