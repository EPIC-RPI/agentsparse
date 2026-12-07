"""S16 (advisory): one responsibility per module, as far as lint can see it.

The size ceiling (S10) was meant to make authors split a design into named sub-units. It
can also be met by compaction: a module keeps several jobs and packs them into fewer
lines (several pipeline stages in packed structs and one ``always_comb``, a ``Function:``
header that needs a paragraph). These measures look at what a module does instead of how
many lines it takes, on the same Verilator tree the other rules read (:mod:`.vtree`):

``function_words``
    Words of the header's ``Function:`` text (with its continuation lines). The contract
    asks for one or two sentences; a module that needs a paragraph to say what it does
    usually does several things.
``state_groups``
    Independent pieces of state: the strongly connected groups of the module's register
    graph that hold a cycle (a register, or a field of a packed-struct register, whose next
    value depends on itself, directly or through other registers). A pipeline register
    that only copies its upstream is not state; a counter, a running maximum, a parity
    flag, a state machine are, and registers that feed each other are one group. Edges
    follow ``always_comb`` and continuous assigns, data and conditions; they stop at
    child instances (a child owns its state) and at the default copy ``x_d = x_q``, in
    whatever form it is written (a statement in any branch, or the arm of a ``?:``:
    ``x_d = en ? y : x_q`` holds like ``x_d = x_q; if (en) x_d = y;``; a reading beyond
    the contract's literal ``x_d = x_q``, pending a revision of the style
    contract; the measure is advisory).
``folded_stages``
    Pipeline stages whose next state one ``always_comb`` computes: registers (or struct
    fields) named ``v`` / ``valid`` / ``*_v`` / ``*_valid`` / ``*_vld`` are stage valid
    bits; several of them in one process is a pipeline written as one block.
``top_blocks``
    What the module does at its own level: child instances, ``always_ff`` and
    ``always_comb`` blocks, and continuous assigns with an operator.
``streams``
    ``[stream]`` groups of the header (else ``*_valid`` / ``*_ready`` port pairs).
    Reported, not counted: shell glue (an AXI port has five streams) is one job.

A module is reported when at least :data:`SIGNALS` of the four counted measures reach
their thresholds (:data:`THRESHOLDS`). The finding never fails lint; it asks the author to
split the module into named sub-units. Thresholds were set on the modules of the four open
studies, the harness and the library.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from . import vtree

Node = vtree.Node
kid, kids = vtree.kid, vtree.kids

# measure -> the value at which it counts as a sign of more than one responsibility
THRESHOLDS: dict[str, int] = {"function_words": 80, "state_groups": 4, "folded_stages": 3,
                              "top_blocks": 15}
SIGNALS = 2  # signs needed for the advisory
_SELECTS = ("SELBIT", "SELEXTRACT", "SELPLUS", "SELMINUS", "ARRAYSEL", "SEL")
# expressions that only move bits (a continuous assign of these is wiring, not logic)
_WIRING = {"VARREF", "VARXREF", "CONST", "MEMBERSEL", "CONCAT", "EXTEND", "CASTPARSE",
           "PARSEREF", "REPLICATE", "BASICDTYPE", "RANGE", "DOT", "TEXT", *_SELECTS}
VALID_BIT = re.compile(r"^(v|vld|valid|.*_v|.*_valid|.*_vld)$")
_TAG_LINE = re.compile(r"^(Module|Stage|Function|Golden-timing|Golden|Latency|Interfaces|"
                       r"Parameters|Testbench)\s*:\s*(.*)$")

Key = tuple[str, str | None]  # (variable, first-level struct member or None)


@dataclass
class Measures:
    module: str
    function_words: int = 0
    state_groups: int = 0
    folded_stages: int = 0
    top_blocks: int = 0
    streams: int = 0
    groups: list[list[str]] = field(default_factory=list)  # the state groups, by name
    stages: list[str] = field(default_factory=list)  # the folded stage valid bits

    def signs(self, thresholds: dict[str, int] | None = None) -> list[str]:
        """The measures at or over their threshold."""
        th = thresholds or THRESHOLDS
        return [k for k in th if getattr(self, k) >= th[k]]

    def as_dict(self) -> dict:
        return {"module": self.module, "function_words": self.function_words,
                "state_groups": self.state_groups, "folded_stages": self.folded_stages,
                "top_blocks": self.top_blocks, "streams": self.streams,
                "groups": self.groups, "stages": self.stages}


def function_text(header_text: Iterable[tuple[int, str]]) -> str:
    """The ``Function:`` tag with every continuation line, up to the next known tag or an
    empty comment line (as the header reader takes it: a ``Key side: ...`` line indented
    under the tag is its text)."""
    out: list[str] = []
    on = False
    for _, text in header_text:
        m = _TAG_LINE.match(text)
        if m:
            on = m.group(1) == "Function"
            if on:
                out.append(m.group(2))
        elif not text:
            on = False
        elif on:
            out.append(text)
    return " ".join(out).strip()


# -- the register graph ----------------------------------------------------------------------


def _refs(n: object) -> set[Key]:
    out: set[Key] = set()
    if isinstance(n, list):
        for x in n:
            out |= _refs(x)
        return out
    if not isinstance(n, dict):
        return out
    t = n.get("type")
    if t in ("VARREF", "VARXREF"):
        return {(str(n.get("name", "")), None)}
    if t == "MEMBERSEL":
        f = kid(n, "fromp")
        if f is not None and f.get("type") in ("VARREF", "VARXREF"):
            return {(str(f.get("name", "")), str(n.get("name", "")))}
        return _refs(f)
    for k, v in n.items():
        if isinstance(v, (list, dict)) and k not in ("dtypep", "childDTypep"):
            out |= _refs(v)
    return out


def _targets(n: Node | None) -> tuple[set[Key], set[Key]]:
    """(what an assignment writes, what its index expressions read)."""
    if n is None:
        return set(), set()
    t = n.get("type")
    if t in ("VARREF", "VARXREF"):
        return {(str(n.get("name", "")), None)}, set()
    if t == "MEMBERSEL":
        f = kid(n, "fromp")
        if f is not None and f.get("type") in ("VARREF", "VARXREF"):
            return {(str(f.get("name", "")), str(n.get("name", "")))}, set()
        return _targets(f)
    if t == "CONCAT":
        a, ai = _targets(kid(n, "lhsp"))
        b, bi = _targets(kid(n, "rhsp"))
        return a | b, ai | bi
    if t in _SELECTS:
        w, idx = _targets(kid(n, "fromp"))
        for k in ("bitp", "lsbp", "widthp", "thsp"):
            idx |= _refs(kids(n, k))
        return w, idx
    return set(), set()


def _held(lhs: Node | None, registered: bool = False) -> Key | None:
    """The register an assignment to ``lhs`` holds when it copies it unchanged: for
    ``x_d`` (``x_d.f``) in combinational code, ``x_q`` (``x_q.f``); in an ``always_ff``
    (``registered``), the target itself."""
    w, idx = _targets(lhs)
    if len(w) != 1 or idx or lhs is None or lhs.get("type") not in ("VARREF", "MEMBERSEL"):
        return None
    tv, tf = next(iter(w))
    if registered:
        return tv, tf
    return (tv[:-2] + "_q", tf) if tv.endswith("_d") else None


def _is_copy(rhs: Node | None, held: Key | None) -> bool:
    return held is not None and rhs is not None and rhs.get("type") in (
        "VARREF", "MEMBERSEL") and _refs(rhs) == {held}


def _value_refs(rhs: Node | None, held: Key | None) -> set[Key] | None:
    """What an assignment's value reads, its holds left out: the default copy
    ``x_d = x_q`` (in any branch: ``else x_d = x_q``) reads nothing (None), and an arm of a
    ``?:`` that is the hold (``x_d = en ? y : x_q``) is the same default copy written as an
    expression: the condition and the other arm are read, the hold is not."""
    if _is_copy(rhs, held):
        return None
    if rhs is not None and rhs.get("type") == "COND" and held is not None:
        out = _refs(kid(rhs, "condp"))
        for arm in (kid(rhs, "thenp"), kid(rhs, "elsep")):
            out |= _value_refs(arm, held) or set()
        return out
    return _refs(rhs)


def _walk_comb(items: list[Node], conds: set[Key], graph: dict[Key, set[Key]],
               written: set[str], loopvars: set[str]) -> None:
    for n in items:
        t = n.get("type")
        if t == "BEGIN":
            _walk_comb(kids(n, "stmtsp"), conds, graph, written, loopvars)
        elif t in ("ASSIGN", "ASSIGNW"):
            lhs, rhs = kid(n, "lhsp"), kid(n, "rhsp")
            value = _value_refs(rhs, _held(lhs))
            if value is None:
                continue  # the default copy: no dependence of the register on itself
            w, idx = _targets(lhs)
            if rhs is not None and rhs.get("type") == "PATTERN" and len(w) == 1 \
                    and next(iter(w))[1] is None:
                # a struct literal `'{v: a, d: b}` assigns each member on its own
                var = next(iter(w))[0]
                for pm in kids(rhs, "itemsp"):
                    key = kid(pm, "keyp")
                    name = str(key.get("text", "")) if key is not None else ""
                    if not name:
                        break
                    src = {k for k in _refs(kids(pm, "lhssp")) | idx | conds
                           if k[0] not in loopvars}
                    graph.setdefault((var, name), set()).update(src)
                else:
                    written.add(var)
                    continue
            src = {k for k in value | idx | conds if k[0] not in loopvars}
            for x in w:
                if x[0] in loopvars:
                    continue
                graph.setdefault(x, set()).update(src)
                written.add(x[0])
        elif t == "IF":
            c = conds | _refs(kid(n, "condp"))
            _walk_comb(kids(n, "thensp"), c, graph, written, loopvars)
            _walk_comb(kids(n, "elsesp"), c, graph, written, loopvars)
        elif t == "CASE":
            c = conds | _refs(kid(n, "exprp"))
            for item in kids(n, "itemsp"):
                _walk_comb(kids(item, "stmtsp"), c, graph, written, loopvars)
        elif t == "LOOP":
            body = kids(n, "stmtsp")
            test = next((b for b in body if b.get("type") == "LOOPTEST"), None)
            var = {str(r.get("name")) for r in vtree.walk(kid(test, "condp"))
                   if r.get("type") == "VARREF"} if test else set()
            _walk_comb([b for b in body if b.get("type") != "LOOPTEST"], conds, graph,
                       written, loopvars | var)


def _walk_ff(items: list[Node], conds: set[Key], nexts: dict[str, set[Key]],
             loopvars: set[str], in_reset: bool = False) -> None:
    """Register -> what its registered value reads (the reset branch left out)."""
    for n in items:
        t = n.get("type")
        if t == "BEGIN":
            _walk_ff(kids(n, "stmtsp"), conds, nexts, loopvars, in_reset)
        elif t == "ASSIGNDLY" and not in_reset:
            lhs = kid(n, "lhsp")
            value = _value_refs(kid(n, "rhsp"), _held(lhs, registered=True))
            if value is None:
                continue  # `x_q <= x_q`: a hold
            w, idx = _targets(lhs)
            src = {k for k in value | idx | conds if k[0] not in loopvars}
            for v, _ in w:
                nexts.setdefault(v, set()).update(src)
        elif t == "IF":
            cond = kid(n, "condp")
            names = {r for r, _ in _refs(cond)}
            reset = any(re.search(r"rst|reset", x, re.I) for x in names) and len(names) == 1
            _walk_ff(kids(n, "thensp"), conds if reset else conds | _refs(cond), nexts,
                     loopvars, in_reset or reset)
            _walk_ff(kids(n, "elsesp"), conds if reset else conds | _refs(cond), nexts,
                     loopvars, in_reset)
        elif t == "LOOP":
            body = kids(n, "stmtsp")
            test = next((b for b in body if b.get("type") == "LOOPTEST"), None)
            var = {str(r.get("name")) for r in vtree.walk(kid(test, "condp"))
                   if r.get("type") == "VARREF"} if test else set()
            _walk_ff([b for b in body if b.get("type") != "LOOPTEST"], conds, nexts,
                     loopvars | var, in_reset)


def _struct_fields(mod: vtree.Module, var: str) -> list[str] | None:
    """The first-level members of ``var``'s packed struct type, else None."""
    for v in mod.vars:
        if v.name != var:
            continue
        dt = kid(v.node, "childDTypep")
        for _ in range(8):
            if dt is None:
                return None
            if dt.get("type") == "STRUCTDTYPE":
                return [str(x.get("name")) for x in kids(dt, "membersp")]
            if dt.get("type") == "REFDTYPE":
                td = mod.tree.get(dt.get("typedefp")) or mod.tree.get(dt.get("refDTypep"))
                dt = kid(td, "childDTypep") if td and td.get("type") == "TYPEDEF" else td
            else:
                return None
    return None


def _sccs(nodes: list[Key], edges: dict[Key, set[Key]]) -> list[list[Key]]:
    """Tarjan's strongly connected components, iterative."""
    index: dict[Key, int] = {}
    low: dict[Key, int] = {}
    on: set[Key] = set()
    stack: list[Key] = []
    out: list[list[Key]] = []
    counter = 0
    for root in nodes:
        if root in index:
            continue
        work = [(root, iter(sorted(edges.get(root, ()), key=str)))]
        index[root] = low[root] = counter
        counter += 1
        stack.append(root)
        on.add(root)
        while work:
            v, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter
                    counter += 1
                    stack.append(w)
                    on.add(w)
                    work.append((w, iter(sorted(edges.get(w, ()), key=str))))
                    advanced = True
                    break
                if w in on:
                    low[v] = min(low[v], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[v])
            if low[v] == index[v]:
                comp = []
                while True:
                    w = stack.pop()
                    on.discard(w)
                    comp.append(w)
                    if w == v:
                        break
                out.append(comp)
    return out


def measure(mod: vtree.Module, header_text: Iterable[tuple[int, str]],
            streams: int) -> Measures:
    """The measures of one module of Verilator's link-stage tree."""
    m = Measures(mod.name, function_words=len(function_text(header_text).split()),
                 streams=streams)
    graph: dict[Key, set[Key]] = {}
    nexts: dict[str, set[Key]] = {}
    comb_written: list[set[str]] = []
    logic_assigns = 0
    for p in mod.always("always_ff"):
        _walk_ff(kids(p, "stmtsp"), set(), nexts, set())
    for p in mod.always("always_comb", "cont_assign"):
        written: set[str] = set()
        _walk_comb(kids(p, "stmtsp"), set(), graph, written, set())
        if p.get("keyword") == "always_comb":
            comb_written.append(written)
        elif any(x.get("type") not in _WIRING for a in kids(p, "stmtsp")
                 for x in vtree.walk(kid(a, "rhsp"))):
            logic_assigns += 1
    m.top_blocks = (len(mod.cells) + len(mod.always("always_ff"))
                    + len(mod.always("always_comb")) + logic_assigns)
    fields = {r: (_struct_fields(mod, r) or [None]) for r in nexts}
    regkeys: list[Key] = [(r, f) for r in nexts for f in fields[r]]
    regset = set(regkeys)

    def expand(k: Key) -> list[Key]:
        if k[0] in fields and k[1] is None and fields[k[0]] != [None]:
            return [(k[0], f) for f in fields[k[0]]]
        return [k]

    def drivers(k: Key) -> set[Key]:
        out = set(graph.get(k, ())) | set(graph.get((k[0], None), ()))
        if k[1] is None:
            for (a, _), s in graph.items():
                if a == k[0]:
                    out |= s
        return out

    edges: dict[Key, set[Key]] = {}
    for rk in regkeys:
        r, f = rk
        hit: set[Key] = set()
        seen: set[Key] = set()
        todo: list[Key] = []
        for s in nexts[r]:
            # a field register reads the same field of a whole-struct next value
            todo += expand((s[0], f if s[1] is None and fields.get(s[0]) is None
                            and f is not None else s[1]))
        while todo:
            k = todo.pop()
            if k in seen:
                continue
            seen.add(k)
            if k[0] in fields:
                hit.update(e for e in expand(k) if e in regset)
                continue
            for d in drivers(k):
                todo += expand(d)
        edges[rk] = hit
    groups = [c for c in _sccs(regkeys, edges) if len(c) > 1 or c[0] in edges.get(c[0], ())]
    m.state_groups = len(groups)
    m.groups = sorted(sorted(f"{a}.{b}" if b else a for a, b in c) for c in groups)
    # stage valid bits whose next state one always_comb computes
    best: list[str] = []
    for written in comb_written:
        stage = [f"{r}.{f}" if f else r for r, f in regkeys
                 if VALID_BIT.match(f or re.sub(r"_q$", "", r))
                 and any(s[0] in written for s in nexts[r])]
        if len(stage) > len(best):
            best = stage
    m.folded_stages = len(best)
    m.stages = sorted(best)
    return m


def message(m: Measures, signs: list[str], thresholds: dict[str, int] | None = None) -> str:
    th = thresholds or THRESHOLDS
    parts = []
    for s in signs:
        if s == "function_words":
            parts.append(f"its Function text is {m.function_words} words (one or two "
                         f"sentences asked; {th[s]} or more counts)")
        elif s == "state_groups":
            shown = "; ".join(", ".join(g) for g in m.groups[:6])
            parts.append(f"{m.state_groups} independent state groups ({shown})")
        elif s == "folded_stages":
            parts.append(f"{m.folded_stages} pipeline stages computed in one always_comb "
                         f"({', '.join(m.stages)})")
        elif s == "top_blocks":
            parts.append(f"{m.top_blocks} instances, processes and logic assigns at its "
                         "own level")
    return (f"advisory: `{m.module}` shows {len(signs)} signs of more than one "
            "responsibility: " + "; ".join(parts) + ". Split it into named sub-units "
            "(each with its own header, golden function, testbench and walkthrough "
            "section; the new-module skill shows how) so this module wires them and its "
            "Function names them; or waive S16 for the file with the reason it is one job")
