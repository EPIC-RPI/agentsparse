"""The guided tour (``tour.toml``): a few steps through the design, each bound to one
module and one derived view, every name and every number checked against the design.

A tour is the author's teaching narrative; ``walkthrough.md`` stays the module-by-module
reference. Each ``[[step]]`` names a module and a view (``blocks``, ``fsm``,
``operators``, ``gates``, ``columns``, ``waveform``), highlights some signals, may set the
operands of the logic view or anchor a cycle of a test (``at``, an event in the trace, never
a raw cycle number when it can be avoided), cites records, and states in one or two
sentences what to notice. What it claims is written as ``claims``, a closed vocabulary of
predicates the checker evaluates:

- on the trace (``--waves``): ``signal_at``, ``signal_hold``, ``event_span``,
  ``count_in_span``;
- on the word-level netlist: ``eval_wire`` (the evaluator, from ``operands`` or from the
  traced sources at the anchor);
- on the gate netlist: ``column_cone``, ``gate_cone``;
- on the elaborated design and the extracted state machines: ``reg_bits``,
  ``fsm_transition``, ``op_fold``;
- on the records: ``record_metric``.

Every number written in a ``notice`` must be backed: a claim's value, a parameter at the
page's point, a width or count of the module, a metric of a cited record (or the ratio of
one metric between two cited records), at the precision written. Everything else is a
problem ``asp doc --check`` reports under ``tour.toml:<step>``.

Expressions (``event``, ``when``, parameter formulas such as ``"N_BINS * CNT_W"``) are parsed
with ``ast`` and walked over an allow-list of nodes; nothing is ever passed to ``eval``.
"""

from __future__ import annotations

import ast
import math
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import Any

from agentsparse.hwdoc import refs

TOUR_FILE = "tour.toml"
VIEWS = ("blocks", "fsm", "operators", "gates", "columns", "waveform")
TAB = {"blocks": "blocks", "operators": "ops", "gates": "gates", "columns": "cols"}
ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")
TITLE_MAX = 70
NOTICE_MAX = 320
SENTENCES_MAX = 2
DEFAULT_WINDOW = (4, 12)
TRACE_KINDS = ("signal_at", "signal_hold", "event_span", "count_in_span")
STATIC_KINDS = ("eval_wire", "column_cone", "gate_cone", "reg_bits", "fsm_transition",
                "op_fold", "record_metric")
KINDS = TRACE_KINDS + STATIC_KINDS
CLAIM_KEYS: dict[str, tuple[set[str], set[str]]] = {  # kind -> (required, optional)
    "signal_at": ({"signal", "value"}, {"op", "offset", "signed"}),
    "signal_hold": ({"signal", "value", "cycles"}, {"offset", "exact", "signed"}),
    "event_span": ({"from", "to", "cycles"}, {"op"}),
    "count_in_span": ({"when", "until", "count"}, {"op"}),
    "eval_wire": ({"net", "value"}, {"op", "signed"}),
    "column_cone": ({"net", "bits"}, {"gates", "max_gates", "depth", "max_depth", "types",
                                      "forbid_types", "operator_gates"}),
    "gate_cone": ({"net"}, {"scope", "gates", "max_gates", "depth", "max_depth", "counts",
                            "forbid_types"}),
    "reg_bits": ({"reg"}, {"count", "width", "total_bits"}),
    "fsm_transition": ({"from", "to"}, {"reg", "when_mentions"}),
    "op_fold": ({"cell_type"}, {"count", "min_count", "fold_kind", "forbid_cell_types"}),
    "record_metric": ({"record", "metric", "value"}, {"op", "tol"}),
}
STEP_KEYS = {"id", "title", "module", "view", "fsm_reg", "unfold", "cone_net", "profile_net",
             "signals", "at", "operands", "records", "notice", "claims"}
VIEW_ONLY = {"fsm_reg": "fsm", "unfold": "operators", "cone_net": "gates",
             "profile_net": "columns"}
AT_KEYS = {"test", "event", "mark", "cycle", "occurrence", "offset", "window"}
OPS = {"==": lambda a, b: a == b, "!=": lambda a, b: a != b, "<": lambda a, b: a < b,
       "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z`(*])")
ABBREV = re.compile(r"\b(e\.g|i\.e|vs|cf|etc|approx)\.$")
NUMBER = re.compile(r"(?<![A-Za-z0-9_.])(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?"
                    r"(?![A-Za-wyz0-9_]|x[A-Za-z0-9_])")
FREE_NUMBERS = {0.0, 1.0, 2.0}


class TourError(ValueError):
    """``tour.toml`` cannot be read, or an expression in it is not allowed."""


@dataclass
class Claim:
    kind: str
    spec: dict[str, Any]
    status: str = "pending"  # ok, fail, trace (needs --waves), error
    text: str = ""  # what it asserts
    observed: str = ""  # what was found (on failure, or the value checked)
    numbers: list[float] = field(default_factory=list)  # values it backs in the notice


@dataclass
class Step:
    index: int
    id: str
    title: str
    module: str
    view: str
    notice: str = ""
    signals: list[str] = field(default_factory=list)
    records: list[tuple[str, str]] = field(default_factory=list)  # (short, full id)
    claims: list[Claim] = field(default_factory=list)
    at: dict[str, Any] | None = None
    operands: dict[str, int] = field(default_factory=dict)
    fsm_reg: str = ""
    unfold: bool = False
    cone_net: str = ""
    profile_net: str = ""
    notice_html: str = ""
    raw_notice: str = ""
    backed: list[float] = field(default_factory=list)  # numbers the notice may state
    window: tuple[int, int] = DEFAULT_WINDOW
    k: int | None = None  # the anchor cycle, once resolved on the trace
    test_index: int | None = None  # the anchor test among the module's waveform tests
    anchor_note: str = ""  # how the anchor was found, or why not
    ok: bool = True  # every check of the step passed


@dataclass
class Tour:
    path: Path
    title: str = "Guided tour"
    summary: str = ""
    summary_html: str = ""
    point: dict[str, Any] = field(default_factory=dict)
    steps: list[Step] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    overridden: list[str] = field(default_factory=list)  # tour.point keys --set changed
    traced: bool = False  # the trace pass ran (--waves)

    def cone_nets(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = {}
        for s in self.steps:
            if s.cone_net:
                out.setdefault(s.module, set()).add(s.cone_net)
            for c in s.claims:
                if c.kind in ("gate_cone", "column_cone") and isinstance(c.spec.get("net"), str):
                    out.setdefault(s.module, set()).add(c.spec["net"])
        return out

    def counts(self) -> dict[str, int]:
        out = {"ok": 0, "fail": 0, "trace": 0, "error": 0, "pending": 0}
        for s in self.steps:
            for c in s.claims:
                out[c.status] = out.get(c.status, 0) + 1
        return out


# ── expressions ─────────────────────────────────────────────────────────────────────────


_ARITH = (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Div, ast.Mod, ast.Pow)


def _parse(expr: str) -> ast.Expression:
    text = expr.replace("&&", " and ").replace("||", " or ")
    text = re.sub(r"!(?!=)", " not ", text)
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except SyntaxError as exc:
        raise TourError(f"`{expr}` does not parse ({exc.msg})") from exc
    for n in ast.walk(tree):
        ok = isinstance(n, (ast.Expression, ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not,
                            ast.USub, ast.UAdd, ast.Compare, ast.Eq, ast.NotEq, ast.Lt,
                            ast.LtE, ast.Gt, ast.GtE, ast.BinOp, ast.Name, ast.Load,
                            ast.Attribute, ast.Subscript, ast.Constant) + _ARITH)
        if isinstance(n, ast.Call):
            ok = isinstance(n.func, ast.Name) and n.func.id in ("rose", "fell", "clog2") \
                and len(n.args) == 1 and not n.keywords
        if isinstance(n, ast.Constant) and not isinstance(n.value, (int, str)):
            ok = False
        if isinstance(n, ast.Subscript) and not (isinstance(n.slice, ast.Constant)
                                                 and isinstance(n.slice.value, int)):
            ok = False
        if not ok:
            raise TourError(f"`{expr}`: {type(n).__name__} is not allowed in a tour "
                            "expression (signals, integers, 'STATE' names, comparisons, "
                            "and/or/not, + - * //, rose(), fell(), clog2())")
    return tree


def _path(n: ast.AST) -> str | None:
    """A signal path written in an expression: ``x``, ``u_a.done``, ``count_q[3]``."""
    if isinstance(n, ast.Name):
        return n.id
    if isinstance(n, ast.Attribute):
        base = _path(n.value)
        return f"{base}.{n.attr}" if base else None
    if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant):
        base = _path(n.value)
        return f"{base}[{n.slice.value}]" if base else None
    return None


def names_of(tree: ast.AST) -> list[str]:
    out: list[str] = []

    def walk(n: ast.AST) -> None:
        if isinstance(n, ast.Call):
            for a in n.args:
                walk(a)
            return
        p = _path(n)
        if p is not None:
            if p not in out:
                out.append(p)
            return
        for c in ast.iter_child_nodes(n):
            walk(c)

    walk(tree)
    return out


def states_of(tree: ast.AST) -> list[str]:
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
            and isinstance(n.value, str)]


def param_value(expr: Any, params: dict[str, int]) -> int:
    """An integer field: an integer, or a formula of parameters (``"N_BINS * CNT_W"``)."""
    if isinstance(expr, bool):
        raise TourError(f"{expr!r} is not an integer")
    if isinstance(expr, int):
        return expr
    if isinstance(expr, float) and expr.is_integer():
        return int(expr)
    if not isinstance(expr, str):
        raise TourError(f"{expr!r} is not an integer or a parameter formula")
    v = _num(_parse(expr), lambda name: _param(name, params))
    if isinstance(v, bool) or not isinstance(v, int):
        raise TourError(f"`{expr}` is not an integer formula")
    return v


def _param(name: str, params: dict[str, int]) -> int:
    if name not in params:
        raise TourError(f"`{name}` is not a parameter at this point")
    return int(params[name])


def bit_range(spec: Any, params: dict[str, int]) -> list[int]:
    """``"0..K-1"`` (inclusive), ``"3"``, ``3`` or ``[1, 2]``."""
    if isinstance(spec, list):
        return [param_value(x, params) for x in spec]
    if isinstance(spec, str) and ".." in spec:
        lo, hi = spec.split("..", 1)
        a, b = param_value(lo.strip(), params), param_value(hi.strip(), params)
        return list(range(a, b + 1))
    return [param_value(spec, params)]


def _num(n: ast.AST, name: Callable[[str], Any]) -> Any:
    """Evaluate an allow-listed tree; ``name`` gives a path's value (None: unknown)."""
    if isinstance(n, ast.Expression):
        return _num(n.body, name)
    if isinstance(n, ast.Constant):
        return n.value
    p = _path(n)
    if p is not None:
        return name(p)
    if isinstance(n, ast.UnaryOp):
        v = _num(n.operand, name)
        if isinstance(n.op, ast.Not):
            return None if v is None else not v
        if v is None:
            return None
        return -v if isinstance(n.op, ast.USub) else v
    if isinstance(n, ast.BoolOp):
        vals = [_num(x, name) for x in n.values]
        if any(v is None for v in vals):
            return None
        return all(vals) if isinstance(n.op, ast.And) else any(vals)
    if isinstance(n, ast.BinOp):
        a, b = _num(n.left, name), _num(n.right, name)
        if a is None or b is None or isinstance(a, str) or isinstance(b, str):
            return None
        op = n.op
        if isinstance(op, ast.Add):
            return a + b
        if isinstance(op, ast.Sub):
            return a - b
        if isinstance(op, ast.Mult):
            return a * b
        if isinstance(op, ast.Pow):
            return a ** b
        if isinstance(op, ast.Mod):
            return a % b
        return a // b
    if isinstance(n, ast.Compare):
        left = _num(n.left, name)
        for op, right_n in zip(n.ops, n.comparators, strict=True):
            right = _num(right_n, name)
            if left is None or right is None:
                return None
            sym = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">",
                   ast.GtE: ">="}[type(op)]
            if isinstance(left, str) != isinstance(right, str) and sym not in ("==", "!="):
                return None
            if not OPS[sym](left, right):
                return False
            left = right
        return True
    if isinstance(n, ast.Call):
        assert isinstance(n.func, ast.Name)
        if n.func.id == "clog2":
            x = _num(n.args[0], name)
            return None if x is None else (0 if x <= 1 else math.ceil(math.log2(x)))
        raise TourError("rose()/fell() need a trace")
    raise TourError(f"{type(n).__name__} is not allowed")


# ── loading ─────────────────────────────────────────────────────────────────────────────


def path_of(root: Path | None) -> Path | None:
    if root is None:
        return None
    p = root / TOUR_FILE
    return p if p.is_file() else None


def load(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as exc:
        raise TourError(f"{path.name} is not valid TOML: {exc}") from exc


def quick_cone_nets(root: Path | None) -> dict[str, set[str]]:
    """Module -> cone nets a tour names, read before the logic views are built (so their
    gate drawings are kept within the page budget). Errors are reported later."""
    p = path_of(root)
    if p is None:
        return {}
    try:
        raw = load(p)
    except TourError:
        return {}
    out: dict[str, set[str]] = {}
    for s in raw.get("step", []) or []:
        if not isinstance(s, dict) or not isinstance(s.get("module"), str):
            continue
        nets = out.setdefault(s["module"], set())
        if isinstance(s.get("cone_net"), str):
            nets.add(s["cone_net"])
        for c in s.get("claims", []) or []:
            if isinstance(c, dict) and c.get("kind") in ("gate_cone", "column_cone") and \
                    isinstance(c.get("net"), str):
                nets.add(c["net"])
    return out


# ── the static pass ─────────────────────────────────────────────────────────────────────


class _Checker:
    def __init__(self, site: Any, res: refs.Resolver, tour: Tour) -> None:
        self.site = site
        self.res = res
        self.tour = tour
        self.records = _Records(site.root)

    def problem(self, where: str, text: str, reason: str) -> None:
        self.site.problems.append(refs.Unresolved(where, text, reason))
        for s in self.tour.steps:
            if where == f"tour.toml:{s.id}":
                s.ok = False

    def params(self, md: Any) -> dict[str, int]:
        out = {k: v for k, v in self.site.point.items() if isinstance(v, int)
               and not isinstance(v, bool)}
        if md is not None and md.views:
            out.update({k: v for k, v in md.views[0][1].params.items()
                        if isinstance(v, int) and not isinstance(v, bool)})
        return out


def prepare(site: Any, res: refs.Resolver) -> Tour | None:
    """Read ``tour.toml`` beside the study, check everything that needs no trace, and
    append what does not hold to ``site.problems``. None when there is no tour."""
    path = path_of(site.root)
    if path is None:
        return None
    tour = Tour(path)
    chk = _Checker(site, res, tour)
    try:
        raw = load(path)
    except TourError as exc:
        chk.problem("tour.toml", "", str(exc))
        return tour
    unknown = sorted(set(raw) - {"tour", "step"})
    if unknown:
        chk.problem("tour.toml", ", ".join(unknown), "unknown table(s): a tour has [tour] "
                    "and [[step]]")
    head = raw.get("tour", {}) or {}
    if not isinstance(head, dict):
        chk.problem("tour.toml", "tour", "[tour] must be a table")
        head = {}
    for k in sorted(set(head) - {"title", "summary", "point"}):
        chk.problem("tour.toml", k, "unknown key in [tour] (title, summary, point)")
    tour.title = str(head.get("title") or "Guided tour")
    tour.summary = str(head.get("summary") or "")
    point = head.get("point") or {}
    if not isinstance(point, dict):
        chk.problem("tour.toml", "point", "tour.point must be a table of parameter values")
        point = {}
    tour.point = dict(point)
    for k, v in sorted(point.items()):
        if k not in site.point:
            chk.problem("tour.toml", k, "tour.point names a parameter the study does not "
                        "have")
        elif k in site.overrides:
            tour.overridden.append(k)
        elif site.point[k] != v:
            chk.problem("tour.toml", k, f"tour.point gives {k} = {v} but the study's point "
                        f"has {site.point[k]}")
    if tour.overridden:
        tour.notes.append("tour.point overridden by --set (" + ", ".join(tour.overridden)
                          + "): claims written as literals may not hold at this point")
    if tour.summary:
        tour.summary_html = refs.inline(tour.summary, res, site.top, "tour.toml", [])
    steps = raw.get("step", []) or []
    if not isinstance(steps, list) or not steps:
        chk.problem("tour.toml", "", "a tour needs at least one [[step]]")
        steps = []
    seen: set[str] = set()
    for i, s in enumerate(steps):
        if not isinstance(s, dict):
            chk.problem("tour.toml", f"step {i + 1}", "a [[step]] must be a table")
            continue
        step = _step(chk, i, s, seen)
        if step is not None:
            step.index = len(tour.steps)
            tour.steps.append(step)
            _check_step(chk, step, s)
    if tour.summary:
        backed = [b for st in tour.steps for b in st.backed] + [
            float(v) for v in site.point.values() if isinstance(v, (int, float))]
        loose = _loose(tour.summary, backed, set())
        if loose:
            chk.problem("tour.toml", ", ".join(loose), "the summary states a number no step "
                        "backs")
    if len(tour.steps) > 8:
        tour.notes.append(f"{len(tour.steps)} steps: a tour reads best in 4 to 8")
    chk.records.close()
    return tour


def _step(chk: _Checker, i: int, s: dict[str, Any], seen: set[str]) -> Step | None:
    sid = s.get("id")
    where = f"tour.toml:{sid if isinstance(sid, str) else f'step {i + 1}'}"
    if not isinstance(sid, str) or not ID_RE.match(sid):
        chk.problem(where, str(sid or ""), "step id must match [a-z0-9][a-z0-9_-]{0,39}")
        return None
    if sid in seen:
        chk.problem(where, sid, "step id used twice")
        return None
    seen.add(sid)
    return Step(i, sid, str(s.get("title") or ""), str(s.get("module") or ""),
                str(s.get("view") or ""))


def _check_step(chk: _Checker, step: Step, s: dict[str, Any]) -> None:
    site, res = chk.site, chk.res
    where = f"tour.toml:{step.id}"
    for k in sorted(set(s) - STEP_KEYS):
        chk.problem(where, k, "unknown key in a step")
    if not step.title:
        chk.problem(where, "title", "a step needs a title")
    elif len(step.title) > TITLE_MAX:
        chk.problem(where, "title", f"title is {len(step.title)} characters (at most "
                    f"{TITLE_MAX})")
    md = site.modules.get(step.module)
    if md is None:
        chk.problem(where, step.module, "not a module of this design")
    if step.view not in VIEWS:
        chk.problem(where, step.view, "view must be one of " + ", ".join(VIEWS))
    for key, view in VIEW_ONLY.items():
        if key in s and step.view != view:
            chk.problem(where, key, f"`{key}` belongs to view = \"{view}\"")
    step.fsm_reg = str(s.get("fsm_reg") or "")
    step.unfold = bool(s.get("unfold", False))
    step.cone_net = str(s.get("cone_net") or "")
    step.profile_net = str(s.get("profile_net") or "")
    params = chk.params(md)
    if md is not None and step.view in VIEWS:
        _check_view(chk, step, md, where)
    # signals
    sigs = s.get("signals", []) or []
    if not isinstance(sigs, list) or not all(isinstance(x, str) for x in sigs):
        chk.problem(where, "signals", "signals must be a list of names")
        sigs = []
    step.signals = list(sigs)
    if md is not None:
        for name in step.signals:
            if not _resolves(site, res, md, name):
                chk.problem(where, name, f"not a port, register, net or child port of "
                            f"{md.name}")
    # time anchor or operands
    at, ops = s.get("at"), s.get("operands")
    if at is not None and ops is not None:
        chk.problem(where, "at", "`at` and `operands` exclude each other")
    if at is not None and md is not None:
        _check_at(chk, step, md, at, where)
    if ops is not None and md is not None:
        _check_operands(chk, step, md, ops, where)
    # records
    recs = s.get("records", []) or []
    if not isinstance(recs, list):
        chk.problem(where, "records", "records must be a list of record ids")
        recs = []
    for r in recs:
        hit, why = chk.records.find(str(r))
        if hit is None:
            chk.problem(where, str(r), why)
            continue
        step.records.append(hit)
        stale = chk.records.stale(hit[1])
        if stale:
            chk.problem(where, str(r), f"record {hit[0]} is stale ({stale})")
    # claims
    claims = s.get("claims", []) or []
    if not isinstance(claims, list):
        chk.problem(where, "claims", "claims must be a list of tables")
        claims = []
    for c in claims:
        if not isinstance(c, dict) or c.get("kind") not in KINDS:
            chk.problem(where, str(c.get("kind") if isinstance(c, dict) else c),
                        "claim kind must be one of " + ", ".join(KINDS))
            continue
        cl = Claim(str(c["kind"]), {k: v for k, v in c.items() if k != "kind"})
        req, opt = CLAIM_KEYS[cl.kind]
        missing = sorted(req - set(cl.spec))
        extra = sorted(set(cl.spec) - req - opt)
        if missing or extra:
            chk.problem(where, cl.kind, ("missing " + ", ".join(missing) if missing else "")
                        + ("; " if missing and extra else "")
                        + ("unknown " + ", ".join(extra) if extra else ""))
            continue
        step.claims.append(cl)
        if md is None:
            continue
        try:
            cl.text = describe(cl)
            if cl.kind in TRACE_KINDS or (cl.kind == "eval_wire" and step.at is not None):
                cl.status = "trace"
                _static_trace_names(chk, step, md, cl)
            else:
                _check_static(chk, step, md, cl, params)
        except TourError as exc:
            cl.status, cl.observed = "error", str(exc)
        if cl.status in ("fail", "error"):
            chk.problem(where, cl.text or cl.kind, cl.observed)
    # notice
    notice = s.get("notice")
    if not isinstance(notice, str) or not notice.strip():
        chk.problem(where, "notice", "a step needs a notice (one or two sentences)")
        return
    step.raw_notice = notice
    step.notice = " ".join(notice.split())
    _check_notice(chk, step, md, params, where)


def _check_view(chk: _Checker, step: Step, md: Any, where: str) -> None:
    v, lg = step.view, md.logic
    if not md.reached and not md.views:
        chk.problem(where, md.name, "not elaborated at this point")
    if v == "blocks" and md.diagram is None:
        chk.problem(where, v, f"{md.name} has no block diagram")
    elif v == "fsm":
        if not md.machines:
            chk.problem(where, v, f"{md.name} has no state machine")
        else:
            regs = [m.register for m, _ in md.machines]
            if step.fsm_reg and step.fsm_reg not in regs:
                chk.problem(where, step.fsm_reg, "not a state register of " + md.name
                            + " (" + ", ".join(regs) + ")")
            step.fsm_reg = step.fsm_reg or regs[0]
    elif v == "operators" and not (lg and lg.op_svg):
        chk.problem(where, v, f"{md.name} has no operator view"
                    + (f" ({lg.op.note})" if lg and lg.op.note else ""))
    elif v == "gates":
        gv = lg.gates if lg else None
        if gv is None:
            chk.problem(where, v, f"{md.name} has no gate view")
        elif not step.cone_net:
            chk.problem(where, "cone_net", "view = \"gates\" needs cone_net (a net, or "
                        "\"$whole\")")
        elif step.cone_net == "$whole":
            if not gv.whole_svg:
                chk.problem(where, step.cone_net, f"{md.name} is not drawn whole")
        elif step.cone_net not in gv.cones or not gv.cones[step.cone_net].svg:
            why = gv.cones[step.cone_net].note if step.cone_net in gv.cones else \
                "not among the nets measured"
            chk.problem(where, step.cone_net, f"no drawn gate cone ({why})")
    elif v == "columns":
        av = lg.arith if lg else None
        if av is None or not av.svgs:
            chk.problem(where, v, f"{md.name} has no column profile")
        else:
            step.profile_net = step.profile_net or next(iter(av.svgs))
            if step.profile_net not in av.svgs:
                chk.problem(where, step.profile_net, "no column profile of this net ("
                            + ", ".join(av.svgs) + ")")
    elif v == "waveform" and md.testbench is None:
        chk.problem(where, v, f"{md.name} has no testbench")


def _resolves(site: Any, res: refs.Resolver, md: Any, name: str) -> bool:
    base = re.sub(r"(\[[^\]]*\])+$", "", name)
    if res.ident(name, md.name) is not None and (base in res.names.get(md.name, {}) or
                                                 "." in base or base + "_q" in
                                                 res.names.get(md.name, {})):
        return True
    if md.logic is not None and (base in md.logic.mod.names or name in md.logic.mod.names):
        return True
    if any(g["name"] == name for g in md.interfaces):
        return True
    if md.views:
        view = md.views[0][1]
        if "." in base:
            inst, port = base.rsplit(".", 1)
            child = next((i for i in view.instances if i.name == inst
                          or i.name.split(".")[-1] == inst), None)
            if child is not None:
                cm = site.modules.get(child.module)
                return bool(cm and cm.views and cm.views[0][1].port(port))
        return any(p.name == base for p in view.ports) or any(
            r.name == base for r in view.registers)
    return False


def _check_at(chk: _Checker, step: Step, md: Any, at: Any, where: str) -> None:
    if not isinstance(at, dict):
        chk.problem(where, "at", "`at` must be a table")
        return
    for k in sorted(set(at) - AT_KEYS):
        chk.problem(where, k, "unknown key in `at` (" + ", ".join(sorted(AT_KEYS)) + ")")
    step.at = dict(at)
    test = at.get("test")
    names = [t.name for t in md.tests]
    if not isinstance(test, str) or test not in names:
        chk.problem(where, str(test), "not a @cocotb.test of " + md.name
                    + (" (" + ", ".join(names) + ")" if names else " (no testbench)"))
    which = [k for k in ("event", "mark", "cycle") if k in at]
    if len(which) != 1:
        chk.problem(where, "at", "`at` needs exactly one of event, mark, cycle")
    if "event" in at:
        try:
            tree = _parse(str(at["event"]))
            _static_names(chk, step, md, tree, where, str(at["event"]))
        except TourError as exc:
            chk.problem(where, str(at["event"]), str(exc))
    if "cycle" in at:
        try:
            k = int(at["cycle"])
        except (TypeError, ValueError):
            chk.problem(where, "cycle", "cycle must be an integer")
        else:
            comb = md.logic.combinational if md.logic is not None else False
            if k != 0 and not comb:
                chk.tour.notes.append(f"step {step.id}: a raw cycle ({k}) moves when the RTL "
                                      "or the testbench changes; an event anchor does not")
    w = at.get("window")
    if w is not None:
        if not (isinstance(w, list) and len(w) == 2 and all(isinstance(x, int) and x >= 0
                                                             for x in w)):
            chk.problem(where, "window", "window must be [cycles before, cycles after]")
        else:
            step.window = (w[0], w[1])
    for key in ("occurrence", "offset"):
        if key in at and not isinstance(at[key], int):
            chk.problem(where, key, f"{key} must be an integer")


def _static_names(chk: _Checker, step: Step, md: Any, tree: ast.AST, where: str,
                  text: str) -> None:
    params = chk.params(md)
    for name in names_of(tree):
        if name in params:
            continue
        if not _resolves(chk.site, chk.res, md, name):
            chk.problem(where, name, f"`{text}`: not a signal of {md.name}")
    states = {s for r in (md.views[0][1].registers if md.views else []) for s in
              r.states.values()}
    for st in states_of(tree):
        if st not in states:
            chk.problem(where, st, f"`{text}`: not a state of {md.name}")


def _static_trace_names(chk: _Checker, step: Step, md: Any, cl: Claim) -> None:
    where = f"tour.toml:{step.id}"
    if step.at is None:
        raise TourError(f"{cl.kind} needs `at` (a test and an anchor)")
    for key in ("signal",):
        if key in cl.spec and not _resolves(chk.site, chk.res, md, str(cl.spec[key])):
            raise TourError(f"`{cl.spec[key]}` is not a signal of {md.name}")
    for key in ("from", "to", "when", "until"):
        if key in cl.spec and cl.spec[key] != "@anchor":
            _static_names(chk, step, md, _parse(str(cl.spec[key])), where, str(cl.spec[key]))
    if cl.kind == "eval_wire" and md.logic is None:
        raise TourError(f"{md.name} has no logic view to evaluate")


def _check_operands(chk: _Checker, step: Step, md: Any, ops: Any, where: str) -> None:
    if not isinstance(ops, dict):
        chk.problem(where, "operands", "operands must be a table {source = value}")
        return
    if md.logic is None:
        chk.problem(where, "operands", f"{md.name} has no logic view to evaluate")
        return
    srcs = {s.label: s for s in md.logic.sources}
    for k, v in ops.items():
        s = srcs.get(k)
        if s is None:
            chk.problem(where, k, "not a source of the logic view (" + ", ".join(srcs) + ")")
            continue
        try:
            n = _int_literal(v)
        except TourError as exc:
            chk.problem(where, k, str(exc))
            continue
        w = len(s.bits)
        if not -(1 << (w - 1)) <= n <= (1 << w) - 1:
            chk.problem(where, k, f"{n} does not fit {w} bits")
            continue
        step.operands[k] = n


def _int_literal(v: Any) -> int:
    if isinstance(v, bool):
        raise TourError(f"{v!r} is not an integer")
    if isinstance(v, int):
        return v
    if isinstance(v, str):
        t = v.strip().replace("_", "")
        try:
            return int(t, 0)
        except ValueError:
            pass
    raise TourError(f"{v!r} is not an integer (decimal, 0x.., 0b..)")


# ── claims without a trace ──────────────────────────────────────────────────────────────


def describe(cl: Claim) -> str:
    s = cl.spec
    op = s.get("op", "==")
    if cl.kind == "signal_at":
        off = int(s.get("offset", 0))
        at = "at the anchor" if not off else f"{off:+d} cycle(s) from the anchor"
        return f"{s['signal']} {op} {s['value']} {at}"
    if cl.kind == "signal_hold":
        return (f"{s['signal']} holds {s['value']} for {s['cycles']} cycle(s)"
                + (" exactly" if s.get("exact", True) else ""))
    if cl.kind == "event_span":
        return f"from {s['from']} to {s['to']}: {op} {s['cycles']} cycle(s)"
    if cl.kind == "count_in_span":
        return f"{s['when']} on {op} {s['count']} cycle(s) until {s['until']}"
    if cl.kind == "eval_wire":
        return f"{s['net']} evaluates {op} {s['value']}" + (" (signed)" if s.get("signed")
                                                            else "")
    if cl.kind == "column_cone":
        bits = ", ".join(f"{k} {v}" for k, v in s.items() if k not in ("net", "bits"))
        return f"columns {s['bits']} of {s['net']}: {bits}"
    if cl.kind == "gate_cone":
        bits = ", ".join(f"{k} {v}" for k, v in s.items() if k not in ("net",))
        return f"gate cone of {s['net']}: {bits}"
    if cl.kind == "reg_bits":
        bits = ", ".join(f"{k} {v}" for k, v in s.items() if k != "reg")
        return f"register {s['reg']}: {bits}"
    if cl.kind == "fsm_transition":
        w = s.get("when_mentions")
        return f"{s['from']} → {s['to']}" + (f" when … {', '.join(w)}" if w else "")
    if cl.kind == "op_fold":
        bits = ", ".join(f"{k} {v}" for k, v in s.items() if k != "cell_type")
        return f"{s['cell_type']} cells: {bits}"
    return f"record {s['record']}: {s['metric']} {op} {s['value']}"


def _cmp(op: str, a: Any, b: Any, tol: float = 0.0) -> bool:
    if op not in OPS:
        raise TourError(f"op must be one of {', '.join(OPS)}")
    if tol and isinstance(a, (int, float)) and isinstance(b, (int, float)) and op == "==":
        return abs(a - b) <= tol * max(1.0, abs(b))
    return bool(OPS[op](a, b))


def _expect(cl: Claim, key: str, got: Any, params: dict[str, int], op: str = "==") -> None:
    if key not in cl.spec:
        return
    want = param_value(cl.spec[key], params)
    cl.numbers.append(float(want))
    if not _cmp(op, got, want):
        raise _Fail(f"{key} is {got}, not {op} {want}")


class _Fail(Exception):
    pass


def _check_static(chk: _Checker, step: Step, md: Any, cl: Claim, params: dict[str, int]
                  ) -> None:
    try:
        obs = _STATIC[cl.kind](chk, step, md, cl, params)
    except _Fail as exc:
        cl.status, cl.observed = "fail", str(exc)
        return
    cl.status, cl.observed = "ok", obs or ""


def _reg_bits(chk: _Checker, step: Step, md: Any, cl: Claim, params: dict[str, int]) -> str:
    view = md.views[0][1] if md.views else None
    name = str(cl.spec["reg"])
    r = next((x for x in (view.registers if view else []) if x.name in (name, name + "_q")),
             None)
    if r is None:
        raise _Fail(f"{name} is not a register of {md.name}")
    _expect(cl, "count", r.count, params)
    _expect(cl, "width", r.width, params)
    _expect(cl, "total_bits", r.count * r.width, params)
    for v in (r.count, r.width, r.count * r.width):
        cl.numbers.append(float(v))
    return f"{r.count} × {r.width} bits"


def _fsm(chk: _Checker, step: Step, md: Any, cl: Claim, params: dict[str, int]) -> str:
    reg = str(cl.spec.get("reg") or step.fsm_reg or "")
    ms = [m for m, _ in md.machines]
    m = next((x for x in ms if x.register == reg), None) if reg else (ms[0] if len(ms) == 1
                                                                      else None)
    if m is None:
        raise _Fail(f"no state machine {reg or '(name it with reg)'} in {md.name}")
    if not m.derived:
        raise _Fail(f"the transitions of {m.register} are not derived ({m.why_not})")
    src, dst = str(cl.spec["from"]), str(cl.spec["to"])
    for st in (src, dst):
        if st not in m.states:
            raise _Fail(f"{st} is not a state of {m.register}")
    t = next((x for x in m.transitions if x.src == src and x.dst == dst), None)
    if t is None:
        raise _Fail(f"yosys's transition table has no {src} → {dst}")
    for tok in cl.spec.get("when_mentions", []) or []:
        if not re.search(rf"(?<![\w.]){re.escape(str(tok))}(?![\w])", t.condition):
            raise _Fail(f"the condition of {src} → {dst} is `{t.condition}`, which does not "
                        f"mention {tok}")
    return f"when {t.condition}"


_FOLD = re.compile(r"^(\d+) × `(\w+)`.*?, (side by side|a chain|a tree)")


def _op_fold(chk: _Checker, step: Step, md: Any, cl: Claim, params: dict[str, int]) -> str:
    if md.logic is None:
        raise _Fail(f"{md.name} has no word-level netlist")
    mod = md.logic.mod
    t = str(cl.spec["cell_type"])
    t = t if t.startswith("$") else "$" + t
    n = sum(1 for c in mod.cells if c.type == t)
    _expect(cl, "count", n, params)
    _expect(cl, "min_count", n, params, ">=")
    for bad in cl.spec.get("forbid_cell_types", []) or []:
        b = bad if bad.startswith("$") else "$" + bad
        k = sum(1 for c in mod.cells if c.type == b)
        if k:
            raise _Fail(f"{k} {b} cell(s) present")
    fk = cl.spec.get("fold_kind")
    if fk:
        phrase = {"parallel": "side by side", "chain": "a chain", "tree": "a tree"}.get(fk)
        if phrase is None:
            raise TourError("fold_kind is parallel, chain or tree")
        hits = [m for f in md.logic.op.folds if (m := _FOLD.match(f)) and m.group(2) ==
                t.lstrip("$") and m.group(3) == phrase]
        if not hits:
            raise _Fail(f"no {fk} fold of {t} in the operator view")
    cl.numbers.append(float(n))
    return f"{n} {t}"


def _cone_counts(gm: Any, gates_: list[int]) -> dict[str, int]:
    from . import gates

    return gates._counts(gm, gates_)


def _gate_mod(md: Any) -> Any:
    gm = getattr(md.logic, "gate_mod", None) if md.logic is not None else None
    if gm is None:
        raise _Fail(f"{md.name} has no gate netlist")
    return gm


def _gate_cone(chk: _Checker, step: Step, md: Any, cl: Claim, params: dict[str, int]) -> str:
    from . import gates

    gm = _gate_mod(md)
    net = str(cl.spec["net"])
    bits = gm.names.get(net)
    if not bits:
        raise _Fail(f"{net} is not a net of the gate netlist")
    g = gates.Gates(gm)
    scope = cl.spec.get("scope", "local")
    if scope not in ("local", "full"):
        raise TourError("scope is local or full")
    gs, _ = g.cone(bits, stop_named={net}) if scope == "local" else g.cone(bits)
    dep = max(g.depth(gs).values(), default=0)
    counts = _cone_counts(gm, gs)
    _expect(cl, "gates", len(gs), params)
    _expect(cl, "max_gates", len(gs), params, "<=")
    _expect(cl, "depth", dep, params)
    _expect(cl, "max_depth", dep, params, "<=")
    for t, n in (cl.spec.get("counts") or {}).items():
        want = param_value(n, params)
        cl.numbers.append(float(want))
        if counts.get(t, 0) != want:
            raise _Fail(f"{counts.get(t, 0)} {t} gate(s), not {want} ({gates.counts_text(counts)})")
    for t in cl.spec.get("forbid_types", []) or []:
        if counts.get(t):
            raise _Fail(f"{counts[t]} {t} gate(s) in the cone")
    cl.numbers += [float(len(gs)), float(dep)] + [float(v) for v in counts.values()]
    return f"{len(gs)} gates, depth {dep}: {gates.counts_text(counts)}"


def _column_cone(chk: _Checker, step: Step, md: Any, cl: Claim, params: dict[str, int]
                 ) -> str:
    from . import gates

    gm = _gate_mod(md)
    net = str(cl.spec["net"])
    if net not in gm.names:
        raise _Fail(f"{net} is not a net of the gate netlist")
    prof = gates.profile(gm, net, md.logic.op_labels)["bits"]
    want_bits = bit_range(cl.spec["bits"], params)
    for b in want_bits:
        if not 0 <= b < len(prof):
            raise _Fail(f"{net} has {len(prof)} bits, no bit {b}")
        p = prof[b]
        where = f"column {b} of {net}"
        for key, got, op in (("gates", p["gates"], "=="), ("max_gates", p["gates"], "<="),
                             ("depth", p["depth"], "=="), ("max_depth", p["depth"], "<=")):
            try:
                _expect(cl, key, got, params, op)
            except _Fail as exc:
                raise _Fail(f"{where}: {exc}") from None
        for t, n in (cl.spec.get("types") or {}).items():
            want = param_value(n, params)
            if p["types"].get(t, 0) != want:
                raise _Fail(f"{where}: {p['types'].get(t, 0)} {t} gate(s), not {want} "
                            f"({gates.counts_text(p['types']) or 'no gates'})")
        for t in cl.spec.get("forbid_types", []) or []:
            if p["types"].get(t):
                raise _Fail(f"{where}: {p['types'][t]} {t} gate(s)")
        for label, n in (cl.spec.get("operator_gates") or {}).items():
            want = param_value(n, params)
            got = sum(v for k, v in p["ops"].items()
                      if re.sub(r"\s*·\s*L\d+$", "", k) == label)
            if got != want:
                have = ", ".join(f"{k}: {v}" for k, v in p["ops"].items()) or "no gates"
                raise _Fail(f"{where}: {got} gate(s) from `{label}`, not {want} ({have})")
    cl.numbers += [float(b) for b in want_bits]
    for k in ("types", "operator_gates"):
        cl.numbers += [float(param_value(v, params)) for v in (cl.spec.get(k) or {}).values()]
    return f"bits {want_bits[0]}..{want_bits[-1]}" if len(want_bits) > 1 else f"bit {want_bits[0]}"


def _eval_wire(chk: _Checker, step: Step, md: Any, cl: Claim, params: dict[str, int]) -> str:
    if md.logic is None:
        raise _Fail(f"{md.name} has no logic view to evaluate")
    if not step.operands:
        raise TourError("eval_wire needs `operands` (or `at` with --waves)")
    from . import logic

    vals = logic.new_values(md.logic.mod)
    srcs = {s.label: s for s in md.logic.sources}
    for k, v in step.operands.items():
        bits = srcs[k].bits
        vals.set_word(bits, v & ((1 << len(bits)) - 1))
    logic.evaluate(md.logic.mod, vals)
    return _wire_result(md, cl, vals, params)


def _wire_result(md: Any, cl: Claim, vals: Any, params: dict[str, int]) -> str:
    mod = md.logic.mod
    net = str(cl.spec["net"])
    port = mod.port(net)
    bits = port.bits if port is not None else mod.names.get(net)
    if not bits:
        raise _Fail(f"{net} is not a port or named net of the word-level netlist")
    w = vals.word(bits)
    if w is None:
        raise _Fail(f"{net} has no value (an input unknown)")
    v = int(w[0])
    if cl.spec.get("signed") and v >> (len(bits) - 1) & 1:
        v -= 1 << len(bits)
    want = param_value(cl.spec["value"], params)
    cl.numbers += [float(want), float(v)]
    if not _cmp(str(cl.spec.get("op", "==")), v, want):
        raise _Fail(f"{net} evaluates to {v}, not {cl.spec.get('op', '==')} {want}")
    return f"{net} = {v}"


def _record_metric(chk: _Checker, step: Step, md: Any, cl: Claim, params: dict[str, int]
                   ) -> str:
    from . import evidence as ev_mod

    ref = str(cl.spec["record"])
    hit, why = chk.records.find(ref)
    if hit is None:
        raise _Fail(why)
    if hit not in step.records:
        raise TourError(f"record {ref} is not cited in this step's records")
    rec = chk.records.row(hit[1])
    got = ev_mod._metric(rec, str(cl.spec["metric"]))
    if got is None:
        have = ", ".join(sorted(rec.get("metrics", {})))
        raise _Fail(f"record {hit[0]} has no metric {cl.spec['metric']} ({have})")
    want = cl.spec["value"]
    if not isinstance(want, (int, float)) or isinstance(want, bool):
        raise TourError("value must be a number")
    tol = float(cl.spec.get("tol", 1e-6))
    cl.numbers += [float(want)]
    if not _cmp(str(cl.spec.get("op", "==")), got, want, tol):
        raise _Fail(f"record {hit[0]}: {cl.spec['metric']} is {got}, not "
                    f"{cl.spec.get('op', '==')} {want}")
    return f"{cl.spec['metric']} = {got}"


_STATIC: dict[str, Callable[..., str]] = {
    "reg_bits": _reg_bits, "fsm_transition": _fsm, "op_fold": _op_fold,
    "gate_cone": _gate_cone, "column_cone": _column_cone, "eval_wire": _eval_wire,
    "record_metric": _record_metric,
}


# ── the notice ──────────────────────────────────────────────────────────────────────────


def sentences(text: str) -> list[str]:
    parts = SENTENCE.split(text.strip())
    out: list[str] = []
    for p in parts:
        if out and ABBREV.search(out[-1]):
            out[-1] += " " + p
        else:
            out.append(p)
    return [p for p in out if p]


def _check_notice(chk: _Checker, step: Step, md: Any, params: dict[str, int], where: str
                  ) -> None:
    text = step.notice
    if len(text) > NOTICE_MAX:
        chk.problem(where, "notice", f"notice is {len(text)} characters (at most {NOTICE_MAX})")
    n = len(sentences(text))
    if n > SENTENCES_MAX:
        chk.problem(where, "notice", f"notice has {n} sentences (one or two)")
    if re.search(r"\n\s*([-*+]|\d+[.)]|\|)\s", "\n" + step.raw_notice):
        chk.problem(where, "notice", "notice is prose: no lists or tables")
    probs: list[refs.Unresolved] = []
    res = _with_records(chk, step)
    step.notice_html = refs.inline(text, res, step.module if md else None, where, probs)
    base = chk.site.audit or chk.site.dossier
    for short, full in step.records:  # an id that starts with a digit reads as an expression
        link = (f'<code class="ref" title="record {escape(full)}"><a href="{escape(base)}#r-'
                f'{escape(full)}">{escape(short)}</a></code>' if base else
                f'<code title="record {escape(full)}">{escape(short)}</code>')
        step.notice_html = step.notice_html.replace(f'<code class="expr">{escape(short)}</code>',
                                                    link)
    for p in probs:
        chk.problem(p.where, p.text, p.reason)
    backed = _backing(chk, step, md, params)
    step.backed = backed
    cited = {short for short, _ in step.records} | {full for _, full in step.records}
    loose = _loose(text, backed, cited)
    if loose:
        chk.problem(where, ", ".join(dict.fromkeys(loose)),
                    "notice states a number no claim, parameter, width or cited record backs")


def _loose(text: str, backed: list[float], skip: set[str]) -> list[str]:
    """Numbers written in ``text`` that none of ``backed`` gives at the precision written."""
    out = []
    for m in NUMBER.finditer(text):
        if m.group(0) in skip:
            continue
        val = float(m.group(1).replace(",", "") + (m.group(2) or ""))
        if val in FREE_NUMBERS:
            continue
        dec = len(m.group(2)) - 1 if m.group(2) else 0
        if not any(_same(val, b, dec) for b in backed):
            out.append(m.group(0))
    return list(dict.fromkeys(out))


def _with_records(chk: _Checker, step: Step) -> refs.Resolver:
    """The resolver, with this step's cited records as names (a backticked record id in
    the notice links to the record)."""
    import copy

    res = copy.copy(chk.res)
    res.names = dict(res.names)
    names = dict(res.names.get(step.module, {}))
    site = chk.site
    for short, full in step.records:
        base = site.audit or site.dossier
        names[short] = refs.Target(f"{base}#r-{full}" if base else "", f"record {full}")
    res.names[step.module] = names
    return res


def _numbers_in(v: Any) -> list[float]:
    out: list[float] = []
    if isinstance(v, dict):
        for k, x in v.items():
            out += _numbers_in(k) + _numbers_in(x)
    elif isinstance(v, list):
        for x in v:
            out += _numbers_in(x)
    elif isinstance(v, str):
        out += [float(m.group(1).replace(",", "") + (m.group(2) or ""))
                for m in NUMBER.finditer(v)]
    elif isinstance(v, (int, float)) and not isinstance(v, bool):
        out.append(float(v))
    return out


def _same(written: float, value: float, dec: int) -> bool:
    return any(round(v, dec) == written for v in (value, abs(value)))


def _backing(chk: _Checker, step: Step, md: Any, params: dict[str, int]) -> list[float]:
    out: list[float] = [float(v) for v in params.values()]
    for cl in step.claims:
        out += cl.numbers + _numbers_in({k: v for k, v in cl.spec.items()
                                         if k not in ("record", "metric")})
        for key in ("value", "cycles", "count", "offset"):
            v = cl.spec.get(key)
            try:
                out.append(float(param_value(v, params)))
            except (TourError, TypeError, ValueError):
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    out.append(float(v))
    out += [float(v) for v in step.operands.values()]
    if step.at:
        for key in ("occurrence", "offset"):
            if isinstance(step.at.get(key), int):
                out.append(float(step.at[key]))
    if md is not None and md.views:
        view = md.views[0][1]
        for p in view.ports:
            out.append(float(p.width))
        for r in view.registers:
            out += [float(r.width), float(r.count), float(r.count * r.width)]
    metrics: list[dict[str, float]] = []
    for _short, full in step.records:
        rec = chk.records.row(full)
        out += [float(v) for v in (rec.get("params") or {}).values()
                if isinstance(v, (int, float)) and not isinstance(v, bool)]
        ms: dict[str, float] = {}
        for k, v in (rec.get("metrics") or {}).items():
            x = v.get("value") if isinstance(v, dict) else v
            if isinstance(x, (int, float)) and not isinstance(x, bool):
                ms[k] = float(x)
                out.append(float(x))
        metrics.append(ms)
    for i, a in enumerate(metrics):  # one metric between two cited records
        for b in metrics[i + 1:]:
            for k in set(a) & set(b):
                for x, y in ((a[k], b[k]), (b[k], a[k])):
                    if y:
                        out += [x / y, (x / y - 1) * 100]
    return out


# ── records ─────────────────────────────────────────────────────────────────────────────


class _Records:
    def __init__(self, root: Path | None) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.short: dict[str, str] = {}
        self.inactive: set[str] = set()
        self.old: dict[str, str] = {}  # superseded id -> the revision
        self._checker: Any = None
        self._all: list[dict[str, Any]] = []
        self.root = root
        path = root / "results" / "records.jsonl" if root else None
        if path is None or not path.is_file():
            return
        from agentsparse import results
        from agentsparse.dossier import evidence as dev

        self._all = results.load(path)
        active = {r["id"] for r in results.active(self._all)}
        self.old = {rid: str((by[0].get("tools") or {}).get("superseded_by", "?"))
                    for rid, by in results.superseded(self._all).items()}
        self.short = dev.short_ids(self._all)
        for r in self._all:
            self.rows[r["id"]] = r
            if r["id"] not in active:
                self.inactive.add(r["id"])

    def find(self, ref: str) -> tuple[tuple[str, str] | None, str]:
        if not self.rows:
            return None, "the study has no records"
        hits = [i for i in self.rows if i == ref or self.short.get(i) == ref
                or (len(ref) >= 6 and i.endswith(ref))]
        if not hits:
            return None, f"no record {ref} in results/records.jsonl"
        if len(hits) > 1:
            return None, f"{ref} names {len(hits)} records: write more of the id"
        rid = hits[0]
        if rid in self.old:  # not wrong: out of date, kept as a comparison
            return None, f"record {ref} is superseded by {self.old[rid]}"
        if rid in self.inactive:
            return None, f"record {ref} is retracted"
        return (self.short.get(rid, rid), rid), ""

    def row(self, rid: str) -> dict[str, Any]:
        return self.rows.get(rid, {})

    def stale(self, rid: str) -> str:
        if self.root is None or not self._all:
            return ""
        if self._checker is None:
            from agentsparse.dossier import staleness

            self._checker = staleness.Checker(self.root, self._all)
        f = self._checker.check(self.rows[rid])
        return "; ".join(f"{a}: {b}" for a, b in f.real[:2]) if f.stale else ""

    def close(self) -> None:
        if self._checker is not None:
            self._checker.close()
            self._checker = None


# ── the trace pass (``--waves``) ────────────────────────────────────────────────────────


class Trace:
    """Values of one test's signals per cycle, read by name (``state_q``, ``u_a.done``,
    ``count_q[3]``; a register's base name finds ``<name>_q``)."""

    def __init__(self, sig: Any, cyc: list[Any], n: int, params: dict[str, int]) -> None:
        self.idx = sig.index()
        self.sigs = sig.sigs
        self.cyc = cyc
        self.n = n
        self.params = params

    def find(self, name: str) -> int | None:
        for cand in (name, name + "_q"):
            if cand in self.idx:
                return self.idx[cand]
        return None

    def value(self, name: str, k: int) -> int | None:
        from agentsparse.hwdoc import vcd

        i = self.find(name)
        if i is None:
            if name in self.params:
                return self.params[name]
            raise TourError(f"`{name}` is not in the trace")
        if not 0 <= k < self.n:
            return None
        return vcd.as_int(vcd.value_at(self.cyc[i], k))

    def code(self, name: str, state: str) -> int | None:
        i = self.find(name)
        if i is None:
            return None
        for code, st in self.sigs[i].states.items():
            if st == state:
                return int(code, 2)
        return None

    def holds(self, tree: ast.Expression, k: int) -> bool:
        return bool(self.eval(tree, k))

    def eval(self, tree: ast.AST, k: int) -> Any:
        return _tnum(tree, self, k)


def _tnum(n: ast.AST, tr: Trace, k: int) -> Any:
    if isinstance(n, ast.Expression):
        return _tnum(n.body, tr, k)
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("rose",
                                                                                 "fell"):
        p = _path(n.args[0])
        if p is None:
            raise TourError("rose()/fell() take a signal")
        now, before = tr.value(p, k), tr.value(p, k - 1) if k > 0 else 0
        if n.func.id == "rose":
            return now == 1 and before == 0
        return now == 0 and before == 1
    if isinstance(n, ast.Compare):  # a state name compared with the state register
        left = n.left
        out = True
        for op, right in zip(n.ops, n.comparators, strict=True):
            a, b = _side(left, right, tr, k), _side(right, left, tr, k)
            sym = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">",
                   ast.GtE: ">="}[type(op)]
            if a is None or b is None:
                return False
            if not OPS[sym](a, b):
                out = False
            left = right
        return out
    if isinstance(n, ast.BoolOp):
        vals = [_tnum(x, tr, k) for x in n.values]
        return all(vals) if isinstance(n.op, ast.And) else any(vals)
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
        return not _tnum(n.operand, tr, k)
    return _num(n, lambda p: tr.value(p, k))


def _side(n: ast.AST, other: ast.AST, tr: Trace, k: int) -> Any:
    if isinstance(n, ast.Constant) and isinstance(n.value, str):
        p = _path(other)
        code = tr.code(p, n.value) if p else None
        if code is None:
            raise TourError(f"'{n.value}' is not a state of {p}")
        return code
    return _tnum(n, tr, k)


def anchor(step: Step, tr: Trace) -> int:
    """The anchor cycle of a step on its test's trace."""
    at = step.at or {}
    occ = int(at.get("occurrence", 1))
    off = int(at.get("offset", 0))
    if "cycle" in at:
        k = int(at["cycle"])
    elif "event" in at:
        tree = _parse(str(at["event"]))
        hits = 0
        k = -1
        for kk in range(tr.n):
            if tr.holds(tree, kk) and (kk == 0 or not tr.holds(tree, kk - 1)):
                hits += 1
                if hits == occ:
                    k = kk
                    break
        if k < 0:
            raise TourError(f"`{at['event']}` becomes true {hits} time(s) in the test, not "
                            f"{occ}")
    else:
        raise TourError("`mark` anchors are resolved by the waveform (bench.mark stamps)")
    k += off
    if not 0 <= k < tr.n:
        raise TourError(f"the anchor ({k}) is outside the test's {tr.n} cycles")
    return k


def _value(v: Any, tr: Trace, name: str, params: dict[str, int]) -> int:
    if isinstance(v, str) and re.match(r"^[A-Z][A-Z0-9_]*$", v) and tr.code(name, v) is not \
            None:
        return int(tr.code(name, v) or 0)
    return param_value(v, params)


def check_trace_claims(step: Step, tr: Trace, k0: int, md: Any) -> None:
    """Family A claims (and eval_wire with ``at``) at the step's anchor ``k0``."""
    params = tr.params
    for cl in step.claims:
        if cl.status != "trace":
            continue
        try:
            obs = _trace_claim(step, cl, tr, k0, md, params)
        except _Fail as exc:
            cl.status, cl.observed = "fail", str(exc)
        except TourError as exc:
            cl.status, cl.observed = "error", str(exc)
        else:
            cl.status, cl.observed = "ok", obs


def _trace_claim(step: Step, cl: Claim, tr: Trace, k0: int, md: Any,
                 params: dict[str, int]) -> str:
    s = cl.spec
    op = str(s.get("op", "=="))
    if cl.kind in ("signal_at", "signal_hold"):
        name = str(s["signal"])
        want = _value(s["value"], tr, name, params)
        cl.numbers.append(float(want))
        k = k0 + int(s.get("offset", 0))
        got = tr.value(name, k)
        if got is None:
            raise _Fail(f"{name} is unknown (x) at cycle {k}")
        if s.get("signed"):
            w = tr.sigs[tr.find(name) or 0].width
            if got >> (w - 1) & 1:
                got -= 1 << w
        if cl.kind == "signal_at":
            if not _cmp(op, got, want):
                raise _Fail(f"{name} is {got} at cycle {k}, not {op} {want}")
            return f"{name} = {got} at cycle {k}"
        cycles = param_value(s["cycles"], params)
        cl.numbers.append(float(cycles))
        held = 0
        while k + held < tr.n and tr.value(name, k + held) == want:
            held += 1
        exact = bool(s.get("exact", True))
        if held < cycles or (exact and held != cycles):
            raise _Fail(f"{name} holds {want} for {held} cycle(s) from cycle {k}, not "
                        f"{cycles}")
        if exact and k > 0 and tr.value(name, k - 1) == want:
            raise _Fail(f"{name} already holds {want} at cycle {k - 1}")
        return f"{name} = {want} on cycles {k}..{k + held - 1}"
    if cl.kind == "event_span":
        if s["from"] == "@anchor":
            kf = k0
        else:
            ft = _parse(str(s["from"]))
            kf = next((kk for kk in range(k0, tr.n) if tr.holds(ft, kk)), -1)
            if kf < 0:
                raise _Fail(f"`{s['from']}` never holds from cycle {k0}")
        tt = _parse(str(s["to"]))
        kt = next((kk for kk in range(kf + 1, tr.n) if tr.holds(tt, kk)), -1)
        if kt < 0:
            raise _Fail(f"`{s['to']}` never holds after cycle {kf}")
        want = param_value(s["cycles"], params)
        cl.numbers += [float(want), float(kt - kf)]
        if not _cmp(op, kt - kf, want):
            raise _Fail(f"{kt - kf} cycle(s) (cycle {kf} to {kt}), not {op} {want}")
        return f"{kt - kf} cycles, {kf} to {kt}"
    if cl.kind == "count_in_span":
        ut = _parse(str(s["until"]))
        ku = next((kk for kk in range(k0, tr.n) if tr.holds(ut, kk)), -1)
        if ku < 0:
            raise _Fail(f"`{s['until']}` never holds from cycle {k0}")
        wt = _parse(str(s["when"]))
        got = sum(1 for kk in range(k0, ku + 1) if tr.holds(wt, kk))
        want = param_value(s["count"], params)
        cl.numbers += [float(want), float(got)]
        if not _cmp(op, got, want):
            raise _Fail(f"`{s['when']}` on {got} cycle(s) from {k0} to {ku}, not {op} {want}")
        return f"{got} cycle(s), {k0} to {ku}"
    if cl.kind == "eval_wire":
        from . import logic

        if md.logic is None:
            raise _Fail(f"{md.name} has no logic view")
        vals = logic.new_values(md.logic.mod)
        for src in md.logic.sources:
            i = tr.find(src.trace) if src.trace else None
            if i is None:
                continue
            v = tr.value(src.trace, k0)
            if v is not None:
                vals.set_word(src.bits, v)
        logic.evaluate(md.logic.mod, vals)
        return _wire_result(md, cl, vals, params) + f" at cycle {k0}"
    raise TourError(f"{cl.kind} is not a trace claim")


def pins(site: Any, md: Any) -> Callable[[str, Any, list[Any], int], list[tuple]] | None:
    """For ``wave.extract``: per test of ``md``, the anchors of the tour's steps on it
    (``(cycle, before, after, label)``), which the waveform keeps whatever its budget.
    The steps' trace claims are checked on the full trace on the way."""
    tour = getattr(site, "tour", None)
    if tour is None:
        return None
    steps = [s for s in tour.steps if s.module == md.name and s.at]
    if not steps:
        return None
    params = {k: v for k, v in site.point.items() if isinstance(v, int)}
    if md.views:
        params.update({k: v for k, v in md.views[0][1].params.items() if isinstance(v, int)})

    def fn(test: str, sig: Any, cyc: list[Any], n: int) -> list[tuple]:
        out = []
        tr = Trace(sig, cyc, n, params)
        for s in steps:
            if (s.at or {}).get("test") != test:
                continue
            try:
                k = anchor(s, tr)
            except TourError as exc:
                s.anchor_note = str(exc)
                continue
            s.k = k
            s.anchor_note = f"cycle {k} of {test}"
            check_trace_claims(s, tr, k, md)
            out.append((k, s.window[0], s.window[1], f"tour {s.index + 1}: {s.id}"))
        return out

    return fn


def finish(site: Any) -> None:
    """After the waveforms: steps whose anchor was not found or kept, and trace claims that
    were not checked, are problems."""
    tour = getattr(site, "tour", None)
    if tour is None:
        return
    tour.traced = True
    for s in tour.steps:
        where = f"tour.toml:{s.id}"
        if not s.at:
            continue
        md = site.modules.get(s.module)
        mw = md.wave if md is not None else None
        test = (s.at or {}).get("test")
        if mw is not None:
            names = [t.name for t in mw.tests]
            if test in names:
                s.test_index = names.index(test)
                tw = mw.tests[s.test_index]
                if s.k is not None and not any(a <= s.k < b for a, b in tw.segs):
                    _flag(site, s, where, str(s.k), "the anchor cycle fell into a gap of "
                          "the waveform")
        if s.k is None:
            why = s.anchor_note or (md.wave_note if md is not None and md.wave_note else
                                    "the test has no trace")
            _flag(site, s, where, str(test), f"no anchor on the trace: {why}")
            for cl in s.claims:
                if cl.status == "trace":
                    cl.status, cl.observed = "error", "not checked: no anchor"
            continue
        for cl in s.claims:
            if cl.status in ("fail", "error"):
                _flag(site, s, where, cl.text or cl.kind, cl.observed)


def _flag(site: Any, s: Step, where: str, text: str, reason: str) -> None:
    site.problems.append(refs.Unresolved(where, text, reason))
    s.ok = False


# ── page data ───────────────────────────────────────────────────────────────────────────


def page_data(tour: Tour) -> list[dict[str, Any]]:
    """What the page's tour controller needs per step (no HTML: the step texts are
    rendered into the page, escaped)."""
    out = []
    for s in tour.steps:
        d: dict[str, Any] = {"id": s.id, "mod": s.module, "view": s.view,
                             "sigs": s.signals}
        if s.view in TAB:
            d["tab"] = TAB[s.view]
        if s.fsm_reg:
            d["reg"] = s.fsm_reg
        if s.cone_net:
            d["net"] = s.cone_net
        if s.profile_net:
            d["prof"] = s.profile_net
        if s.unfold:
            d["unfold"] = True
        if s.operands:
            d["ops"] = [f"{k}={v}" for k, v in s.operands.items()]
        if s.k is not None and s.test_index is not None:
            d["t"], d["k"], d["win"] = s.test_index, s.k, list(s.window)
        out.append(d)
    return out


def claim_html(cl: Claim) -> str:
    mark = {"ok": "✓", "fail": "✗", "error": "✗", "trace": "…", "pending": "…"}[cl.status]
    tip = {"ok": "checked", "fail": "does not hold", "error": "cannot be checked",
           "trace": "checked on the trace: build with --waves",
           "pending": "not checked"}[cl.status]
    obs = f' <span class="obs">({escape(cl.observed)})</span>' if cl.observed else ""
    return (f'<li class="cl {cl.status}" title="{escape(tip)}"><span class="mk">{mark}</span> '
            f"<code>{escape(cl.kind)}</code> {escape(cl.text)}{obs}</li>")
