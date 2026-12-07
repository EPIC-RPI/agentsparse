"""The contract's optional "Boundary and state" section against the records (brief.md 1.1).

The state inventory gives the storage the algorithm implies as formulas of the parameters
(``N_BINS * CNT_W``). :func:`check` evaluates every formula at each recorded cost point of
the study's own unit, sums the flip-flop items and the memory items, and puts the sums
beside the measured ``ff`` (FPGA) or ``seq_cells`` (ASIC) and the memory the FPGA record
used. A gap of more than :data:`GAP` either way is a *question* for the author: never a
failure, never an exit code. Expectations ("about 3 times the baseline in `ff`") are
predictions, put beside the measured ratios; a miss has no consequence.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Any

from agentsparse import results
from agentsparse.project.tiers import rank, when

from .docs import BoundaryState

Row = dict[str, Any]

# measured / inventory above GAP or below 1 / GAP is asked about; the question says so
GAP = 2.0
# FPGA memory capacity per unit of the utilisation metrics (an upper bound on the bits
# held: a memory occupies whole tiles)
MEMORY_BITS = {"bram_tiles": 36 * 1024, "uram": 288 * 1024, "lut_as_memory": 64}

_BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
           ast.Pow: operator.pow}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def _clog2(n: float) -> int:
    return max(0, (int(math.ceil(n)) - 1).bit_length())


def _bits(n: float) -> int:
    return int(n).bit_length()


FUNCTIONS = {"clog2": _clog2, "bits": _bits, "max": max, "min": min, "ceil": math.ceil,
             "floor": math.floor}


class FormulaError(ValueError):
    pass


def _normalise(text: str) -> str:
    s = text.replace("×", "*").replace("·", "*").replace("^", "**")
    s = re.sub(r"(?<=[\w)])\s+x\s+(?=[\w(])", " * ", s)  # "129 x 13"
    return re.sub(r"\s*\bbits?\b\s*$", "", s.strip())  # a trailing unit word


def parse(text: str) -> ast.Expression:
    """The formula as an expression tree of numbers, parameter names, ``+ - * / // % **``
    and the functions of :data:`FUNCTIONS`; anything else is a :class:`FormulaError`."""
    try:
        tree = ast.parse(_normalise(text), mode="eval")
    except SyntaxError as exc:
        raise FormulaError(f"`{text}` is not a formula ({exc.msg})") from None
    for node in ast.walk(tree):
        ok = isinstance(node, ast.Expression | ast.BinOp | ast.UnaryOp | ast.Name | ast.Load
                        | ast.Call | ast.operator | ast.unaryop) or (
            isinstance(node, ast.Constant) and isinstance(node.value, int | float)
            and not isinstance(node.value, bool))
        if isinstance(node, ast.BinOp) and type(node.op) not in _BINOPS:
            ok = False
        if isinstance(node, ast.UnaryOp) and type(node.op) not in _UNARY:
            ok = False
        if isinstance(node, ast.Call) and not (
                isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS
                and not node.keywords):
            ok = False
        if not ok:
            raise FormulaError(f"`{text}`: only numbers, parameter names, + - * / // % ** "
                               f"and {', '.join(FUNCTIONS)} are allowed")
    return tree


def names(text: str) -> set[str]:
    """Parameter names a formula reads."""
    tree = parse(text)
    calls = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and id(n) not in calls}


def evaluate(text: str, params: dict[str, Any]) -> float:
    """The formula's value with ``params``; an unknown name is a :class:`FormulaError`."""
    def ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in params:
                raise FormulaError(f"`{text}`: no parameter `{node.id}` at this point")
            v = params[node.id]
            if isinstance(v, bool) or not isinstance(v, int | float):
                raise FormulaError(f"`{text}`: parameter `{node.id}` = {v!r} is not a number")
            return v
        if isinstance(node, ast.BinOp):
            return _BINOPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp):
            return _UNARY[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call):
            assert isinstance(node.func, ast.Name)
            return FUNCTIONS[node.func.id](*(ev(a) for a in node.args))
        raise FormulaError(f"`{text}`: cannot evaluate")  # parse() admits nothing else

    try:
        return ev(parse(text))
    except ZeroDivisionError:
        raise FormulaError(f"`{text}`: division by zero") from None


def _num(v: Any) -> float | None:
    return float(v) if isinstance(v, int | float) and not isinstance(v, bool) else None


@dataclass
class StatePoint:
    """One recorded cost point beside the inventory."""

    rec: Row
    metric: str  # "ff" or "seq_cells"
    measured: float
    ff_bits: float | None  # inventory sum of the flip-flop items (None: not evaluable)
    memory_bits: float | None
    memory_capacity: float | None  # FPGA memory used, in bits (an upper bound)
    label: str = ""  # the point, as the parameters that vary between the rows
    error: str = ""
    question: str = ""

    @property
    def ratio(self) -> float | None:
        return self.measured / self.ff_bits if self.ff_bits else None


@dataclass
class StateCheck:
    points: list[StatePoint] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)  # formulas that cannot be read
    # cost records whose parameters lack a name the formulas read: (record, names)
    skipped: list[tuple[Row, list[str]]] = field(default_factory=list)

    @property
    def questions(self) -> list[StatePoint]:
        return [p for p in self.points if p.question]


def _latest_cost(rows: list[Row], is_unit) -> list[Row]:
    latest: dict[tuple, Row] = {}
    for r in sorted(rows, key=when):
        if (r.get("ok") and r.get("link") == "cost" and r.get("role") == "candidate"
                and results.kind_of(r) == "measurement" and is_unit(r)
                and not (r.get("tools") or {}).get("fit")  # asp fit: the whole kernel
                and (_num(results.value(r, "ff")) is not None
                     or _num(results.value(r, "seq_cells")) is not None)):
            latest[(r["tier"], results.point_key(r))] = r
    return sorted(latest.values(), key=lambda r: (r["tier"], when(r)))


def point_labels(recs: list[Row]) -> dict[str, str]:
    """``K = 704`` per record id: the parameters that take more than one value among the
    records (and the design's name when there are several); empty when one point."""
    keys: dict[str, set[str]] = {}
    for r in recs:
        for k, v in (r.get("params") or {}).items():
            if not isinstance(v, dict):
                keys.setdefault(k, set()).add(_fmt(v))
    vary = [k for k, vals in keys.items() if len(vals) > 1]
    from .tradeoff import design_module

    designs = {design_module(r) for r in recs}
    out = {}
    for r in recs:
        p = r.get("params") or {}
        parts = [f"`{design_module(r)}`"] if len(designs) > 1 else []
        out[r["id"]] = ", ".join(parts + [f"{k} = {_fmt(p[k])}" for k in vary if k in p])
    return out


def _fmt(v: Any) -> str:
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return f"{v:,}" if isinstance(v, int) and not isinstance(v, bool) else str(v)


def check(bs: BoundaryState, rows: list[Row], is_unit) -> StateCheck:
    """Evaluate the inventory at each recorded cost point of the unit (``is_unit(rec)``),
    the latest record per tier and point, with the record's own parameters. A record that
    lacks a name the formulas read (an older parameter set, or another design) is listed
    as not evaluated, never filled in from ``model/config.py``."""
    out = StateCheck()
    used: set[str] = set()
    for item in bs.state:
        try:
            used |= names(item.formula)
        except FormulaError as exc:
            out.problems.append(f"state `{item.name}`: {exc}")
    if not bs.state or out.problems:
        return out
    evaluable = []
    for r in _latest_cost(rows, is_unit):
        lacks = sorted(used - set(r.get("params") or {}))
        if lacks:
            out.skipped.append((r, lacks))
        else:
            evaluable.append(r)
    labels = point_labels(evaluable)
    for r in evaluable:
        params = r.get("params") or {}
        metric = "ff" if _num(results.value(r, "ff")) is not None else "seq_cells"
        measured = _num(results.value(r, metric)) or 0.0
        cap = None
        if any(results.value(r, m) is not None for m in MEMORY_BITS):
            cap = sum((_num(results.value(r, m)) or 0.0) * b for m, b in MEMORY_BITS.items())
        pt = StatePoint(r, metric, measured, None, None, cap, labels.get(r["id"], ""))
        try:
            pt.ff_bits = float(sum(evaluate(i.formula, params) for i in bs.state
                                   if not i.memory))
            pt.memory_bits = float(sum(evaluate(i.formula, params) for i in bs.state
                                       if i.memory))
        except (FormulaError, TypeError, ValueError, OverflowError) as exc:
            pt.error = str(exc)
        else:
            pt.question = _question(pt)
        out.points.append(pt)
    return out


def _question(pt: StatePoint) -> str:
    where = (f"{pt.label}, " if pt.label else "") + f"`{pt.rec['tier']}`, {{rec:{pt.rec['id']}}}"
    asks = []
    ratio = pt.ratio
    if ratio is not None and (ratio > GAP or ratio < 1 / GAP):
        asks.append(f"`{pt.metric}` = {pt.measured:,.0f} ({where}) is {ratio:.2f}× the "
                    f"{pt.ff_bits:,.0f} flip-flop bits of the contract's state inventory "
                    f"(asked above {GAP:g}× or below 1/{GAP:g}): what accounts for the "
                    "difference?")
    if pt.memory_bits and pt.memory_capacity is not None:
        if pt.memory_capacity == 0:
            asks.append(f"the inventory puts {pt.memory_bits:,.0f} bits in memory but the "
                        f"record ({where}) uses no BRAM, URAM or LUTRAM: are they in "
                        "flip-flops?")
        elif pt.memory_bits > pt.memory_capacity:
            asks.append(f"the inventory puts {pt.memory_bits:,.0f} bits in memory, more than "
                        f"the {pt.memory_capacity:,.0f} bits of memory the record ({where}) "
                        "uses: where are the rest?")
    return " ".join(asks)


# --- expectations -------------------------------------------------------------------------


@dataclass
class Measured:
    ratio: float
    label: str
    tier: str
    cand: str
    base: str


def measured_ratios(metric: str, rows: list[Row], is_unit,
                    where: dict[str, list[Any]] | None = None,
                    revision: Any = None) -> list[Measured]:
    """The latest paired candidate/baseline ratio of ``metric`` per tier and point, for the
    study's own unit (results.vs_baseline pairing), highest tier first. ``where`` (an
    expectation's ``at NAME = V``) keeps the points whose params take one of the values.
    ``revision``: the design revision of a record (``results.vs_baseline``); a pair across
    revisions (``cross_revision``) is no measured ratio."""
    latest: dict[tuple, tuple[Row, Row, float]] = {}
    by_id = {r["id"]: r for r in rows}
    for pair in results.vs_baseline(rows, metric, revision=revision):
        cand = by_id.get(pair["candidate_id"])
        if pair["ratio"] is None or pair.get("cross_revision") or cand is None or \
                not is_unit(cand):
            continue
        params = cand.get("params") or {}
        if where and not all(params.get(k) in vs for k, vs in where.items()):
            continue
        if results.kind_of(cand) != "measurement":
            continue
        key = (cand["tier"], results.point_key(cand))
        if pair["baseline_id"] in by_id and (key not in latest
                                             or when(cand) >= when(latest[key][0])):
            latest[key] = (cand, by_id[pair["baseline_id"]], float(pair["ratio"]))
    pairs = sorted(latest.values(), key=lambda cb: (-rank(cb[0]["tier"]), when(cb[0])))
    labels = point_labels([c for c, _, _ in pairs])
    return [Measured(r, labels.get(cand["id"], ""), cand["tier"], cand["id"], base["id"])
            for cand, base, r in pairs]
