"""Pairing at a matched metric (study.toml ``[baseline] match``): a candidate set against
the baseline variant at the nearest value of a stated metric, not at equal parameters.

An accuracy-and-traffic study compares allocations at the same bytes read: "tiers 4:32"
against uniform 8-bit pages "tiers 8:16" at the byte budget both spend. Their parameters
differ by construction, so parameter pairing (``results.vs_baseline``) finds nothing, and
the eager dense baseline is not the comparison the question asks for. ::

    [baseline]
    params    = {tiers = "8:16"}         # the baseline variant: records at these values
    match     = "bytes_per_token_kv_head"
    tolerance = 0.06                     # largest relative gap of the match metric

Points are grouped over their replicates (``seed``) first (:mod:`agentsparse.results.
table_groups`): a point's value is the mean over its seeds, with their count ``n``. The
baseline points are those at ``[baseline] params`` (any role), and records of role
``baseline``. Each candidate point carrying the compared metric and the match metric
pairs with the baseline point of the same link, tier and workload whose match value is
nearest (relative gap ``|c - b| / |b|``), when that gap is within the tolerance; ties go
to the baseline sharing more parameters with it, then the later one. Every pair keeps
both match values and the gap, so the reader sees how matched it is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from agentsparse.results import table_groups

from .tradeoff import REPLICATE_PARAMS

Row = dict[str, Any]

DEFAULT_TOLERANCE = 0.01


@dataclass(frozen=True)
class Spec:
    metric: str  # the match metric
    tolerance: float
    params: dict[str, Any]  # the baseline variant's values


def spec(baseline: dict[str, Any]) -> Spec | None:
    """The ``[baseline] match`` of a study (``Study.baseline``), or ``None``."""
    m = baseline.get("match")
    if not m:
        return None
    tol = baseline.get("tolerance", DEFAULT_TOLERANCE)
    return Spec(str(m), float(tol) if isinstance(tol, int | float) else DEFAULT_TOLERANCE,
                dict(baseline.get("params") or {}))


@dataclass
class Point:
    """One design point over its replicates: the mean of each metric, the ids."""

    params: dict[str, Any]
    variant: str
    role: str
    link: str
    tier: str
    workload: str
    ids: list[str]
    n: int
    values: dict[str, float] = field(default_factory=dict)  # metric -> mean
    low: dict[str, float] = field(default_factory=dict)
    high: dict[str, float] = field(default_factory=dict)

    def key(self) -> tuple[str, str, str]:
        return (self.link, self.tier, self.workload)


@dataclass
class Pair:
    cand: Point
    base: Point
    metric: str  # the compared metric
    match: str  # the match metric
    gap: float  # (cand - base) / base of the match metric

    @property
    def ratio(self) -> float | None:
        b = self.base.values.get(self.metric)
        c = self.cand.values.get(self.metric)
        return c / b if b and c is not None else None


def points(rows: list[Row]) -> list[Point]:
    """The records as design points over their replicates."""
    reps = sorted({k for r in rows for k in r.get("params", {}) if k in REPLICATE_PARAMS})
    out = []
    for g in table_groups.group(rows, reps):
        p = Point(dict(g["params"]), g["variant"], str(g.get("role") or ""),
                  str(g.get("link") or ""), str(g.get("tier") or ""),
                  str(g.get("workload") or ""), list(g["ids"]), int(g["n"]))
        for name, agg in g["metrics"].items():
            p.values[name], p.low[name], p.high[name] = agg["mean"], agg["min"], agg["max"]
        out.append(p)
    return out


def is_baseline(p: Point, s: Spec) -> bool:
    if p.role == "baseline":
        return True
    return bool(s.params) and all(p.params.get(k) == v for k, v in s.params.items())


def pairs(rows: list[Row], metric: str, s: Spec) -> list[Pair]:
    """Each candidate point carrying ``metric`` and the match metric with its nearest
    baseline point (module docstring), in the order of the records."""
    pts = [p for p in points([r for r in rows if r.get("ok")])
           if metric in p.values and s.metric in p.values]
    bases = [p for p in pts if is_baseline(p, s)]
    out: list[Pair] = []
    for c in pts:
        if is_baseline(c, s):
            continue
        best: tuple[tuple, Pair] | None = None
        for i, b in enumerate(bases):
            bm = b.values[s.metric]
            if b.key() != c.key() or not bm:
                continue
            gap = (c.values[s.metric] - bm) / abs(bm)
            if abs(gap) > s.tolerance + 1e-12:
                continue
            shared = sum(1 for k, v in c.params.items() if b.params.get(k) == v)
            rank = (abs(gap), -shared, -i)
            if best is None or rank < best[0]:
                best = (rank, Pair(c, b, metric, s.metric, gap))
        if best is not None:
            out.append(best[1])
    return out


def label(p: Point, against: Point | None = None) -> str:
    """The point named by the parameters it differs in from ``against`` (all of them
    without one), seeds left out."""
    keys = [k for k in p.params if against is None or against.params.get(k) != p.params[k]]
    keys += [k for k in (against.params if against else {}) if k not in p.params]
    from .evidence import fmt

    parts = [f"{k} = {fmt(p.params[k])}" if k in p.params else f"no {k}" for k in keys]
    return ", ".join(parts) or "the same point"


MAX_ROWS = 16  # baseline and candidate rows of the matched table


def base_label(p: Point, bases: list[Point], s: Spec) -> str:
    """A baseline point named by the ``[baseline] params`` and the parameters the
    baseline points of the table differ in."""
    from .evidence import fmt

    keys = list(s.params) + [k for k in dict.fromkeys(k for b in bases for k in b.params)
                             if k not in s.params
                             and len({fmt(b.params.get(k)) for b in bases}) > 1]
    return ", ".join(f"{k} = {fmt(p.params[k])}" if k in p.params else f"no {k}"
                     for k in keys)


def table(rows: list[Row], s: Spec) -> Any:
    """The brief's trade-off table at the matched metric (a :class:`.tradeoff.TradeOff`
    with ``source = "matched"``): per baseline point, its row and then each candidate
    paired with it (nearest match value first), the task metric and the match metric as
    columns; ``None`` when no candidate pairs."""
    from . import present
    from .evidence import fmt
    from .tradeoff import Cell, Column, TableRow, TradeOff

    task = next((m.name for m in present.METRICS if m.group == "task"
                 and any(m.name in r.get("metrics", {}) for r in rows)), None)
    if task is None:
        return None
    found = pairs(rows, task, s)
    if not found:
        return None
    by_id = {r["id"]: r for r in rows}
    t = TradeOff([], {}, "matched")
    tiers = sorted({p.cand.tier for p in found})
    t.columns = [Column(task, tiers[0]), Column(s.metric, tiers[0])]
    groups: dict[int, list[Pair]] = {}
    order: list[Point] = []
    for p in found:
        k = next((i for i, b in enumerate(order) if b is p.base), None)
        if k is None:
            order.append(p.base)
            k = len(order) - 1
        groups.setdefault(k, []).append(p)

    def cell(pt: Point, m: str, base: Point | None) -> Cell:
        v = pt.values[m]
        text = present.value_text(m, v) + (f" n={pt.n}" if pt.n > 1 else "")
        c = Cell(v, text, ids=[pt.ids[-1]])
        if any((by_id.get(i) or {}).get("estimated") for i in pt.ids):
            c.marks.append("estimated")
        if base is not None and m in base.values:
            c.ratio = present.ratio_text(m, v, base.values[m]) if m == task else \
                f"{(v - base.values[m]) / abs(base.values[m]) * 100:+.1f} %"
            c.ratio_value = present.ratio_value(m, v, base.values[m])
            c.ids.append(base.ids[-1])
        return c

    shown = 0
    for k, base in enumerate(order):
        if shown >= MAX_ROWS:
            break
        i = len(t.rows)
        t.rows.append(TableRow((), "Baseline: " + base_label(base, order, s), "baseline"))
        t.cells[(i, 0)] = cell(base, task, None)
        t.cells[(i, 1)] = cell(base, s.metric, None)
        shown += 1
        for p in sorted(groups[k], key=lambda p: p.cand.values[s.metric]):
            if shown >= MAX_ROWS:
                break
            i = len(t.rows)
            t.rows.append(TableRow((), label(p.cand, base), "candidate"))
            t.cells[(i, 0)] = cell(p.cand, task, base)
            t.cells[(i, 1)] = cell(p.cand, s.metric, base)
            shown += 1
    t.left_out = ([f"{len(found) + len(order) - shown} more matched point(s)"]
                  if len(found) + len(order) > shown else [])
    t.points_text = (
        "Rows: each baseline point (study.toml `[baseline]`, "
        + ", ".join(f"{k} = {fmt(v)}" for k, v in s.params.items())
        + f") and below it the candidates paired with it at the nearest "
        f"{present.metric(s.metric).label} within {fmt(s.tolerance * 100)} % (`[baseline] "
        f"match`), named by what differs. A value over several seeds is their mean, n "
        f"the count. In the {present.metric(s.metric).label} column the % is the gap to "
        "the baseline's value.")
    return t
