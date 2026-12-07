"""The trade-off table of the brief: the study's canonical design points against the
baseline, one headline number per cell, generated from records.

**Rows.** The baseline first, then one row per canonical design point of the study's own
unit: the points the contract's evidence plan names (``K = 704, 1056, 1408``; a
parameter named with one value, ``at N_IN = 5632``, fixes it), else the parameter the
records sweep most. Only the top-level unit counts: records about the top module, a
parameterisation of it (a module named ``<top>_*``, such as a generated cell), or a harness
scope whose cell is one; submodules and other designs stay in the audit. A record's point
is its ``params`` over its cell sidecar's ``[params]`` (a per-variant cell states its
``K`` there). A cost record that does not carry a row parameter does not depend on it
and fills every row of that parameter (a behaviour or task record must state it). A
record that states another value of a fixed parameter is left out, and one that states
the fixed value wins over one that does not.

**Columns.** The headline metrics that exist (:mod:`.present`), each at one tier: the
best evidence (measured before estimated; routed before synthesised for cost), so a column
header states its tier. A harness scope (``SCOPE``) or memory preset (``memory``) splits a
column. When records of one column differ in another parameter (``LAYERS``), a workload
or a projection run, the value covering the most rows is shown (then the one covering the
baseline, then the latest) and the others are named under the table.

**Cells.** One number; its ratio against the baseline beside it (the record
``vs_baseline`` pairs with it, else the baseline row's number at the same tier when that
is one value); markers for estimated, provisional, failed and stale; the record ids of
both. A row without a record in a column reads *not measured*.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from agentsparse import results
from agentsparse.asic.platform import DEFAULT_CORNER
from agentsparse.project import landing
from agentsparse.project.tiers import rank, when

from . import present
from .evidence import (
    ACTIVITY_PREFERENCE,
    fmt,
    ran_other_design,
    stated_label,
)

Row = dict[str, Any]

# Parameters that describe where or how a record was taken, not the design point.
CONTEXT_PARAMS = frozenset({"clk_mhz", "CLK_MHZ", "corner", "SCOPE", "memory", "SEARCH"})
# Parameters that describe the run rather than the design: stated on one side only, they
# still make a ratio unlike (unlike()); a design knob only one side has does not.
ONE_SIDED_CONTEXT = CONTEXT_PARAMS | {"activity"}


def package_release(package: str) -> str:
    """``source.package`` without its local part: ``0.2.0.dev0+1a2b3c4.dirty`` ->
    ``0.2.0.dev0``."""
    return str(package).split("+", 1)[0]


# Parameters that name a replicate of the workload (another random draw), never a design
# point: a column shows one of them, never a row per seed.
REPLICATE_PARAMS = frozenset({"seed", "SEED", "sim_seed"})


def _traffic() -> dict[str, Any]:
    from agentsparse.harness.stream.records import TRAFFIC_PARAMS

    return TRAFFIC_PARAMS


# The harness's traffic modes (stream source and consumer): the workload a point is
# measured under. Never the swept parameter a table's rows are chosen by (an evidence plan
# naming their points still chooses them); held at the full-rate default where they vary.
TRAFFIC_PARAMS = frozenset(_traffic())
SPLIT_PARAMS = ("SCOPE", "memory")
SCOPE_ORDER = ("cell", "datapath", "core", "workload", "model")
HARNESS_WRAPPERS = frozenset({"replay_core", "replay_datapath"})
MAX_COLUMNS = 10
MAX_SPLITS = 3
COST_GROUPS = ("fpga", "asic")
COST_TIERS = frozenset({"est_fpga", "est_hls", "synth_fpga", "route_fpga", "synth_asic",
                        "route_asic"})


def is_cost_record(r: Row) -> bool:
    return r.get("link") == "cost" or r.get("tier") in COST_TIERS


def is_kernel_fit(r: Row) -> bool:
    """An ``asp fit`` record (``tools.fit``): the kernel placed and routed with its shell and
    every unit of it (``tools.fit_units``), not the unit alone. Never a cell of the unit's
    row in the default table; its share of the unit, where recorded, is ``*__<instance>``."""
    return bool((r.get("tools") or {}).get("fit"))


def is_tb_param(k: str, tb_params: frozenset[str] = frozenset()) -> bool:
    return k.startswith("TB_") or k in tb_params


def cost_violation(r: Row) -> str | None:
    """Why a cost record misses setup or hold timing or violates DRC at its own clock, or
    ``None`` (:func:`agentsparse.results.query.cost_violation`, the one rule: the dossier
    and ``results.select(ok=True)`` read such a record as failed whatever its ``ok``)."""
    from agentsparse.results.query import cost_violation as rule

    return rule(r)


@dataclass
class Cell:
    value: Any = None
    text: str = ""
    ratio: str = ""
    ratio_value: float | None = None
    ids: list[str] = field(default_factory=list)  # the record shown, then its baseline
    marks: list[str] = field(default_factory=list)  # estimated, provisional, failed
    band: str = ""  # a projection band, quoted instead of the nominal alone
    # why its ratio divides by a baseline recorded differently (mark "unlike")
    unlike: list[str] = field(default_factory=list)
    # the records of each replicate (seed) when the value is their mean (text "n=<k>")
    replicates: list[str] = field(default_factory=list)


@dataclass
class Column:
    metric: str
    tier: str
    split: tuple[tuple[str, Any], ...] = ()
    chosen: dict[str, str] = field(default_factory=dict)  # dimension -> value shown
    others: dict[str, list[str]] = field(default_factory=dict)  # dimension -> not shown
    # why the column is not at the highest tier its candidates hold (the baseline has no
    # record there: the highest tier where both are recorded), said under the table
    tier_note: str = ""

    @property
    def info(self) -> present.Metric:
        return present.metric(self.metric)

    show_scope: bool = True  # name the scope (only when the metric has several)

    def header(self) -> str:
        split = ", ".join(str(v) for k, v in self.split
                          if k != "SCOPE" or self.show_scope)
        return self.info.header() + (f" [{split}]" if split else "")


@dataclass
class TableRow:
    key: tuple
    label: str
    role: str


@dataclass
class TradeOff:
    row_params: list[str]
    fixed: dict[str, Any]
    source: str  # "evidence plan" | "swept parameter" | "single point"
    rows: list[TableRow] = field(default_factory=list)
    columns: list[Column] = field(default_factory=list)
    cells: dict[tuple[int, int], Cell] = field(default_factory=dict)
    folded: list[str] = field(default_factory=list)  # "DSP 0 at every point (route_fpga)"
    dropped: list[str] = field(default_factory=list)  # columns left to the audit
    left_out: list[str] = field(default_factory=list)  # designs not in the table
    values: dict[str, list[Any]] = field(default_factory=dict)  # row parameter -> values
    # columns of one row measured at different points ("N_OUT: 2,048 in Perplexity, 16 in
    # LUT"): said under the table, since a row reads as one design point
    mixed: list[str] = field(default_factory=list)
    # evidence-plan points no record carrying the entry's metrics states (not the rows)
    plan_unused: dict[str, list[Any]] = field(default_factory=dict)
    # cells whose ports were timed otherwise than the study declares: (row, column) ->
    # how they were timed ("untimed", "in 1 ns / out 1 ns"), and what is declared
    ports_otherwise: dict[tuple[int, int], str] = field(default_factory=dict)
    ports_declared: str = ""
    # where each fixed parameter's value came from: "study.toml [dossier] fixed", "the
    # evidence plan", "model/config.py" or "most records"
    fixed_from: dict[str, str] = field(default_factory=dict)
    held_note: str = ""  # why a value the study's config holds was not held
    # how the synthesis cells' ports were timed: timing text -> the columns (and rows)
    port_timing: dict[str, list[str]] = field(default_factory=dict)
    points_text: str = ""  # how the rows were chosen, when not by the rule above (matched)
    # the parameters of every record shown so far (columns are filled in order): a later
    # column's choice of an unnamed parameter prefers the value the shown cells have, so
    # the cells of one row come from one design point where the records allow it
    shown_points: list[dict[str, str]] = field(default_factory=list)

    def cell(self, i: int, j: int) -> Cell:
        return self.cells.get((i, j), Cell())

    def ids(self) -> list[str]:
        return list(dict.fromkeys(i for c in self.cells.values() for i in c.ids))

    clock: float | None = None  # the study's target clock: a cost elsewhere is out
    tb_params: frozenset[str] = frozenset()  # testbench-only params ignored on cost tiers

    def at_clock(self, rec: Row) -> bool:
        """``rec`` is at the table's clock, or states none (a simulation)."""
        c = results.clock_of(rec)
        return self.clock is None or c is None or abs(c - self.clock) < 1e-6

    def admits(self, p: dict[str, Any], *, rows: bool = True,
               own: frozenset[str] = frozenset(), cost: bool = False) -> bool:
        """A point the table's rows stand for: no other value of a fixed parameter (other
        than ``own``, the baseline's own point, and testbench-only ``TB_*`` keys on cost
        tiers), and with ``rows`` a row parameter (when the point carries it) at one of
        the rows' values."""
        if any(k in p and p[k] != v for k, v in self.fixed.items()
               if k not in own and not (cost and is_tb_param(k, self.tb_params))):
            return False
        return not rows or all(k not in p or (cost and is_tb_param(k, self.tb_params))
                               or p[k] in self.values.get(k, [p[k]])
                               for k in self.row_params)

    def stating(self, recs: list[Row], sidecars: dict[str, dict[str, Any]]) -> list[Row]:
        """The records that state the most fixed parameters (one that states the fixed
        value wins over one silent on it, as in the table)."""
        if not recs or not self.fixed:
            return recs

        def n(r: Row) -> int:
            cost = is_cost_record(r)
            ep = effective_params(r, sidecars)
            return sum(k in ep for k in self.fixed
                       if not (cost and is_tb_param(k, self.tb_params)))

        most = max(n(r) for r in recs)
        return [r for r in recs if n(r) == most]

    def chosen_for(self, metric: str) -> dict[str, str]:
        """The values the table shows of the dimensions that vary in ``metric``'s column."""
        for c in self.columns:
            if c.metric == metric:
                return dict(c.chosen)
        return {}


@dataclass
class Context:
    """What the table reads: the evidence records (ok, retractions and migrations removed,
    cited failed runs shown), the study's top, its declared baseline point, the evidence
    plan's points per entry, the cell sidecars' parameters, the study's own module names
    and the dossier's label-aware pairing."""

    rows: list[Row]
    top: str
    baseline_params: dict[str, Any]
    plan_points: list[dict[str, list[Any]]]
    sidecars: dict[str, dict[str, Any]]
    study_modules: set[str]
    pairs: Callable[[list[Row], str, str], list[dict[str, Any]]]
    negative: set[str] = field(default_factory=set)
    baseline_name: str = ""
    clock: float | None = None  # study.toml [target] clk_mhz: cost at another clock is out
    tb_params: frozenset[str] = frozenset()
    # the metrics each evidence-plan entry names (parallel to plan_points; [] = none named):
    # an entry's points choose the rows only where a record carrying its metrics states them
    plan_metrics: list[list[str]] = field(default_factory=list)
    # [baseline] match: the metric candidates are compared with the baseline at; it is a
    # column of the table (beside the task metric) though no headline metric
    match_metric: str = ""
    # study.toml [dossier] (declared.py): the row parameters (None: the evidence plan or the
    # swept parameter decides), replicate parameters (never a row), the units the table is
    # about (default: the top alone)
    axes: list[str] | None = None
    replicates: frozenset[str] = frozenset()
    units: list[str] = field(default_factory=list)
    fixed: dict[str, Any] = field(default_factory=dict)  # with axes: held parameters
    links: list[str] = field(default_factory=list)  # the links columns read (all: [])
    # parameters found to be no axis (their rows showed the same records): never swept
    not_axes: frozenset[str] = frozenset()
    # study.toml [target] io_delay_ns (study.md): with check_ports, a synthesis cell whose
    # ports were timed otherwise (untimed, other delays; timed when none is declared) is
    # marked "ports"
    check_ports: bool = False
    io_declared: tuple[float, float] | None = None
    # the study's own parameter values (model/config.py, its derive() included): a
    # parameter the records vary that no declaration or row holds is held here, never at
    # whichever value most (or the last) records ran at (2026-11-27)
    defaults: dict[str, Any] = field(default_factory=dict)
    # whether a record no longer describes the design (an input it consumed changed since):
    # a swept parameter is read from the current records only (2026-11-29: a record made
    # before the parameter took its present value became a sweep row of its own)
    is_stale: Callable[[Row], bool] | None = None

    def is_unit(self, rec: Row) -> bool:
        return any(is_top_level(rec, u, self.study_modules) for u in (self.units or [self.top]))


# --- which records ------------------------------------------------------------------------


def design_module(rec: Row) -> str:
    """The module a record's numbers are about: a harness wrapper's cell (its variant) for
    replay datapath and core records, else the record's unit."""
    unit = str(rec.get("unit", ""))
    if unit in HARNESS_WRAPPERS and rec.get("variant"):
        return str(rec["variant"])
    return unit


def effective_params(rec: Row, sidecars: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The record's point: its cell sidecar's ``[params]`` (when its module has one) under
    the record's own ``params``."""
    side = sidecars.get(design_module(rec), {})
    return {**side, **rec.get("params", {})}


def is_top_level(rec: Row, top: str, study_modules: set[str]) -> bool:
    """A record about the study's own unit: its top, a parameterisation of it
    (``<top>_*``), or, for a baseline, a module the study does not define (a library cell,
    a harness baseline). Submodules and other designs of the study are not."""
    m = design_module(rec)
    if m == top or (top and m.startswith(top + "_")):
        return True
    return rec.get("role") == "baseline" and m not in study_modules


# The links a column of each group reads: a perplexity comes from an evaluation, a LUT
# count from a cost record, bytes read from the unit's simulation or the harness (never
# the bytes an evaluation moved), a speedup from a projection.
GROUP_LINKS = {"task": ("accuracy", "function"), "fpga": ("cost",), "asic": ("cost",),
               "behaviour": ("behaviour", "function"), "projection": ("projection",)}


def _at_clock(ctx: Context, rec: Row) -> bool:
    """A record at the study's target clock, or one that states none (a simulation)."""
    clock = results.clock_of(rec)
    return ctx.clock is None or clock is None or abs(clock - ctx.clock) < 1e-6


def _headline(rec: Row, extra: str = "") -> list[str]:
    """The record's metrics that may be a column: the headline metrics from their own
    links, and ``extra`` (the study's ``[baseline] match`` metric) from any link."""
    return [m for m in rec.get("metrics", {}) if (m in present.BY_NAME
            and rec.get("link") in GROUP_LINKS[present.BY_NAME[m].group])
            or (extra and m == extra)]


# --- canonical points ----------------------------------------------------------------------


def _sortable(v: Any) -> tuple[int, Any]:
    if isinstance(v, bool):
        return (1, int(v))
    if isinstance(v, int | float):
        return (0, v)
    return (2, str(v))


def _hk(key: tuple) -> str:
    """A row key (a tuple of parameter values, possibly tables) as a dictionary key."""
    return json.dumps([fmt(v) for v in key])


def distinct(vals: Iterable[Any]) -> list[Any]:
    """The distinct values of a parameter, sorted (numbers, then booleans, then the rest by
    printed form). A value may be a table or a list (an imported document's nested option,
    unhashable), so values are told apart by their printed form (``fmt``)."""
    seen: dict[str, Any] = {}
    for v in vals:
        seen.setdefault(fmt(v), v)
    return sorted(seen.values(), key=_sortable)


def _determined(points: list[dict[str, Any]], by: list[str], k: str) -> bool:
    """Every combination of ``by`` comes with one value of ``k`` (a width derived from K).
    A point that does not carry one of ``by`` does not depend on it (a cost record has no
    workload sparsity), so its other ``by`` values decide."""
    if not by:
        return False
    seen: dict[str, set[str]] = {}
    for p in points:
        if k in p and any(b in p for b in by):
            key = json.dumps([fmt(p[b]) if b in p else "*" for b in by])
            seen.setdefault(key, set()).add(fmt(p[k]))
    return bool(seen) and all(len(v) == 1 for v in seen.values())


def _carries(r: Row, metrics: list[str]) -> bool:
    return any(m in r.get("metrics", {}) for m in metrics)


def canonical(ctx: Context, cands: list[tuple[Row, dict[str, Any]]],
              unused: dict[str, list[Any]] | None = None,
              fixed_from: dict[str, str] | None = None
              ) -> tuple[list[str], dict[str, list[Any]], dict[str, Any], str]:
    """(row parameters, their values, fixed parameters, where they came from). An
    evidence-plan entry's ``NAME = V`` points count only where a record that carries one
    of the entry's metrics states ``NAME`` (a page size only the pricing model states does
    not choose the rows of a perplexity question); the others go to ``unused``. With
    no point left, the swept parameter is taken from the candidates carrying a metric
    the plan names, when there are such."""
    points = [p for _, p in cands]
    srcs: dict[str, str] = fixed_from if fixed_from is not None else {}
    replicates = REPLICATE_PARAMS | ctx.replicates
    if ctx.axes is not None:  # declared in study.toml [dossier] axes
        axes = [k for k in ctx.axes if any(k in p for p in points)]
        vals = {k: distinct(p[k] for p in points if k in p) for k in axes}
        held = {k: v for k, v in ctx.fixed.items() if k not in axes}
        srcs.update(dict.fromkeys(held, "study.toml [dossier] fixed"))
        # a parameter the candidates vary that nothing declares: the study's own value
        # (before 2026-11-27 the cell took whichever record ran last)
        names = {k for p in points for k in p} - CONTEXT_PARAMS - replicates
        for k in sorted(names - set(axes) - set(held)):
            got = distinct(p[k] for p in points if k in p)
            # a parameter the axes or the declared values decide (a width derived from a
            # declared one) is not held on its own
            declared = [x for x in held if srcs.get(x) == "study.toml [dossier] fixed"]
            if len({fmt(v) for v in got}) > 1 and k in ctx.defaults \
                    and ctx.defaults[k] in got \
                    and not _determined(points, [*axes, *declared], k):
                held[k] = ctx.defaults[k]
                srcs[k] = "model/config.py"
        _check_held(points, held, srcs)
        return axes, vals, held, "study.toml [dossier] axes" if axes else "single point"
    names = {k for p in points for k in p} - CONTEXT_PARAMS
    named: dict[str, list[Any]] = {}
    entries: dict[str, int] = {}
    plan_ms = [m for ms in ctx.plan_metrics for m in ms]
    for n, w in enumerate(ctx.plan_points):
        ms = ctx.plan_metrics[n] if n < len(ctx.plan_metrics) else []
        for k, vs in w.items():
            if k not in names:
                continue
            if ms and not any(_carries(r, ms) and k in effective_params(r, ctx.sidecars)
                              for r in ctx.rows if r.get("ok")):
                if unused is not None:
                    unused.setdefault(k, [])
                    unused[k] += [v for v in vs if v not in unused[k]]
                continue
            entries[k] = entries.get(k, 0) + 1
            named.setdefault(k, [])
            named[k] += [v for v in vs if v not in named[k]]
    base = {k: v for k, v in ctx.baseline_params.items()
            if not (isinstance(v, str) and v.startswith("@"))}

    def present_at(k: str, v: Any) -> bool:
        return any(p.get(k) == v for p in points)

    multi: dict[str, list[Any]] = {}
    fixed: dict[str, Any] = {}
    for k, vs in named.items():
        vs = [v for v in vs if not (k in base and base[k] == v)]  # the baseline's point
        # a value only baseline records sit at is the baseline, not a design point
        vs = [v for v in vs if present_at(k, v) or not _baseline_only(ctx, k, v)]
        if len(vs) > 1:
            multi[k] = sorted(vs, key=_sortable)
        elif len(vs) == 1 and present_at(k, vs[0]):
            fixed[k] = vs[0]
    source = "evidence plan"
    if not multi and not named and plan_ms:
        asked = [p for r, p in cands if _carries(r, plan_ms)]
        if asked:  # the swept parameter of the records the questions are about
            points = asked
            names = {k for p in points for k in p} - CONTEXT_PARAMS
    if not multi and ctx.is_stale is not None:
        # the swept parameter is read from current records only: a stale record's value
        # (made before the parameter took its present meaning) is no design point
        cur = [p for r, p in cands if not ctx.is_stale(r) and p in points]
        if cur:
            points = cur
            names = {k for p in points for k in p} - CONTEXT_PARAMS
    if not multi:
        varying = [k for k in sorted(names - replicates - TRAFFIC_PARAMS - ctx.not_axes)
                   if k not in fixed
                   and 1 < len({fmt(p.get(k)) for p in points if k in p}) <= 8]
        if varying:
            # the swept parameter: the one with the most values (a derived width goes
            # with it and is not a second axis)
            k = max(varying, key=lambda k: (len({fmt(p[k]) for p in points if k in p}),
                                            sum(k in p for p in points), k))
            multi[k] = distinct(p[k] for p in points if k in p)
            source = "swept parameter" if not named else "evidence plan"
    order = sorted(multi, key=lambda k: (-entries.get(k, 0), -len(multi[k]), k))
    row_params = order[:2]
    srcs.update(dict.fromkeys(fixed, "the evidence plan"))
    for k in order[2:]:  # a third axis is held at the study's own value, else at the value
        # most records have (a tie: the larger, the full-size job rather than the smoke test)
        if k in ctx.defaults and ctx.defaults[k] in multi[k]:
            fixed[k], srcs[k] = ctx.defaults[k], "model/config.py"
            continue
        fixed[k] = max(multi[k], key=lambda v: (sum(p.get(k) == v for p in points),
                                                _sortable(v)))
        srcs[k] = "most records"
    # without an evidence plan, an independent parameter that still varies is held at its
    # most common value (with one, a column shows the value covering the most rows)
    for k in sorted(names - set(row_params) - set(fixed) - replicates) \
            if not named else ():
        vals = [p[k] for p in points if k in p]
        if len({fmt(v) for v in vals}) > 1 and not _determined(points, row_params, k):
            default = _traffic().get(k) if k in TRAFFIC_PARAMS else None
            if default in vals:
                fixed[k], srcs[k] = default, "the harness's default"
            elif k in ctx.defaults and ctx.defaults[k] in vals:
                fixed[k], srcs[k] = ctx.defaults[k], "model/config.py"
            else:
                fixed[k] = max(distinct(vals), key=lambda v: sum(fmt(x) == fmt(v)
                                                                 for x in vals))
                srcs[k] = "most records"
    if not row_params:
        source = "single point"
    _check_held(points, fixed, srcs)  # the plan and swept paths hold config values too
    return row_params, {k: multi[k] for k in row_params}, fixed, source


def _check_held(points: list[dict[str, Any]], held: dict[str, Any],
                srcs: dict[str, str]) -> None:
    """When no candidate sits at every held value (the study's config moved to a point no
    record has yet), hold the recorded point nearest the config instead: of the points at
    every declared or planned value, the one that agrees with the most values held from
    model/config.py (the latest such point on a tie). The config values it disagrees with
    are held at its values, so every cell comes from that one point, and ``srcs["_note"]``
    names the values changed (review of 2026-11-27: the first fallback dropped every config
    value, and the cells could mix points; it also ran on one path only)."""
    def at(p: dict[str, Any], vals: dict[str, Any]) -> bool:
        return all(fmt(p.get(k, v)) == fmt(v) for k, v in vals.items())

    if not held or any(at(p, held) for p in points):
        return
    config = {k: v for k, v in held.items() if srcs.get(k) == "model/config.py"}
    kept = {k: v for k, v in held.items() if k not in config}
    near = [p for p in points if at(p, kept)]
    if not config or not near:
        return
    best = max(reversed(near), key=lambda p: sum(fmt(p.get(k, v)) == fmt(v)
                                                 for k, v in config.items()))
    changed = {k: (v, best[k]) for k, v in config.items()
               if k in best and fmt(best[k]) != fmt(v)}
    for k, (_, now) in changed.items():
        held[k] = now
        srcs[k] = "the recorded point nearest model/config.py"
    srcs["_note"] = ("no record of the unit sits at the study's own point (model/config.py: "
                     + ", ".join(f"{k} = {fmt(was)}" for k, (was, _) in changed.items())
                     + "); every cell shows the recorded point nearest it ("
                     + ", ".join(f"{k} = {fmt(now)}" for k, (_, now) in changed.items())
                     + ")")


def _baseline_only(ctx: Context, k: str, v: Any) -> bool:
    return any(r["role"] == "baseline" and effective_params(r, ctx.sidecars).get(k) == v
               for r in ctx.rows)


# --- building ---------------------------------------------------------------------------------

UNIT_AXIS = "unit"  # the row parameter of a table over two or more declared units


def _with_axes(ctx: Context, axes: list[str]) -> Context:
    import dataclasses

    return dataclasses.replace(ctx, axes=axes)



def build(ctx: Context) -> TradeOff | None:
    """The trade-off table (:func:`_build`). A swept parameter (no evidence plan or
    declaration chose it) whose rows show the same records in every column is no design
    axis: the records the columns read do not state it (one cost estimate in a row per
    frame length), so the table is built again without it."""
    import dataclasses

    out = _build(ctx)
    inert: list[str] = []
    while out is not None and out.source == "swept parameter" and (
            _rows_alike(out) or _values_alike(out)):
        if not _rows_alike(out):  # other records, the same numbers: an inert parameter
            inert += [f"{k} = {', '.join(fmt(v) for v in out.values.get(k, []))}"
                      for k in out.row_params]
        ctx = dataclasses.replace(ctx, not_axes=ctx.not_axes | frozenset(out.row_params))
        out = _build(ctx)
    if out is not None and inert:  # said, never a sweep row of its own (2026-11-29)
        out.left_out.append("a parameter the records vary with the same numbers in every "
                            "column (" + "; ".join(inert) + "): no design axis, one row")
    return out


def _values_alike(t: TradeOff) -> bool:
    """Every column of ``t`` shows the same value in each of its candidate rows (records
    of an inert parameter: varying it changed nothing measured)."""
    rows = [i for i, r in enumerate(t.rows) if r.role == "candidate"]
    if len(rows) < 2 or not t.columns:
        return False
    for j in range(len(t.columns)):
        texts = {t.cell(i, j).text for i in rows}
        if len(texts) != 1 or not all(t.cell(i, j).ids for i in rows):
            return False
    return True


def _rows_alike(t: TradeOff) -> bool:
    """Every column of ``t`` cites the same records in each of its candidate rows."""
    rows = [i for i, r in enumerate(t.rows) if r.role == "candidate"]
    return len(rows) > 1 and all(len({tuple(t.cell(i, j).ids) for i in rows}) <= 1
                                 for j in range(len(t.columns)))


def _build(ctx: Context) -> TradeOff | None:
    # an engine run of another revision of the unit (a card run of an earlier bitstream)
    # is not a cell of the design's row: the brief gives it a line of its own
    # (a card run whose identity is unverified is not among ctx.rows: Builder.ok leaves
    # it out of every table, and the record health counts it)
    earlier = [r for r in ctx.rows if r["ok"] and ran_other_design(r)]
    usable = [r for r in ctx.rows
              if r["ok"] and (not cost_violation(r) or r["id"] in ctx.negative)
              and not ran_other_design(r) and not is_kernel_fit(r)
              and _headline(r, ctx.match_metric) and results.kind_of(r) == "measurement"
              and _at_clock(ctx, r) and (not ctx.links or r.get("link") in ctx.links)]
    tops = [(r, effective_params(r, ctx.sidecars)) for r in usable if ctx.is_unit(r)]
    if len({design_module(r) for r, _ in tops if r["role"] == "candidate"}
           & set(ctx.units)) > 1:  # two declared units: the unit is the first axis
        tops = [(r, {UNIT_AXIS: design_module(r), **p}) if r["role"] == "candidate" else
                (r, p) for r, p in tops]
        if ctx.axes is not None:
            ctx = _with_axes(ctx, [UNIT_AXIS, *ctx.axes][:2])
    cands = [x for x in tops if x[0]["role"] == "candidate"]
    bases = [x for x in tops if x[0]["role"] == "baseline"]
    if not cands:
        return None
    unused: dict[str, list[Any]] = {}
    fixed_from: dict[str, str] = {}
    row_params, values, fixed, source = canonical(ctx, cands, unused, fixed_from)
    out = TradeOff(row_params, fixed, source, clock=ctx.clock, tb_params=ctx.tb_params)
    out.fixed_from = {k: v for k, v in fixed_from.items() if k in fixed}
    out.held_note = fixed_from.get("_note", "")
    out.plan_unused = {k: v for k, v in unused.items() if k not in row_params}
    others = sorted({design_module(r) for r in usable
                     if not ctx.is_unit(r)
                     and design_module(r) not in ctx.study_modules - {ctx.top}
                     and r["role"] == "candidate"})
    subs = sorted({design_module(r) for r in usable
                   if design_module(r) in ctx.study_modules - {ctx.top} - set(ctx.units)
                   and not design_module(r).startswith(ctx.top + "_")})
    # Measurements left out only for their clock: said under the table, never silently.
    off_clock: dict[float, set[str]] = {}
    for r in ctx.rows:
        if (r["ok"] and not cost_violation(r) and results.kind_of(r) == "measurement"
                and _headline(r) and not _at_clock(ctx, r) and not ran_other_design(r)
                and ctx.is_unit(r)):
            off_clock.setdefault(float(results.clock_of(r)), set()).update(
                m for m in _headline(r) if m in present.BY_NAME)
    if off_clock:
        out.left_out.append(
            f"records at another clock than the {fmt(ctx.clock)} MHz target ("
            + "; ".join(", ".join(sorted({present.BY_NAME[m].label for m in ms}))
                        + f" at {fmt(c)} MHz" for c, ms in sorted(off_clock.items())) + ")")
    fits = [r for r in ctx.rows if r["ok"] and is_kernel_fit(r) and ctx.is_unit(r)]
    if fits:
        out.left_out.append(
            f"{len(fits)} `asp fit` record(s) ("
            f"{', '.join('{rec:' + r['id'] + '}' for r in fits[-3:])}"
            f"{', ...' if len(fits) > 3 else ''}): the whole kernel with its shell and units, "
            "not the unit's own cost")
    if earlier:
        out.left_out.append(f"{len(earlier)} engine run record(s) of other revisions of "
                            "the unit (listed per bitstream below the table)")
    if others:
        out.left_out.append("other designs " + _names(others))
    if subs:
        out.left_out.append("submodules " + _names(subs))

    # rows
    keys: list[tuple] = []
    if row_params:
        import itertools

        keys = [tuple(c) for c in itertools.product(*(values[k] for k in row_params))]
    else:
        keys = [()]
    # keyed by the values' printed forms: a row value may be a table (unhashable)
    placed: dict[str, list[tuple[Row, dict[str, Any]]]] = {_hk(k): [] for k in keys}
    for r, p in cands:
        cost = is_cost_record(r)
        if any(k in p and p[k] != v for k, v in fixed.items()
               if not (cost and is_tb_param(k, ctx.tb_params))):
            continue
        for key in keys:
            if all(k not in p or (cost and is_tb_param(k, ctx.tb_params)) or p[k] == key[i]
                   for i, k in enumerate(row_params)):
                placed[_hk(key)].append((r, p))
    keys = [k for k in keys if placed[_hk(k)] or len(keys) <= 12]
    own = set(ctx.baseline_params)  # the baseline's own point is not held fixed
    base_ok = [(r, p) for r, p in bases
               if not any(k in p and p[k] != v for k, v in fixed.items()
                          if k not in own
                          and not (is_cost_record(r) and is_tb_param(k, ctx.tb_params)))]
    out.rows.append(TableRow((), _baseline_label(ctx, [r for r, _ in base_ok]), "baseline"))
    for key in keys:
        label = ", ".join(f"{k} = {fmt(v)}" for k, v in zip(row_params, key, strict=True))
        if not label:
            names = sorted({r.get("variant") or design_module(r) for r, _ in placed[_hk(key)]})
            label = names[0] if len(names) == 1 else ctx.top
        out.rows.append(TableRow(key, label, "candidate"))

    # columns: (metric, split) -> the records placed in the rows
    found: dict[tuple, dict[int, list[tuple[Row, dict[str, Any]]]]] = {}
    for i, row in enumerate(out.rows[1:], 1):
        for r, p in placed[_hk(row.key)]:
            for m in _headline(r, ctx.match_metric):
                # only a cost does not depend on a row parameter it does not state (a LUT
                # count has no workload sparsity); a behaviour or task number silent on
                # one was measured at some value of it nobody wrote down
                if present.metric(m).group not in COST_GROUPS and \
                        not all(k in p for k in row_params):
                    continue
                split = tuple((k, p[k]) for k in SPLIT_PARAMS if k in p)
                found.setdefault((m, split), {}).setdefault(i, []).append((r, p))
    cols = _choose_columns(found, {k: max(when(r).timestamp() for v in rows.values()
                                          for r, _ in v) for k, rows in found.items()},
                           ctx.match_metric)
    for (m, split), dropped in cols[1]:
        out.dropped.append(present.metric(m).header() + (
            f" [{', '.join(str(v) for _, v in split)}]" if split else "") + dropped)
    for m, split in cols[0]:
        _fill_column(ctx, out, m, split, found[(m, split)], base_ok)
    _fold(out)
    _cap(out)
    scopes: dict[str, set[Any]] = {}  # every scope recorded, folded or dropped ones too
    for m, split in found:
        scopes.setdefault(m, set()).add(dict(split).get("SCOPE"))
    for c in out.columns:
        c.show_scope = len(scopes[c.metric]) > 1
    out.values = values
    out.dropped = _compress(out.dropped)
    by_id = {r["id"]: r for r in ctx.rows}
    shown = [by_id[c.ids[0]] for (i, _), c in out.cells.items() if i == 0 and c.ids
             and c.ids[0] in by_id]
    out.rows[0].label = _baseline_label(ctx, shown)
    out.mixed = mixed_points(out, by_id, ctx.sidecars)
    if ctx.check_ports:
        _mark_ports(ctx, out, by_id)
    _port_timing(out, by_id)
    return out


def _port_timing(out: TradeOff, by_id: dict[str, Row]) -> None:
    """How each synthesis cell's ports were timed (``untimed``, ``in 1.5 ns / out 2.2
    ns``), by column: a WNS of untimed ports and one of timed ports mean different things,
    so the table says which it shows (2026-11-27)."""
    from agentsparse.results.query import PORT_TIMED_TIERS, port_delays, timing_text

    for (_i, j), c in sorted(out.cells.items()):
        rec = by_id.get(c.ids[0]) if c.ids else None
        if rec is None or rec.get("tier") not in PORT_TIMED_TIERS:
            continue
        col = out.columns[j].header()
        cols = out.port_timing.setdefault(timing_text(port_delays(rec)), [])
        if col not in cols:
            cols.append(col)


def _mark_ports(ctx: Context, out: TradeOff, by_id: dict[str, Row]) -> None:
    """Mark a synthesis cell whose record's ports were timed otherwise than the study
    declares (study.md, ``[target] io_delay_ns``): a study that declares timed ports does
    not read an untimed record as its answer unmarked, nor the other way round."""
    from agentsparse.results.query import port_delays, ports_timed_otherwise, timing_text

    for key, c in out.cells.items():
        rec = by_id.get(c.ids[0]) if c.ids else None
        if rec is not None and ports_timed_otherwise(rec, ctx.io_declared):
            out.ports_otherwise[key] = timing_text(port_delays(rec))
            if "ports" not in c.marks:
                c.marks.append("ports")
    out.ports_declared = timing_text(ctx.io_declared)


def _names(names: list[str]) -> str:
    """Module names, a family sharing a prefix written once (`mul_or_bw_*`, 9)."""
    fam: dict[str, list[str]] = {}
    for n in names:
        fam.setdefault(n.rsplit("_", 1)[0] if "_" in n else n, []).append(n)
    parts = []
    for head, members in fam.items():
        parts.append(f"`{members[0]}`" if len(members) == 1
                     else f"`{head}_*` ({len(members)})")
    return ", ".join(parts)


def _compress(cols: list[str]) -> list[str]:
    """Column names with their splits merged: ``WNS (ns) [cell, core]``."""
    by: dict[str, list[str]] = {}
    for c in cols:
        head, _, split = c.partition(" [")
        by.setdefault(head, []).append(split.rstrip("]"))
    return [h + (f" [{', '.join(x for x in sp if x)}]" if any(sp) else "")
            for h, sp in by.items()]


def _split_order(split: tuple, latest: dict[tuple, float] | None = None) -> tuple:
    """Scopes in the harness order (cell, datapath, core); memory presets after the
    record without one (the card), the latest-run preset first."""
    d = dict(split)
    s = d.get("SCOPE")
    return (SCOPE_ORDER.index(s) if s in SCOPE_ORDER else len(SCOPE_ORDER) + (s is None),
            str(s), "memory" in d, -(latest or {}).get(split, 0.0))


def _choose_columns(found: dict[tuple, dict[int, list]], latest: dict[tuple, float],
                    extra: str = "") -> tuple[list[tuple], list[tuple[tuple, str]]]:
    """Columns in presentation order within the limits, and those left out (with why);
    ``extra`` (the ``[baseline] match`` metric) right after the task metric."""
    by_metric: dict[str, list[tuple]] = {}
    for m, split in found:
        by_metric.setdefault(m, []).append(split)
    chosen: list[tuple] = []
    dropped: list[tuple[tuple, str]] = []
    for group in present.GROUPS:
        if group == "fpga" and extra in by_metric and extra not in present.BY_NAME:
            chosen += [(extra, s) for s in by_metric[extra][:1]]
        metrics = [x for x in present.METRICS if x.group == group and x.name in by_metric]
        used = 0
        cycle_done = False
        for x in metrics:
            if x.name in present.CYCLE_FAMILY:
                if cycle_done:
                    for s in by_metric[x.name]:
                        dropped.append(((x.name, s), ""))
                    continue
                cycle_done = True
            if used >= present.GROUP_LIMIT[group]:
                for s in by_metric[x.name]:
                    dropped.append(((x.name, s), ""))
                continue
            used += 1
            splits = sorted(by_metric[x.name],
                            key=lambda s, n=x.name: _split_order(s, {s: latest[(n, s)]}))
            for s in splits[:MAX_SPLITS]:
                chosen.append((x.name, s))
            for s in splits[MAX_SPLITS:]:
                dropped.append(((x.name, s), ""))
    return chosen, dropped


def _tier_order(m: str, recs: list[Row]) -> list[str]:
    info = present.metric(m)
    pref = present.TIER_PREFERENCE.get(info.group)
    tiers = {r["tier"] for r in recs}
    if pref:
        listed = [t for t in pref if t in tiers]
        return listed + sorted(tiers - set(listed), key=lambda t: -rank(t))
    measured = {r["tier"] for r in recs if not r["estimated"]}
    return sorted(tiers, key=lambda t: (t not in measured, -rank(t)))


def _dims(r: Row, p: dict[str, Any], row_params: list[str], fixed: dict[str, Any],
          tb_params: frozenset[str] = frozenset()) -> dict[str, str]:
    """The dimensions a column may hold several values of: parameters that are neither the
    row's nor fixed nor context (except ``corner``, which is resolved to one consistent
    corner per ASIC column), the workload, a projection run."""
    cost = is_cost_record(r)
    col_ctx = CONTEXT_PARAMS - {"corner"}
    out = {k: fmt(v) for k, v in p.items()
           if k not in row_params and k not in fixed and k not in col_ctx
           and not (cost and is_tb_param(k, tb_params))}
    out["workload"] = str(r.get("workload") or "")
    if r.get("link") == "projection":
        of = r.get("tools", {}).get("projection_of", "")
        out["projection"] = " <- ".join(x for x in (r.get("tools", {}).get("projection", ""),
                                                    of) if x)
        out["stated inputs"] = stated_label(r)
    return out


def dims_of(rec: Row, t: TradeOff | None, sidecars: dict[str, dict[str, Any]]
            ) -> dict[str, str]:
    """:func:`_dims` of a record as table ``t`` reads it (for readers outside the
    table, such as the brief's question sentences)."""
    if t is None:
        return {}
    return _dims(rec, effective_params(rec, sidecars), t.row_params, t.fixed, t.tb_params)


def _fill_column(ctx: Context, out: TradeOff, m: str, split: tuple,
                 by_row: dict[int, list[tuple[Row, dict[str, Any]]]],
                 bases: list[tuple[Row, dict[str, Any]]]) -> None:
    recs = [r for v in by_row.values() for r, _ in v]
    order = _tier_order(m, recs)
    tier = order[0]
    # the highest tier where the baseline has a record too: a pair at a lower tier is not
    # hidden behind a candidate-only number (found by a KV-writer study); said under the table
    base_tiers = {r["tier"] for r, _ in bases if m in r.get("metrics", {})} | {
        r["tier"] for r in ctx.rows if r.get("role") == "baseline" and m in r.get("metrics", {})}
    tier_note = ""
    if base_tiers and tier not in base_tiers:
        both = next((x for x in order if x in base_tiers), None)
        if both is not None:
            tier_note = (f"`{both}`, the highest tier where the baseline has a record too "
                         f"(`{tier}` holds the candidates' only)")
            tier = both
    # one kind of number per column: where the tier holds measurements, its estimates (a
    # fallback a tool states) are left out of the cells, the baseline and any range
    est = not any(not r.get("estimated") for r in recs if r["tier"] == tier)

    def _kind(r: Row) -> bool:
        return r["tier"] == tier and bool(r.get("estimated")) == est

    col = Column(m, tier, split, tier_note=tier_note)
    cells: dict[int, list[tuple[Row, dict[str, Any]]]] = {}

    def _fixed_count(r: Row, p: dict[str, Any]) -> int:
        cost = is_cost_record(r)
        return sum(k in p for k in out.fixed if not (cost and is_tb_param(k, out.tb_params)))

    for i, v in by_row.items():
        at = [(r, p) for r, p in v if _kind(r)]
        if at:
            # a record that states the fixed parameters wins over one silent on them
            most = max(_fixed_count(r, p) for r, p in at)
            cells[i] = [(r, p) for r, p in at if _fixed_count(r, p) == most]
    split_d = dict(split)
    base_at = [(r, p) for r, p in bases if _kind(r) and m in r.get("metrics", {})
               and all(p.get(k) == v for k, v in split_d.items())]
    if base_at:
        most = max(_fixed_count(r, p) for r, p in base_at)
        base_at = [(r, p) for r, p in base_at if _fixed_count(r, p) == most]

    # resolve the dimensions that vary within the column: one value shown
    all_dims: dict[str, set[str]] = {}
    for v in cells.values():
        for r, p in v:
            for k, x in _dims(r, p, out.row_params, out.fixed, out.tb_params).items():
                all_dims.setdefault(k, set()).add(x)
    points = [p for v in cells.values() for _, p in v]
    for dim in sorted(all_dims):
        vals = all_dims[dim]
        if len(vals) < 2:
            if dim == "workload" and len(vals) == 1 and base_at:
                only = next(iter(vals))
                other_base = sorted({str(r.get("workload") or "") for r, _ in base_at} - {only})
                if other_base:
                    base_at = [(r, p) for r, p in base_at
                               if str(r.get("workload") or "") == only]
                    col.chosen["workload"] = only
                    col.others["workload"] = other_base
            elif dim == "corner" and len(vals) == 1:
                only = next(iter(vals))
                other_base = sorted({fmt(p["corner"]) for _, p in base_at
                                     if "corner" in p} - {only})
                if other_base:
                    base_at = [(r, p) for r, p in base_at
                               if "corner" not in p or fmt(p["corner"]) == only]
                    col.chosen["corner"] = only
                    col.others["corner"] = other_base
                elif only and only.lower() != DEFAULT_CORNER:
                    col.chosen["corner"] = only
            continue
        if dim in REPLICATE_PARAMS or (
                dim not in ("workload", "projection", "stated inputs", "corner")
                and _determined(points, out.row_params, dim)):
            continue  # a replicate (seed) is chosen per cell: the latest
        choice = _choose(dim, vals, cells, base_at, out, m)
        col.chosen[dim] = choice
        col.others[dim] = sorted(vals - {choice})
        for i in list(cells):
            keep = [(r, p) for r, p in cells[i]
                    if _dims(r, p, out.row_params, out.fixed,
                             out.tb_params).get(dim, choice) == choice]
            if keep:
                cells[i] = keep
            else:
                del cells[i]
        base_at = [(r, p) for r, p in base_at
                   if _dims(r, p, out.row_params, out.fixed,
                            out.tb_params).get(dim, choice) == choice
                   or dim in ("projection", "stated inputs")]
    # One baseline variant per column: the declared one, else the most recorded (then the
    # latest); the others are named under the table, never merged into a range with it or
    # divided by it (2026-11-29: two baseline variants became one cell "3-66" and one
    # baseline was divided by the other)
    keep_v, other_v = one_variant([r for r, _ in base_at], ctx.baseline_name)
    if other_v:
        base_at = [(r, p) for r, p in base_at if str(r.get("variant") or "") == keep_v]
        col.chosen["baseline variant"] = keep_v or "(none)"
        col.others["baseline variant"] = [v or "(none)" for v in other_v]
    j = len(out.columns)
    out.columns.append(col)
    shown: list[Row] = []
    for i, v in cells.items():
        r = _best(v)
        shown.append(r)
        out.cells[(i, j)] = _cell(ctx, m, r)
        _replicates(out.cells[(i, j)], m, r, v, ctx.sidecars)
        out.shown_points.append({k: fmt(x) for k, x in effective_params(r, ctx.sidecars)
                                 .items()})
    # the baseline: the record each candidate pairs with, else the baseline row's value
    pool = [r for r in shown] + [r for r, _ in base_at]
    chosen_v = col.chosen.get("baseline variant")
    pool += [r for r in ctx.rows if r["role"] == "baseline" and _kind(r)
             and r not in pool and m in r.get("metrics", {})
             and (chosen_v is None or str(r.get("variant") or "(none)") == chosen_v
                  or (chosen_v == "(none)" and not r.get("variant")))]
    paired: dict[str, tuple[str, Any]] = {}
    if present.metric(m).ratio or m in ("speedup", "end_to_end_speedup"):
        for pr in ctx.pairs(pool, m, tier):
            # a baseline of another revision gives no ratio (results.md, "Points and pairing")
            if pr["baseline_id"] and pr["candidate_id"] in {r["id"] for r in shown} \
                    and not pr.get("cross_revision"):
                paired[pr["candidate_id"]] = (pr["baseline_id"], pr["baseline"])
    base_cell = None
    if paired:
        vals = {fmt(v) for _, v in paired.values()}
        ids = sorted({b for b, _ in paired.values()})
        if len(vals) == 1:
            b_id = ids[-1]
            base_cell = _cell(ctx, m, next(r for r in pool if r["id"] == b_id))
    if base_cell is None and base_at:
        latest: dict[str, Row] = {}
        for r, _ in sorted(base_at, key=lambda x: when(x[0])):
            latest[fmt(results.value(r, m))] = r
        lo = min(latest.values(), key=lambda r: results.value(r, m))
        hi = max(latest.values(), key=lambda r: results.value(r, m))
        lo_t, hi_t = (present.value_text(m, results.value(r, m)) for r in (lo, hi))
        if len(latest) == 1:
            base_cell = _cell(ctx, m, next(iter(latest.values())))
        else:
            b_marks = (
                (["estimated"] if any(r.get("estimated") for r in (lo, hi)) else [])
                + (["dirty"] if any((r.get("source") or {}).get("dirty")
                                    for r in (lo, hi)) else [])
            )
            if lo_t == hi_t:  # equal as printed: one value, no ratio from a range
                base_cell = Cell(None, lo_t, ids=[lo["id"], hi["id"]], marks=b_marks)
            else:
                base_cell = Cell(None, f"{lo_t}–{hi_t}", ids=[lo["id"], hi["id"]],
                                 marks=b_marks)
    if base_cell is not None:
        out.cells[(0, j)] = base_cell
    by_id = {r["id"]: r for r in pool}
    ignore = set(out.row_params) | set(ctx.baseline_params)
    for i in cells:
        c = out.cells[(i, j)]
        cid = c.ids[0]
        if cid in paired:
            b_id, b_v = paired[cid]
            c.ratio = present.ratio_text(m, c.value, b_v)
            c.ratio_value = present.ratio_value(m, c.value, b_v)
            c.ids.append(b_id)
        elif base_cell is not None and base_cell.value is not None:
            cand_r = by_id.get(cid)
            base_r = by_id.get(base_cell.ids[0]) if base_cell.ids else None
            if cand_r is not None and base_r is not None and _fallback_compatible(cand_r, base_r):
                c.ratio = present.ratio_text(m, c.value, base_cell.value)
                c.ratio_value = present.ratio_value(m, c.value, base_cell.value)
                c.ids += base_cell.ids[:1]
        if c.ratio and present.within_spread(m, tier, c.ratio_value):
            c.marks.append("spread")
        if "dirty" not in c.marks and any(
            ((by_id.get(x) or {}).get("source") or {}).get("dirty") for x in c.ids
        ):
            c.marks.append("dirty")
        if c.ratio and len(c.ids) > 1 and c.ids[0] in by_id and c.ids[1] in by_id:
            c.unlike = unlike(by_id[c.ids[0]], by_id[c.ids[1]], ignore, out.tb_params)
            dsp = results.query.dsp_differs(by_id[c.ids[0]], by_id[c.ids[1]], m)
            if dsp:
                c.unlike.append(dsp)
            if c.unlike:
                c.marks.append("unlike")


def one_variant(bases: list[Row], declared: str = "") -> tuple[str, list[str]]:
    """``(the variant shown, the others recorded)`` among baseline records: the study's
    declared variant when it is among them, else the most recorded, then the latest. A
    dossier shows one baseline variant per cell and names the others; it never makes a
    range of two variants or divides one by the other (2026-11-29)."""
    variants = {str(r.get("variant") or "") for r in bases}
    if len(variants) < 2:
        return (next(iter(variants)) if variants else ""), []
    names = [str(r.get("variant") or "") for r in bases]
    latest_of = {n: max(when(r) for r in bases if str(r.get("variant") or "") == n)
                 for n in variants}
    keep = (declared if declared in variants else
            max(sorted(variants), key=lambda n: (names.count(n), latest_of[n], n)))
    return keep, sorted(variants - {keep})


def _fallback_compatible(cand: Row, base: Row) -> bool:
    """Whether an unpaired candidate cell may divide by the column's single baseline value:
    never across different workloads (e.g. ``gate:`` vs ``default-activity`` power),
    different clocks, different explicit corners, different memory presets, or a failed
    baseline."""
    if not base.get("ok", True) or cost_violation(base) or cand.get("link") != base.get("link"):
        return False
    if (cand.get("workload") or "") != (base.get("workload") or ""):
        return False
    cc, bc = results.clock_of(cand), results.clock_of(base)
    if cc is not None and bc is not None and abs(cc - bc) >= 1e-6:
        return False
    cpar, bpar = cand.get("params") or {}, base.get("params") or {}
    if cpar.get("corner") and bpar.get("corner") and fmt(cpar["corner"]) != fmt(bpar["corner"]):
        return False
    return cpar.get("memory") == bpar.get("memory")


def _same_param(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return a == b
    return a == b


# Digests of an hls record (flow.hls.record_tools) that depend on the point: the generated
# RTL and the C++ with the point's generated params.h. A baseline point of an hls unit
# always has others. "The same design" for hls is the study's own C++ and its directives
# (tools.hls_design_sha256, since 2026-11-24, and tools.hls_directives_sha256), compared
# like any tool; records older than the design digest are compared on the directives only.
HLS_POINT_DIGESTS = frozenset({"hls_rtl_sha256", "hls_sources_sha256"})


def unlike(cand: Row, base: Row, ignore: set[str] = frozenset(),
           tb_params: frozenset[str] = frozenset()) -> list[str]:
    """How the baseline record a candidate's ratio divides by was recorded differently:
    a tool version, the framework version, the workload, a parameter both records state
    with different values, or a context parameter (:data:`ONE_SIDED_CONTEXT`: clock,
    memory, corner, scope, activity) only one of them states (``ignore``: the table's row
    parameters and the baseline's own declared point). A design knob only the candidate
    has (a selector's tie-break policy) is not a difference: the baseline has no such
    knob. Empty when the two are alike in all of these. The framework version is compared
    without its local part (``+<hash>[.dirty]``, the framework commit): records of one
    version made at different framework commits are not marked, so a flow change between
    two commits of one version goes unseen here (the hash stays in the record)."""
    out = []
    ct, bt = cand.get("tools") or {}, base.get("tools") or {}
    for k in sorted(set(ct) & set(bt)):
        if k in HLS_POINT_DIGESTS:
            continue  # differs between any two points of an hls unit (HLS_POINT_DIGESTS)
        if str(ct[k]) != str(bt[k]):
            out.append(f"{k} {ct[k]} against {bt[k]}")
    cp = (cand.get("source") or {}).get("package")
    bp = (base.get("source") or {}).get("package")
    if cp and bp and package_release(cp) != package_release(bp):
        out.append(f"agentsparse {package_release(cp)} against {package_release(bp)}")
    cw, bw = cand.get("workload") or "", base.get("workload") or ""
    if cw != bw:
        out.append(f"workload {cw or 'none'} against {bw or 'none'}")
    cpar, bpar = cand.get("params") or {}, base.get("params") or {}
    same_clk = (results.clock_of(cand) is not None
                and results.clock_of(cand) == results.clock_of(base))
    both_cost = is_cost_record(cand) and is_cost_record(base)
    for k in sorted((set(cpar) | set(bpar)) - set(ignore)):
        if k in ("clk_mhz", "CLK_MHZ") and same_clk:
            continue
        if both_cost and is_tb_param(k, tb_params):
            continue
        if k not in cpar or k not in bpar:
            if k not in ONE_SIDED_CONTEXT:
                continue
            cv = fmt(cpar[k]) if k in cpar else "unstated"
            bv = fmt(bpar[k]) if k in bpar else "unstated"
            out.append(f"{k} = {cv} against {bv}")
        elif not _same_param(cpar[k], bpar[k]):
            out.append(f"{k} = {fmt(cpar[k])} against {fmt(bpar[k])}")
    return out


def mixed_points(out: TradeOff, rows: dict[str, Row],
                 sidecars: dict[str, dict[str, Any]]) -> list[str]:
    """Parameters the columns of the table's rows were measured at different values of
    (not the row parameters): one line each, naming the values per column."""
    per: dict[str, dict[str, set[str]]] = {}  # param -> column header -> values
    for (i, j), c in out.cells.items():
        if i == 0 or not c.ids or c.ids[0] not in rows:
            continue
        rec = rows[c.ids[0]]
        cost = is_cost_record(rec)
        head = out.columns[j].header()
        for k, v in effective_params(rec, sidecars).items():
            if k in out.row_params or k == "clk_mhz" or (cost and is_tb_param(k, out.tb_params)):
                continue
            if k in SPLIT_PARAMS and k in dict(out.columns[j].split):
                continue  # the column's heading names it ([cell], [hbm_u280_banks2])
            per.setdefault(k, {}).setdefault(head, set()).add(fmt(v))
    lines = []
    for k, cols in sorted(per.items()):
        if len(cols) < 2 or len({v for vs in cols.values() for v in vs}) < 2:
            continue
        by_val: dict[str, list[str]] = {}
        for h, vs in cols.items():
            by_val.setdefault(" / ".join(sorted(vs)), []).append(
                h.replace(" ↓", "").replace(" ↑", ""))
        lines.append(f"{k} = " + "; ".join(f"{v} in {', '.join(hs)}"
                                            for v, hs in by_val.items()))
    return lines


def _choose(dim: str, vals: set[str], cells: dict[int, list[tuple[Row, dict[str, Any]]]],
            base_at: list[tuple[Row, dict[str, Any]]], out: TradeOff, m: str) -> str:
    def of(r: Row, p: dict[str, Any]) -> str | None:
        return _dims(r, p, out.row_params, out.fixed, out.tb_params).get(dim)

    def score(x: str) -> tuple:
        rows = sum(any(of(r, p) == x for r, p in v) for v in cells.values())
        base = any(of(r, p) == x for r, p in base_at)
        latest = max((when(r).timestamp() for v in cells.values() for r, p in v
                      if of(r, p) == x), default=0.0)
        activity = 0
        if dim == "workload" and m.startswith("power"):
            src = x.partition(":")[0] if ":" in x else ("default" if x == "default-activity"
                                                        else "unstated")
            activity = -ACTIVITY_PREFERENCE.index(src) if src in ACTIVITY_PREFERENCE else -9
        corner_pref = (1 if x.lower() == DEFAULT_CORNER else 0) if dim == "corner" else 0
        # the value the cells already shown (earlier columns) were measured at: one row,
        # one design point, before the latest record
        agree = sum(1 for p in out.shown_points if p.get(dim) == x)
        return (activity, rows, corner_pref, base, agree, latest)

    return max(sorted(vals), key=score)


def _replicates(c: Cell, m: str, r: Row, v: list[tuple[Row, dict[str, Any]]],
                sidecars: dict[str, dict[str, Any]]) -> None:
    """A cell whose point was run at several replicates (seeds): the mean over the latest
    record of each, ``n=<count>`` beside it; the record shown stays the latest."""
    def point(x: Row) -> dict[str, Any]:
        return {k: val for k, val in effective_params(x, sidecars).items()
                if k not in REPLICATE_PARAMS}

    here = point(r)
    latest: dict[str, Row] = {}
    for x, _ in sorted(v, key=lambda xp: when(xp[0])):
        reps = {k: val for k, val in effective_params(x, sidecars).items()
                if k in REPLICATE_PARAMS}
        if reps and point(x) == here and x["tier"] == r["tier"] \
                and isinstance(results.value(x, m), int | float) \
                and not isinstance(results.value(x, m), bool):
            latest[json.dumps(reps, sort_keys=True, default=str)] = x
    if len(latest) < 2:
        return
    vals = [results.value(x, m) for x in latest.values()]
    c.value = sum(vals) / len(vals)
    c.text = f"{present.value_text(m, c.value)} n={len(vals)}"
    c.replicates = [x["id"] for x in latest.values()]


def _best(v: list[tuple[Row, dict[str, Any]]]) -> Row:
    """One record of a cell: labelled before unlabelled, then the latest (a tie within one
    second: the later line of the append-only file)."""
    return max(reversed([r for r, _ in v]), key=lambda r: (bool(r.get("variant")), when(r)))


def _cell(ctx: Context, m: str, r: Row) -> Cell:
    v = results.value(r, m)
    c = Cell(v, present.value_text(m, v), ids=[r["id"]])
    if r.get("estimated"):
        c.marks.append("estimated")
    if r["id"] in ctx.negative or cost_violation(r):
        c.marks.append("failed")
    if r.get("source", {}).get("dirty"):
        c.marks.append("dirty")
    if r.get("link") == "projection":
        spot = landing.for_record(r)
        if r.get("tools", {}).get("spot_ref") and (spot is None or spot.provisional):
            c.marks.append("provisional")
        b = landing.band(r, m)
        if b is not None and b.low != b.high:
            lo, hi = present.value_text(m, b.low), present.value_text(m, b.high)
            c.band = f"{lo}–{hi}"
            if b.verdict == "inconclusive":
                c.text = "inconclusive"
        else:
            c.marks.append("point")  # one value: the model's spread is not stated
    return c


def _fold(out: TradeOff) -> None:
    """A column with one value at every measured row, the baseline's included (DSP 0),
    becomes a line under the table: one line per metric, its scopes or presets named."""
    keep: list[int] = []
    folded: dict[str, list[str]] = {}
    for j, col in enumerate(out.columns):
        have = [i for i in range(len(out.rows)) if (i, j) in out.cells]
        texts = {out.cell(i, j).text for i in have}
        if len(have) >= 2 and 0 in have and len(texts) == 1:
            split = ", ".join(str(v) for _, v in col.split)
            unit = f" {col.info.unit}" if col.info.unit else ""
            # an estimate folded into the line keeps its word (csynth's clock is no fmax)
            est = any("estimated" in out.cell(i, j).marks for i in have)
            folded.setdefault(col.info.label, []).append(
                (f"{texts.pop()}{unit}", split, f"`{col.tier}`" + (", estimated" if est
                                                                  else "")))
            continue
        keep.append(j)
    out.folded = []
    for label, parts in folded.items():
        by_val: dict[tuple[str, str], list[str]] = {}
        for val, split, tier in parts:
            by_val.setdefault((val, tier), []).append(split)
        out.folded.append(label + " " + ", ".join(
            val + (f" [{', '.join(x for x in sp if x)}]" if any(sp) else "")
            + f" ({tier})" for (val, tier), sp in by_val.items()))
    _keep(out, keep)


def _cap(out: TradeOff) -> None:
    """At most :data:`MAX_COLUMNS`, by the metrics' priority; the rest are named."""
    if len(out.columns) <= MAX_COLUMNS:
        return
    order = sorted(range(len(out.columns)),
                   key=lambda j: (out.columns[j].info.priority, j))[:MAX_COLUMNS]
    out.dropped += [out.columns[j].header() for j in range(len(out.columns))
                    if j not in order]
    _keep(out, sorted(order))


def _keep(out: TradeOff, keep: list[int]) -> None:
    if len(keep) == len(out.columns):
        return
    cells = {}
    for nj, j in enumerate(keep):
        for i in range(len(out.rows)):
            if (i, j) in out.cells:
                cells[(i, nj)] = out.cells[(i, j)]
    out.columns = [out.columns[j] for j in keep]
    out.cells = cells


def _baseline_label(ctx: Context, bases: list[Row]) -> str:
    """The study's declared baseline variant or harness baseline, else the name most of
    the baseline cells carry."""
    name = ctx.baseline_name if ctx.baseline_name not in ("", "none") else ""
    if not name and bases:
        names = [r.get("variant") or design_module(r) for r in bases]
        ranked = sorted(set(names), key=lambda n: (-names.count(n), n))
        name = " / ".join(ranked[:3])
    return f"Baseline: {name}" if name else "Baseline"


# --- the plot ------------------------------------------------------------------------------


@dataclass
class PlotData:
    x_metric: str
    x_tier: str
    y_metric: str
    y_tier: str
    x_ratio: bool  # x shown as a ratio to the baseline
    points: list[tuple[float, float, str, bool]]  # x, y, label, is_baseline
    ids: list[str]


def plot_data(t: TradeOff) -> PlotData | None:
    """The main trade-off: the task metric against the cost or behaviour column that
    changes most over the rows, when both exist at two or more design points."""
    task = [j for j, c in enumerate(t.columns) if c.info.group == "task"]
    if not task or len(t.rows) < 3:
        return None
    y = task[0]
    # the axis is the column the design gains most on against the baseline (bytes not
    # read, area saved): that is what the task metric is traded for
    best, gain = None, 1.0
    for j, c in enumerate(t.columns):
        if c.info.group in ("task", "") or c.info.ratio != "x" or not c.info.better:
            continue
        ratios = [t.cell(i, j).ratio_value for i in range(1, len(t.rows))
                  if t.cell(i, j).ratio_value and isinstance(t.cell(i, y).value, int | float)]
        if len(ratios) < 2:
            continue
        g = 1 / min(ratios) if c.info.better == "lower" else max(ratios)
        if g > gain * 1.01:
            best, gain = j, g
    if best is None:
        return None
    use_ratio = all(t.cell(i, best).ratio_value is not None for i in range(1, len(t.rows))
                    if isinstance(t.cell(i, best).value, int | float)) \
        and t.columns[best].info.ratio == "x"
    pts: list[tuple[float, float, str, bool]] = []
    ids: list[str] = []
    for i, row in enumerate(t.rows):
        cx, cy = t.cell(i, best), t.cell(i, y)
        if not (isinstance(cx.value, int | float) and isinstance(cy.value, int | float)):
            continue
        if i == 0:
            xv = 1.0 if use_ratio else float(cx.value)
        else:
            xv = float(cx.ratio_value) if use_ratio and cx.ratio_value is not None \
                else float(cx.value)
        pts.append((xv, float(cy.value), row.label, i == 0))
        ids += cx.ids[:1] + cy.ids[:1]
    if sum(1 for p in pts if not p[3]) < 2:
        return None
    return PlotData(t.columns[best].metric, t.columns[best].tier, t.columns[y].metric,
                    t.columns[y].tier, use_ratio, pts, list(dict.fromkeys(ids)))
