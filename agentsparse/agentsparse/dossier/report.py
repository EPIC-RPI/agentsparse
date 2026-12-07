"""Build the feasibility dossier of a study (``asp dossier``).

Inputs: ``study.toml``, ``brief.md``, ``contract.md``, ``walkthrough.md``, ``decisions.md``,
the lint headers (module table) and ``results/records.jsonl``. Every number in the report
is read from a record and cited by its id; the only other numbers are counts (of records,
points, modules) and the lint result computed from the source when the dossier is made.
A link with no records is shown as "no evidence yet", never left out.
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agentsparse import __version__, results
from agentsparse import study as study_mod
from agentsparse.bridge.system import verdicts as _V
from agentsparse.bridge.system.record import soft_verdicts
from agentsparse.project import cited_ids, compare_tiers, landing
from agentsparse.project import registry as proj_registry
from agentsparse.project.tiers import TIER_NAMES, TIER_ORDER, rank, when
from agentsparse.results import card_identity

from . import boundary, declared, docs, match, staleness, tradeoff
from .brief import unquoted_paragraph
from .doc import Details, Doc, Table
from .evidence import (
    ALL_MODULES,
    FIDELITY_METRICS,
    METRIC_ORDER,
    MUTATED,
    Answer,
    Group,
    activity_short,
    activity_text,
    answer,
    answers_group,
    cell_sidecars,
    dirtiness_unknown,
    fmt,
    fmt_ratio,
    groups,
    identity_unverified,
    is_call_path_run,
    is_dirty,
    is_foreign,
    is_mutation,
    is_program_run,
    is_scenario_run,
    is_system_check,
    latest_failed_stall,
    latest_ts,
    metric_sort_key,
    mutation_sample,
    param_text,
    point_key,
    prefer_activity,
    ran_other_design,
    same_values,
    scope_of,
    scope_sort_key,
    scope_text,
    short_ids,
    stated_label,
    study_note,
    unit_label,
    where_ok,
    workload_class,
)

Row = dict[str, Any]

PRIVATE_STAMP = ("PRIVATE: unpublished work. Do not distribute, and do not use in any "
                 "public report.")



def baseline_name(st: Any) -> str:
    """What the trade-off table calls the baseline row: ``[baseline] variant``; else the
    study's own unit at ``[baseline] params`` (``op_spa, DENSE = 1``: the records of that
    row are the unit's at those parameters); else ``[harness] baseline``."""
    if st.baseline.get("variant"):
        return str(st.baseline["variant"])
    if st.baseline_params:
        return f"{st.top}, " + ", ".join(f"{k} = {v}" for k, v in st.baseline_params.items())
    return str(st.harness.get("baseline", ""))

class DossierError(ValueError):
    """The dossier cannot be produced as asked."""


@dataclass(frozen=True)
class LinkInfo:
    title: str
    question: str
    produced_by: str
    defaults: tuple[str, ...]


LINK_INFO: dict[str, LinkInfo] = {
    "function": LinkInfo(
        "Function: bit-exact against the golden model",
        "Does the unit compute exactly what its golden model computes, on the vectors it "
        "was given?",
        "`asp regress` (golden tests, RTL simulation), `asp gls`, `asp mutate`",
        ("bit_exact", "cycles_per_elem")),
    "accuracy": LinkInfo(
        "Function: accuracy of the design actually built",
        "Does the algorithm keep acceptable accuracy under the exact arithmetic the unit "
        "implements (not the floating-point policy)?",
        "the injector's fixed-point evaluation with the study's `spec.json` (bridge contract)",
        ("ppl", "accuracy")),
    "cost": LinkInfo(
        "Cost of the unit",
        "What does the unit itself cost in area, timing and power?",
        "`asp regress` and `asp synth` (FPGA), `asp asic` (ASAP7)",
        ("lut", "ff", "wns_ns", "area_um2", "fmax_mhz", "power_dyn_w")),
    "behaviour": LinkInfo(
        "Behaviour against the baseline",
        "What changes when the unit sits on a real data path, compared with the baseline "
        "unit in the same harness?",
        "the harness: simulation or `asp deploy run`, with the baseline run at every point",
        ("port_efficiency", "time_us", "gbps")),
    "projection": LinkInfo(
        "Projection to the landing spot",
        "What do the measured coefficients imply at the landing spot, under stated "
        "assumptions?",
        "`asp project <model>`, with `asp project list` naming the models",
        ("speedup", "end_to_end_speedup", "time_us", "overhead")),
}

# Question words -> metrics a question about them is answered with.
KEYWORD_METRICS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (r"\barea\b|\blut|resource", ("area_um2", "lut", "ff")),
    (r"timing|\bmhz\b|fmax|slack", ("wns_ns", "wns_ps", "fmax_mhz")),
    (r"power|energy", ("power_dyn_w", "power_leak_w")),
    (r"perplexity|\bppl\b|accuracy", ("ppl", "accuracy")),
    (r"speedup|faster|slower", ("speedup", "end_to_end_speedup")),
    (r"bandwidth|port efficiency|gb/s", ("port_efficiency", "gbps")),
    (r"cycle|throughput|latency", ("cycles_per_elem", "latency_cycles", "cycles")),
    (r"bit-exact|bit exact|correct", ("bit_exact",)),
)

# Question words -> link, in the order they are tried.
KEYWORD_LINKS: tuple[tuple[str, str], ...] = (
    (r"perplexity|\bppl\b|accuracy|\bloss\b", "accuracy"),
    (r"landing spot|projection|project|end-to-end|end to end|at scale", "projection"),
    (r"baseline|against|bandwidth|port efficiency", "behaviour"),
    (r"\barea\b|timing|\blut|power|fmax|\bmhz\b|asap7|resource", "cost"),
    (r"cycle|throughput|latency|bit-exact|correct", "function"),
)


# --- helpers ---------------------------------------------------------------------------

# How records without a variant label are named where labelled ones stand beside them.
#: the system check's soft qualifiers a record note leads with, shown in its dossier row
SOFT_LEADS = (_V.RULE_DECLARED, _V.RULE_NOT_EXERCISED, _V.SELF_CALIBRATED, _V.FORCED)
NO_LABEL = "no variant label (recorded without --variant)"


def _ref(rid: str) -> str:
    return "{rec:" + rid + "}"


def _refs(ids: list[str], limit: int = 3) -> str:
    ids = list(dict.fromkeys(i for i in ids if i))
    shown = " ".join(_ref(i) for i in ids[:limit])
    return shown + (f" +{len(ids) - limit} more" if len(ids) > limit else "")


def _tier_text(tier: str, estimated: bool) -> str:
    return f"`{tier}`" + (" (estimated)" if estimated else "")


def _group_text(g: Group) -> str:
    """How a group is named in running text: its tier, the projection model, the landing
    spot (provisional unless it is the measured reference), estimated."""
    model = f" `{g.model}`" if g.model else ""
    return f"`{g.tier}`{model}{_spot_text(g.spot)}" + (" (estimated)" if g.estimated else "")


def _spot_text(ref: str) -> str:
    """`` at spot `X` (provisional)`` for a spot projection group, "" otherwise."""
    if not ref:
        return ""
    try:
        provisional = landing.get(ref).provisional
    except landing.SpotError:
        provisional = True  # a spot this package does not know: never quoted as measured
    return f" at spot `{ref}`" + (" (**provisional**)" if provisional else " (reference)")


def _band_cell(rec: Row, m: str) -> str | None:
    """A metric quoted as its band when the record carries one (results.md:
    ``<m>_low`` / ``<m>_high``): ``nominal (low .. high)``, or ``INCONCLUSIVE (low ..
    high)`` for a ratio band containing 1. ``None`` without a band."""
    met = rec.get("metrics", {})
    if f"{m}_low" not in met or f"{m}_high" not in met:
        return None
    b = landing.band(rec, m)
    if b is None:
        lo, hi = met[f"{m}_low"]["value"], met[f"{m}_high"]["value"]
        return f"band {fmt(lo)} .. {fmt(hi)} (no nominal)"
    if b.verdict == "inconclusive":
        return f"INCONCLUSIVE ({fmt(b.low)} .. {fmt(b.high)})"
    return f"{fmt(b.nominal)} ({fmt(b.low)} .. {fmt(b.high)})"


def _unit_of(rows: list[Row], metric: str) -> str:
    for r in rows:
        m = r.get("metrics", {}).get(metric)
        if m:
            return m["unit"]
    return ""


def _with_unit(text: str, unit: str) -> str:
    return text if unit in ("count", "bool", "1", "", "x", "fraction", "ratio", "cycles",
                            "cycles/elem") else f"{text} {unit}"


def _memory_of(pair: Row) -> str:
    """The memory preset a fidelity pair's cheaper tier ran on (``params.memory``), or
    "" when it names none."""
    v = (pair.get("params") or {}).get("memory")
    return "" if v is None else str(v)


def _span(lo: float, hi: float) -> str:
    a, b = fmt_ratio(lo), fmt_ratio(hi)
    return a if a == b else f"{a} to {b}"


def _sortable(v: Any) -> tuple[int, Any]:
    if isinstance(v, bool):
        return (1, int(v))
    if isinstance(v, int | float):
        return (0, v)
    return (2, str(v))


def _git(root: Path, *args: str) -> str | None:
    from agentsparse.hwtools import launch

    out = launch.git(["-C", str(root), *args], timeout=20)
    return out.stdout.strip() if out.returncode == 0 else None


def _source_commit(root: Path) -> str | None:
    """The last commit that changed the study, the generated reports aside
    (``results.records.GENERATED_REPORTS``): the revision the dossier describes. HEAD would
    change with every commit of the dossier itself, so a committed dossier regenerated
    would never match its committed copy."""
    from agentsparse.results.records import GENERATED_REPORTS

    spec = ["--", ".", *(f":(exclude){name}" for name in GENERATED_REPORTS)]
    found = _git(root, "log", "-1", "--format=%h", *spec)
    return found or _git(root, "rev-parse", "--short", "HEAD")


def _is_repo_root(root: Path) -> bool:
    top = _git(root, "rev-parse", "--show-toplevel")
    return top is not None and Path(top).resolve() == root.resolve()


# --- the report ------------------------------------------------------------------------


class Builder:
    def __init__(self, root: Path, *, lint: bool = True,
                 include_superseded: bool = False) -> None:
        self.st = study_mod.load(root)
        self.root = self.st.root
        every = self.every = results.load(self.root)
        # retracted records, retractions and migration records take no part (results.md);
        # records superseded by a later design revision neither, unless asked for: they
        # are counted and listed in the appendix
        self.all_ids = {r["id"] for r in every}
        self.retracted = {rid: by for rid, by in results.withdrawn(every).items()
                          if rid in self.all_ids}
        self.retracted_rows = [r for r in every if r["id"] in self.retracted]
        self.include_superseded = include_superseded
        self.superseded = {rid: by for rid, by in results.superseded(every).items()
                           if rid in self.all_ids}
        self.superseded_rows = [r for r in every if r["id"] in self.superseded]
        raw = results.active(every, include_superseded=include_superseded)
        try:
            results.conventions.require_migrated(raw, results.records_path(self.root))
        except results.conventions.UnmigratedRecords as exc:
            raise DossierError(str(exc)) from None
        from agentsparse.results.query import formal_verdict, passed

        violated: list[str] = []
        checked: list[Row] = []
        unproven: dict[str, list[str]] = {"unknown": [], "vacuity_unchecked": []}
        for r in raw:
            why = tradeoff.cost_violation(r) if r.get("ok") else None
            verdict = formal_verdict(r)  # a proof without a verdict is never a pass
            if verdict in unproven:
                unproven[verdict].append(f"{_ref(r['id'])} ({r.get('unit')})")
            if why is None and r.get("ok") and not passed(r):
                checked.append({**r, "ok": False})  # the one rule (results.query.passed)
            elif verdict == "vacuity_unchecked" and not r["metrics"].get("vacuity_unchecked"):
                # a record from before the rule: its table cells read as what it is
                checked.append({**r, "metrics": {**r["metrics"],
                                                 "proven": {"value": 0, "unit": "count"},
                                                 "vacuity_unchecked": {"value": 1,
                                                                       "unit": "count"}}})
            elif why:
                violated.append(f"{_ref(r['id'])} ({why})")
                checked.append({**r, "ok": False})
            else:
                checked.append(r)
        self.violation_notes: list[str] = []
        if violated:
            self.violation_notes.append(
                f"{len(violated)} cost record(s) stamped `ok: true` violated setup or hold "
                f"timing or DRC and are treated as failed (`ok: false`): "
                f"{', '.join(violated[:6])}"
                + (" …" if len(violated) > 6 else "") + "."
            )
        self.unproven = unproven  # formal records that are not proofs (brief: health)
        for verdict, what in (("unknown", "gave no verdict (a proof that timed out or whose "
                               "covers were not reached) and are treated as failed"),
                              ("vacuity_unchecked", "hold under assumptions no cover shows "
                               "satisfiable (vacuity unchecked): not proven; older ones, "
                               "stamped proven, are shown with vacuity_unchecked 1")):
            if unproven[verdict]:
                self.violation_notes.append(
                    f"{len(unproven[verdict])} `formal` record(s) {what}: "
                    f"{', '.join(unproven[verdict][:6])}"
                    + (" …" if len(unproven[verdict]) > 6 else "") + ".")
        self._check: staleness.Checker | None = None
        self._rev: list[Any] = []  # the design-revision function, once built
        # an engine run imported as this study's unit (unit_matches_study, frozen at the
        # import) whose design files changed since is a run of an earlier revision now
        self.unit_rechecked: dict[str, str] = {}  # id -> the file that changed
        self.rows = self._unit_now(checked)
        # declared negative controls (study.toml [[negative_control]], results.controls):
        # runs of a planted fault, evidence about the checks; out of every table, answer and
        # failed-run count, said in the health line and record health
        from agentsparse.results import controls as ctl

        decl = ctl.declared_quiet(self.st.raw)
        self.control_rows = [r for r in self.rows if ctl.is_control(r, decl)]
        self.controls = ctl.verdicts(self.rows, decl)  # the design's rows: the same check
        self.rows = [r for r in self.rows if not ctl.is_control(r, decl)]
        # card runs of other designs (``asp xclbin run``, harness foreign) are not evidence
        # for the study's design: their own table (foreign_section), in no other table,
        # answer or check; they are counted and listed in the appendix
        self.foreign = [r for r in self.rows if is_foreign(r)]
        # sequencer program runs (asp seq record): the call path, not a design point; their
        # own table (program_section), in no other table, answer or check
        self.programs = [r for r in self.rows if is_program_run(r) and not is_foreign(r)]
        # scenario runs (bridge.scenario): likewise their own table (scenario_section)
        self.scenarios = [r for r in self.rows if is_scenario_run(r) and not is_foreign(r)]
        # system checks (bridge.system): likewise their own table (system_check_section)
        self.system_checks = [r for r in self.rows if is_system_check(r)
                              and not is_foreign(r)]
        own = [r for r in self.rows if not is_foreign(r) and not is_call_path_run(r)]
        # mutation records are evidence about the testbench (their own table, never a
        # measurement row); every other table reads the ok records
        self.mutations = [r for r in own if is_mutation(r)]
        # a card run that does not establish what ran (results.card_identity.verified)
        # measured an unknown design: in no table, answer, pairing or check (record health
        # counts it, the appendix lists it)
        self.ok = [r for r in own if r["ok"] and not is_mutation(r)
                   and not identity_unverified(r)]
        # what the verdict may answer from: the ok records and completed mutation runs
        self.evidence = self.ok + [r for r in self.mutations if r["ok"]]
        self.by_id = {r["id"]: r for r in self.rows + self.control_rows}
        self.brief = docs.read(self.root / "brief.md")
        self.contract = docs.read(self.root / "contract.md")
        self.walk = docs.read(self.root / "walkthrough.md")
        self.decisions = docs.read(self.root / "decisions.md")
        self.verdict_doc = docs.read(self.root / "verdict.md")
        # A failed run the author cites (verdict.md, decisions.md) is a negative result:
        # a candidate is shown, marked failed, in the tables and answers; a baseline is named
        # but left out of the tables (an uncited failed run is
        # listed under what was not done).
        cited = self._cited_ids()
        self.negative = {r["id"] for r in own
                         if not r["ok"] and not is_mutation(r) and r["id"] in cited}
        # Keep self.ok strictly passing (ok: true) so failed runs never enter fidelity
        # geomeans, projection-vs-measurement comparisons, module pass claims, or baseline
        # denominators; cited failed *candidate* runs appear only as marked negative results.
        shown_failed = [{**r, "ok": True} for r in own
                        if r["id"] in self.negative and r.get("role") == "candidate"]
        # A stall check (harness stall) answers for its point by its latest run whatever
        # its ok: a pass an earlier run made never stands for a point that deadlocks now
        # (2026-11-29, a review: a frame the vectors gained deadlocked the design while the
        # earlier pass answered "deadlock free yes"). Shown in place, marked FAILED, and
        # still counted under record health as a failed run.
        self.hang_failed = latest_failed_stall(own)
        shown_failed += [{**r, "ok": True} for r in own if r["id"] in self.hang_failed
                         and r["id"] not in self.negative]
        self.shown_rows = self.ok + shown_failed
        self.evidence += shown_failed
        self.run_lint = lint
        self.private = self.st.visibility == "private" or any(
            r["visibility"] == "private" for r in self.rows)
        self.doc = Doc(title=f"Feasibility audit: {self.st.name}",
                       stamp=PRIVATE_STAMP if self.private else "",
                       short=short_ids(self.rows))
        self.not_done: list[str] = []
        self.shown: set[str] = set()  # ids displayed in a table (latest per point)
        self.plan_answers: dict[int, Answer] = {}  # question -> records answering it
        self.written: dict[int, str] = {}
        self.written_raw: dict[int, tuple[str, str, list[str]]] = {}
        self.qrows: list[dict[str, Any]] = []
        self.verdict_lead = ""
        self.empty_links: list[str] = []
        self.stale_ids: set[str] = set()
        self.stale_causes: dict[str, str] = {}  # stale id -> staleness.cause()
        self.older_fresh = 0  # records from earlier commits whose inputs did not change
        self.dirty_ids: set[str] = set()
        self.dirty_unknown_ids: set[str] = set()  # shown records naming no dirtiness
        self.unknown_ids: set[str] = set()  # shown records whose commit cannot be compared
        self.off_pin_ids: set[str] = set()  # shown records made off the framework pin
        # card runs that do not establish what ran (results.card_identity.verified): left
        # out of self.ok above, counted under Record health
        self.unverified = [r for r in own if r["ok"] and identity_unverified(r)]
        # card runs before the identity cutoff that name no bitstream: evidence, counted
        self.no_identity = card_identity.without_identity(own)
        self.fresh_notes: list[str] = []
        self.health: list[str] = []  # the record-health lines (audit), also counted
        self.tradeoff: tradeoff.TradeOff | None = None
        self.modules = self._modules()
        from agentsparse.flow import depends

        self.pins = depends.summary(self.root, self.st.raw)  # the header's provenance line
        from agentsparse.kernel import units as kunits

        # a kernel study's units other studies build, each at its pin (kernel.units)
        self.kernel_units = [r.line() for r in kunits.report(self.root, self.st.raw)[0]
                             if r.unit.study]
        self.sidecars = cell_sidecars(self.root)
        self.study_units = self._study_units()
        self.boundary = docs.boundary_state(self.contract)
        self.state_check = self._check_state()
        try:
            self.declared = declared.config(self.st.raw)
        except declared.DeclarationError as exc:
            raise DossierError(f"study.toml: {exc}") from None

    def _unit_now(self, rows: list[Row]) -> list[Row]:
        """``rows`` with every engine run whose ``unit_matches_study`` says ``true`` re-read
        at HEAD: when a source file of its design changed since the commit it ran
        (:mod:`.staleness`), it ran an earlier revision of the unit, and its row says
        ``false: <that file>``; when that commit is not in the history, ``unknown: ...``
        (the record is not changed; :attr:`unit_rechecked` lists them). The import wrote
        the match against the study as it was then."""
        if not _is_repo_root(self.root):
            return rows
        out = []
        for r in rows:
            t = r.get("tools") or {}
            if t.get("engine_run") and str(t.get("unit_matches_study", "")) == "true" and \
                    (r.get("source") or {}).get("commit"):
                f = self._checker().check(r)
                files = [w for w, _ in f.real if not w.startswith(
                    ("record ", "package ", staleness.CHECKER_INPUT))
                         and w not in (*staleness.SETTINGS_FILES, staleness.LAW_INPUT,
                                       staleness.UNIT_INPUT)]
                commit = r["source"]["commit"]
                if f.unknown:  # its commit is not in the history: nothing to compare
                    self.unit_rechecked[r["id"]] = f"commit {commit} not in the history"
                    r = {**r, "tools": {**t, "unit_matches_study":
                                        f"unknown: the commit it ran, {commit}, is not in "
                                        "this repository's history"}}
                elif files:
                    self.unit_rechecked[r["id"]] = files[0]
                    r = {**r, "tools": {**t, "unit_matches_study": f"false: {files[0]}"}}
            out.append(r)
        return out

    def _study_units(self) -> list[str]:
        units = (self.st.raw.get("dossier") or {}).get("units")
        if isinstance(units, list) and units:  # [dossier] units (declared.py)
            return [str(u) for u in units]
        raw = (self.st.raw.get("study") or {}).get("units")
        if isinstance(raw, list) and raw:
            return [str(u) for u in raw]
        return [str(self.st.top)]

    def is_unit(self, r: Row) -> bool:
        """A record about one of the study's own units (not a submodule)."""
        mod_set = set(self.modules)
        return any(tradeoff.is_top_level(r, u, mod_set) for u in self.study_units)

    def _check_state(self) -> boundary.StateCheck | None:
        """The contract's state inventory against the recorded cost points (questions,
        never failures)."""
        if self.boundary is None:
            return None
        return boundary.check(self.boundary, self.ok, self.is_unit)

    def _defaults(self) -> dict[str, Any]:
        """The study's own parameter values (model/config.py with derive()), or none."""
        try:
            return dict(study_mod.params(self.root))
        except Exception:  # noqa: BLE001 - a study whose config does not load still renders
            return {}

    def _modules(self) -> dict[str, dict[str, Any]]:
        """The study's module headers (``lint.headers``), or none when they cannot be read."""
        try:
            from agentsparse import lint

            return dict(lint.headers(self.st))
        except Exception:  # noqa: BLE001 - the dossier still renders without lint
            return {}

    def _tb_only_params(self) -> frozenset[str]:
        import ast

        cfg = self.root / "model" / "config.py"
        if not cfg.is_file():
            return frozenset()
        out: set[str] = set()
        with contextlib.suppress(OSError, SyntaxError, ValueError):
            tree = ast.parse(cfg.read_text(errors="replace"))
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "TB_ONLY" for t in node.targets
                ):
                    val = ast.literal_eval(node.value)
                    if isinstance(val, set | frozenset | list | tuple | dict):
                        out.update(str(x) for x in val)
        return frozenset(out)

    def tradeoff_table(self) -> tradeoff.TradeOff | None:
        """The brief's trade-off table (:mod:`.tradeoff`), from the evidence records."""
        names = {k for r in self.ok for k in r.get("params", {})}
        names |= {k for v in self.sidecars.values() for k in v}
        plan = getattr(self, "plan", None) or docs.evidence_plan(self.contract, TIER_ORDER)
        points = [docs.plan_where(e.text, names) for e in plan.values()]
        plan_metrics = [self._entry_metrics(e) for e in plan.values()]
        clock = self.st.target.get("clk_mhz")
        ctx = tradeoff.Context(
            self.evidence, str(self.st.top), self.st.baseline_params, points, self.sidecars,
            set(self.modules), self._pairs, negative=self.negative,
            baseline_name=baseline_name(self.st),
            clock=float(clock) if isinstance(clock, int | float) else None,
            tb_params=self._tb_only_params(), plan_metrics=plan_metrics,
            match_metric=str(self.st.baseline.get("match") or ""),
            axes=self.declared.axes, replicates=frozenset(self.declared.replicates),
            units=list(self.study_units), fixed=dict(self.declared.fixed),
            links=list(self.declared.links), check_ports=True,
            io_declared=study_mod.io_delay_of(self.st.target),
            defaults=self._defaults(),
            is_stale=(lambda r: self._checker().check(r).stale)
            if _is_repo_root(self.root) else None)
        matched = match.spec(self.st.baseline)
        self.tradeoff = None
        if matched is not None:  # [baseline] match: the table at the matched metric
            self.tradeoff = match.table([r for r in self.evidence if self.is_unit(r)],
                                        matched)
        if self.tradeoff is None:
            self.tradeoff = tradeoff.build(ctx)
        if self.tradeoff is not None:
            self.shown.update(self.tradeoff.ids())  # checked for staleness with the rest
        return self.tradeoff

    def declared_section(self) -> None:
        """Every row of the tables study.toml declares (the brief shows the first
        ``max_rows``)."""
        if not self.declared.tables:
            return
        self.doc.h(2, "Declared tables", "declared")
        for k, spec in enumerate(self.declared.tables):
            whole = dataclasses.replace(spec, max_rows=10**9)
            t = declared.build_table(whole, self.ok)
            ids = [i for row in t.rows for i in row.ids]
            # shown: checked for staleness with the rest (the brief shows a subset); the
            # marks are the record health's, read here before its section is written
            self.shown.update(ids)
            repo = _is_repo_root(self.root)
            stale = {i for i in ids if repo and i in self.by_id
                     and self._checker().check(self.by_id[i]).stale}
            dirty = {i for i in ids if i in self.by_id and is_dirty(self.by_id[i])}
            declared.render(self.doc, t, f"declared-{k + 1}",
                            marks={"stale": stale, "dirty": dirty})

    def _cited_ids(self, rows: list[Row] | None = None) -> set[str]:
        """Record ids (full, or a unique hex suffix) the author's documents cite, among
        ``rows`` (default: the records the dossier reads)."""
        everyone = [{"id": r["id"]} for r in (self.rows if rows is None else rows)]
        out: set[str] = set()
        for doc in (self.verdict_doc, self.decisions):
            if not doc.exists:
                continue
            for m in docs.ID_TOKEN.finditer(doc.path.read_text()):
                try:
                    out.add(results.resolve(everyone, m.group(1)))
                except KeyError:
                    continue
        return out

    def _failed_mark(self, ids: list[str]) -> str:
        """`` (FAILED run, cited by the author: a negative result)`` when one of ``ids`` is
        a cited failed run, else ""."""
        bad = [i for i in ids if i in self.negative]
        hang = [i for i in ids if i in self.hang_failed and i not in self.negative]
        out = ""
        if bad:
            out += ("; includes failed run(s) the author cites as a negative result (ok: "
                    "false): " + " ".join(_ref(i) for i in bad))
        if hang:
            out += ("; includes stall check(s) whose latest run at the point failed (ok: "
                    "false): " + " ".join(_ref(i) for i in hang))
        return out

    # .. sections ..........................................................................

    def build(self) -> Doc:
        """The audit: everything behind the brief, laid out for lookup."""
        self.header()
        self.verdict()
        self.tradeoff_table()
        self.declared_section()
        self.questions_section(1)
        self.link_section(2, "function", sub=("function", "accuracy"))
        self.link_section(3, "cost")
        self.link_section(4, "behaviour")
        self.foreign_section()
        self.program_section()
        self.scenario_section()
        self.system_check_section()
        self.projection_section(5)
        self.fidelity_section(6)
        self.walkthrough_section(7)
        self.waivers_section(8)
        self.not_done_section(9)
        self.health_section(10)
        self.decisions_section(11)
        self.appendix()
        self.close()
        return self.doc

    def close(self) -> None:
        """Release the staleness checker (its git process, HEAD's config module): one per
        build, so every section reads the same cached findings."""
        if self._check is not None:
            self._check.close()
            self._check = None

    def header(self) -> None:
        d, st = self.doc, self.st
        d.p("The audit behind the study's brief ([dossier.md](dossier.md)): every number "
            "the brief quotes, and every other record, laid out for lookup. Generated by "
            "`asp dossier` from the study's documents and its records "
            "(`results/records.jsonl`). Every number is read from a record and cites it by a "
            "short id in backticks; the record list at the end has every record in full. "
            "The **tier** says how a number was obtained; **estimated** marks a number that "
            "was modelled rather than measured. Where a link has no records the report says "
            "**no evidence yet**.", "lead")
        head = _source_commit(self.root) if _is_repo_root(self.root) else None
        self.head = head or ""
        src = f"commit `{head}`" if head else "not a git repository"
        d.p(f"Study `{st.name}` ({st.visibility}), flavor `{st.flavor}`, top `{st.top}`; "
            f"harness `{st.harness.get('name', 'none')}`, baseline "
            f"`{st.harness.get('baseline', 'none')}`; target {st.target.get('clk_mhz')} MHz, "
            f"ASIC `{st.target.get('asic')}`. Source: {src}. Records: "
            f"{len(self.rows) + len(self.control_rows)} "
            f"({sum(1 for r in self.rows if not r['ok'])} not ok"
            + (f"; {len(self.control_rows)} of declared negative controls"
               if self.control_rows else "")
            + (f"; {len(self.retracted)} retracted and left out, listed in the appendix"
               if self.retracted else "")
            + (f"; {len(self.superseded)} superseded by a later design revision and "
               + ("shown (--include-superseded)" if self.include_superseded else
                  "left out, kept for comparison and listed in the appendix")
               if self.superseded else "") + "), latest "
            f"{latest_ts(self.rows) or 'none'}. Rendered with agentsparse {__version__}.", "small")
        d.h(2, "Study at a glance", "glance")
        rows = []
        for label, names in (("Unit", ("unit",)), ("Landing spot", ("landing spot",)),
                             ("Workload", ("workload",)), ("Baseline", ("baseline",)),
                             ("Limits", ("limits",))):
            body = self.brief.section(*names)
            if body is None or docs.is_template(body):
                text = "*not written in brief.md*" if self.brief.exists else "*no brief.md*"
            else:
                text = unquoted_paragraph(body)
            rows.append([label, text])
        status = (_status_text(docs.contract_state(self.contract)) if self.contract.exists
                  else "*no contract.md*")
        rows.append(["Interface contract", status])
        d.table(["", "From the brief (quoted)"], rows)

    # .. verdict ...........................................................................

    def _infer_link(self, q: str) -> str | None:
        low = q.lower()
        for pattern, link in KEYWORD_LINKS:
            if re.search(pattern, low):
                return link
        return None

    def _entry_metrics(self, entry: docs.PlanEntry) -> list[str]:
        """The metrics a plan entry names: its "metrics" clause as written, else (an entry
        written without one, ``function at `sim_rtl` (`bit_exact`)``) only its backticked
        names that are metric names (carried by a record of the study, or a name the tools
        emit): a module, harness unit or file in backticks is not a metric, and reading one
        as a metric left every record unmatched ("no evidence yet")."""
        if entry.metrics_stated:
            return list(entry.metrics)
        from agentsparse.results.records import DEFAULT_UNITS

        from . import present

        known = {m for r in self.rows for m in r.get("metrics", {})} | set(DEFAULT_UNITS)
        known |= {m.name for m in present.METRICS}
        known |= {m for info in LINK_INFO.values() for m in info.defaults}
        known |= {m for _, ms in KEYWORD_METRICS for m in ms}
        return list(dict.fromkeys(m for m in entry.metrics if m in known))

    def _question_metrics(self, q: str, link: str, plan: docs.PlanEntry | None) -> list[str]:
        named = self._entry_metrics(plan) if plan else []
        if named:
            return named
        low = q.lower()
        found: list[str] = []
        for pattern, metrics in KEYWORD_METRICS:
            if re.search(pattern, low):
                found += [m for m in metrics if m not in found]
        return found or list(LINK_INFO[link].defaults)

    def _by(self, rows: list[Row], question: str) -> str | None:
        """The varying parameter the question names first (answers are split by it)."""
        named = []
        for k in self._varying(rows):
            m = re.search(rf"(?<![A-Za-z0-9_]){re.escape(k)}(?![A-Za-z0-9_])", question)
            if m:
                named.append((m.start(), k))
        return min(named)[1] if named else None

    def _summary(self, g: Group, metrics: list[str], question: str, limit: int = 3,
                 where: dict[str, list[Any]] | None = None) -> tuple[list[str], list[str]]:
        """The answer over the group's latest points (restricted to the evidence plan's
        ``where`` points when it names them): candidates per variant, then the baseline,
        each cited; the ids cited are returned too."""
        latest = [r for r in g.latest if _where_ok(r, where)] if where else g.latest
        cands = [r for r in latest if r["role"] == "candidate"]
        bases = [r for r in latest if r["role"] == "baseline"]
        rows = cands or latest
        variants = list(dict.fromkeys(sorted(r.get("variant", "") for r in rows)))
        if not any(sum(r.get("variant", "") == v for r in rows) > 1 for v in variants):
            variants = [None]  # one label per point: labels, not alternative designs
        parts, ids = [], []
        for v in variants:
            sub = [r for r in rows if v is None or r.get("variant", "") == v]
            for run, run_rows in _projection_runs(sub):
                texts, sub_ids = self._summary_rows(g, run_rows, metrics, question, limit)
                for text in texts:
                    if run:
                        text = f"{run}: {text}"
                    parts.append(f"variant `{v}`: {text}" if len(variants) > 1 and v else
                                 f"{NO_LABEL}: {text}" if len(variants) > 1 else text)
                ids += sub_ids
        if cands and bases:
            text, sub_ids = self._baseline_text(bases, metrics, limit)
            if text:
                parts.append(text)
                ids += sub_ids
        if not where:
            varying = sorted(self._varying(rows), key=lambda k: -_distinct(rows, k))
            axis = self._by(rows, question) or (varying[0] if varying else None)
            mixed: list[str] = []  # independent of the axis and of each other (not widths)
            for k in varying:
                if k != axis and not any(_determined(rows, a, k) for a in [axis, *mixed]):
                    mixed.append(k)
            spans = []
            for k in mixed[:2]:
                vals = _values(rows, k)
                spans.append(f"{k} {param_text(vals[0])} to {param_text(vals[-1])}")
            if spans:
                parts.append("the range spans every recorded point, test points included ("
                             + ", ".join(spans) + "); name the points of interest in the "
                             "contract's evidence plan (for example "
                             f"`{mixed[0]}={param_text(_mode(rows, mixed[0]))}`) to restrict it")
        return parts, ids

    def _baseline_text(self, bases: list[Row], metrics: list[str], limit: int
                       ) -> tuple[str, list[str]]:
        names = sorted({r.get("variant", "") for r in bases} - {""})
        label = "baseline" + (f" ({', '.join(f'`{n}`' for n in names)})" if names else "")
        bits, ids, used = [], [], 0
        for m in metrics:
            have = [r for r in bases if results.value(r, m) is not None]
            if not have or used >= limit:
                continue
            if m in results.conventions.POWER_METRICS:
                have = prefer_activity(have)  # the same source the candidates are quoted at
            used += 1
            text, sub = self._range(have, m, _unit_of(have, m), points=False)
            bits.append(f"{m} {text}")
            ids += sub
        return (f"{label}: " + "; ".join(bits) if bits else ""), ids

    def _summary_rows(self, g: Group, rows: list[Row], metrics: list[str], question: str,
                      limit: int) -> tuple[list[str], list[str]]:
        """One sentence per metric over ``rows`` (candidates of one variant), split by the
        parameter the question names, with the candidate ÷ baseline span."""
        by = self._by(rows, question)
        parts, ids = [], []
        used = 0
        for m in metrics:
            have = [r for r in rows if results.value(r, m) is not None]
            if not have or used >= limit:
                continue
            used += 1
            unit = _unit_of(have, m)
            if any(_band_cell(r, m) is not None for r in have):
                # a band is never quoted by its nominal alone (results.md)
                text, sub_ids = self._band_text(have, m, unit)
                parts.append(text)
                ids += sub_ids
                continue
            shown_m = m
            if m in results.conventions.POWER_METRICS:
                have = prefer_activity(have)  # gate-level, then RTL, then default
                shown_m = f"{m} ({', '.join(sorted({activity_short(r) for r in have}))})"
            constant = len({fmt(results.value(r, m)) for r in have}) == 1
            if by is not None and not constant and len({fmt(r["params"].get(by))
                                                         for r in have}) <= 6:
                bits = []
                for val in sorted({fmt(r["params"].get(by)): r["params"].get(by)
                                   for r in have}.values(), key=_sortable):
                    sub = [r for r in have if r["params"].get(by) == val]
                    text, sub_ids = self._range(sub, m, unit, points=False)
                    bits.append(f"{by}={fmt(val)}: {text}")
                    ids += sub_ids
                parts.append(f"{unit_label(shown_m, unit)} " + "; ".join(bits))
            else:
                text, sub_ids = self._range(have, m, unit, points=True)
                parts.append(f"{shown_m} {text}")
                ids += sub_ids
            keep_ids = ({r["id"] for r in have if r["id"] not in self.negative}
                        or {r["id"] for r in have})
            pairs = [p for p in self._pairs(g.all_ok, m, g.tier)
                     if p["baseline_id"] and p["candidate_id"] in keep_ids]
            ratios = [p["ratio"] for p in pairs if p["ratio"] is not None]
            if ratios:
                span = _span(min(ratios), max(ratios))
                parts[-1] += f"; candidate ÷ baseline {span}"
                ids += [p["baseline_id"] for p in pairs]
        return parts, ids

    def _band_text(self, rows: list[Row], m: str, unit: str) -> tuple[str, list[str]]:
        """``m`` over ``rows`` as bands, one per point (at most six), each cited."""
        varying = self._varying(rows)
        bits, ids = [], []
        for r in sorted(rows, key=lambda r: tuple(_sortable(r.get("params", {}).get(k))
                                                  for k in varying))[:6]:
            band = _band_cell(r, m)
            if band is None:
                band = f"{fmt(results.value(r, m))} (no band recorded)"
            where = " ".join(f"{k}={fmt(r['params'].get(k))}" for k in varying
                             if k in r.get("params", {}))
            bits.append(f"{where + ': ' if where else ''}{_with_unit(band, unit)} "
                        f"{_ref(r['id'])}")
            ids.append(r["id"])
        more = f" (+{len(rows) - 6} more points)" if len(rows) > 6 else ""
        return f"{m} as nominal (band): " + "; ".join(bits) + more, ids

    def _range(self, rows: list[Row], m: str, unit: str, points: bool) -> tuple[str, list[str]]:
        vals = [(results.value(r, m), r["id"]) for r in rows]
        n = len(vals)
        if all(isinstance(v, bool) for v, _ in vals):
            k = sum(1 for v, _ in vals if v)
            ids = [i for _, i in vals]
            what = "true" if m != "bit_exact" else "yes"
            no = [i for v, i in vals if not v]  # the points that say no, named
            hang = [i for i in no if i in self.hang_failed]
            tail = (f"; false at {len(no)} {_refs(no)}" if no else "") + (
                " (**FAILED**: a stall check failed at its latest run there)" if hang else "")
            return f"{what} at {k} of {n} point(s) {_refs(ids)}{tail}", ids
        nums = [(v, i) for v, i in vals if not isinstance(v, bool)]
        lo = min(nums, key=lambda x: x[0])
        hi = max(nums, key=lambda x: x[0])
        if lo[0] == hi[0]:
            where = ("" if not points or n < 2 else " at both points" if n == 2
                     else f" at all {n} points")
            return f"{_with_unit(fmt(lo[0]), unit)}{where} {_refs([i for _, i in nums])}", \
                [i for _, i in nums]
        txt = (_with_unit(f"{fmt(lo[0])} {_ref(lo[1])} to {fmt(hi[0])} {_ref(hi[1])}", unit)
               + (f" over {n} points" if points else ""))
        return txt, [lo[1], hi[1]]

    def verdict(self) -> None:
        """Per question of the brief: the records that answer it (``plan_answers``), the
        status against the planned tier, the full evidence with record ids, the author's
        statement. Computed here, rendered by :meth:`questions_section` (the audit) and by
        the brief."""
        qs = docs.questions(self.brief)
        plan = docs.evidence_plan(self.contract, TIER_ORDER)
        self.plan = plan
        unreadable = docs.plan_unreadable(self.contract, TIER_ORDER)
        self.qrows: list[dict[str, Any]] = []
        answered, partly = 0, 0
        for n, q in enumerate(qs, 1):
            entry = plan.get(n)
            link = (entry.link if entry and entry.link else None) or self._infer_link(q)
            inferred = not (entry and entry.link)
            row: dict[str, Any] = {"n": n, "q": q, "link": link, "inferred": inferred,
                                   "planned": entry.tier if entry else None, "parts": [],
                                   "tier": "", "estimated": None, "status": "",
                                   "state": "none", "prefix": "", "suffix": "",
                                   "metrics": [], "reason": ""}
            self.qrows.append(row)
            # the plan entry cannot be read: said so, never shown as "no evidence yet"
            unread = unreadable.get(n) or (docs.NO_PAIR if entry and not entry.link else "")
            if unread and link is not None:
                self.not_done.append(f"Question {n}: {unread}; answered from the link its "
                                     f"question words name (`{link}`).")
            if link is None and unread:
                self._unreadable(row, unread)
                continue
            if link is None:
                row["status"] = ("Cannot place: the question names no link and the "
                                 "evidence plan has no entry for it")
                row["state"] = "unplaced"
                self.not_done.append(f"Question {n} could not be tied to a link; add a "
                                     f"`Q{n}:` entry to the evidence plan in contract.md.")
                continue
            metrics = self._question_metrics(q, link, entry)
            names = {k for r in self.ok for k in r.get("params", {})}
            where = docs.plan_where(entry.text, names) if entry else {}

            planned = entry.tier if entry else None
            plan_where = dict(where)
            ans = answer(self.evidence, link, metrics, where, planned)
            # an entry naming several `link at tier` pairs: the first one with evidence
            for lk, tr in (entry.pairs[1:] if entry and not ans.groups else []):
                alt = answer(self.evidence, lk, metrics, plan_where, tr)
                if alt.groups:
                    ans, link, planned = alt, lk, tr
                    row.update(link=link, planned=planned)
                    break
            gs, where = ans.groups, ans.where
            unmatched = ""
            if ans.unmatched:
                unmatched = ("no record at the evidence plan's points ("
                             + ", ".join(f"{k}={'/'.join(fmt(v) for v in vs)}"
                                         for k, vs in ans.unmatched.items())
                             + "); every point shown")
            self.plan_answers[n] = ans
            row["metrics"] = metrics
            if not gs:
                planned_links = {lk for lk, _ in (entry.pairs if entry else [])} | {link}
                unread = unread or self._metrics_unmatched(entry)
                if unread:
                    self._unreadable(row, unread)
                    continue
                elsewhere = self._elsewhere(link, metrics, ans.unmatched or where, planned,
                                            planned_links)
                row["elsewhere"] = elsewhere
                row["status"] = "**No evidence yet**" + (f": {elsewhere}" if elsewhere else "")
                self.not_done.append(f"Question {n} has no evidence yet ({link} link"
                                     + (f", planned at `{planned}`" if planned else "") + ")"
                                     + (f": {elsewhere}" if elsewhere else "") + ".")
                continue
            g = ans.chosen
            assert g is not None
            row["state"] = ans.status
            if planned is None:
                status = f"Answered at `{g.tier}` (no planned tier)"
                answered += 1
            elif rank(g.tier) == rank(planned):
                status = "Answered at the planned tier"
                answered += 1
            elif rank(g.tier) > rank(planned):
                status = f"Answered above the planned tier (`{planned}`)"
                answered += 1
            else:
                status = f"Partly: only below the planned tier `{planned}`"
                partly += 1
                self.not_done.append(f"Question {n} is answered only at `{g.tier}`; the plan "
                                     f"asks for `{planned}`.")
            hang = [r["id"] for r in ans.records if r["id"] in self.hang_failed]
            if hang:  # the answer includes a point whose latest stall run failed
                status += "; **a stall check failed at its latest run:** " + _refs(hang)
            # one answer per scope and workload class at the chosen tier: a cell's numbers
            # and a core's are never one range
            same = ans.same
            parts: list[str] = []
            for x in same:
                sub, _ = self._summary(x, metrics, q, where=where)
                label = (scope_text(x.scope, x.wclass) + _spot_text(x.spot)).strip() \
                    if len(same) > 1 else ""
                parts += [f"**{label}**: {t}" if label else t for t in sub]
            caveat = self.volume_caveat(
                [r for r in ans.records if r["role"] == "candidate"],
                [r for x in same for r in x.latest if r["role"] == "baseline"])
            if caveat:
                parts.append(f"**{caveat}**")
            used = [r["id"] for x in same for r in x.latest]
            suffix = self._failed_mark(used).lstrip("; ")
            if suffix:
                suffix = suffix[0].upper() + suffix[1:]
            if not any(r["role"] == "candidate" for r in ans.records):
                lost = [r for r in self.rows if not r["ok"] and r["id"] not in self.negative
                        and not is_mutation(r) and r["link"] == link
                        and r["tier"] == g.tier and r["role"] == "candidate"]
                if lost:
                    parts.append("no candidate record at this tier is ok: candidate run(s) "
                                 + " ".join(_ref(r["id"]) for r in lost[:4])
                                 + " failed (not shown; cite them in verdict.md or "
                                 "decisions.md to show them as a negative result)")
            prefix = ""
            if where:
                prefix = ("at " + ", ".join(f"{k}={'/'.join(fmt(v) for v in vs)}"
                                            for k, vs in where.items()) + " (evidence plan)")
            if unmatched:
                prefix = (prefix + "; " if prefix else "") + unmatched
            if g.model:
                spot = _spot_text(g.spot) if len(same) == 1 else ""
                prefix = f"model `{g.model}`{spot}" + (f", {prefix}" if prefix else "")
            others = [_group_text(x) for x in gs if x not in same]
            if others:
                suffix = (suffix + ". " if suffix else "") + \
                    f"Also recorded at {', '.join(dict.fromkeys(others))}"
            row.update(status=status, parts=parts, tier=g.tier, estimated=g.estimated,
                       prefix=prefix, suffix=suffix)
        empty_links = [k for k in LINK_INFO if not any(r["link"] == k for r in self.evidence)]
        self.empty_links = empty_links
        if qs:
            def has(n: int) -> str:
                return f"{n} has" if n == 1 else f"{n} have"

            lead = (f"The brief asks {len(qs)} question(s). {has(answered)} evidence at or "
                    f"above the tier the contract planned")
            lead += f", {partly} only below it" if partly else ""
            missing = len(qs) - answered - partly
            lead += f", {has(missing)} none yet." if missing else "."
        else:
            lead = ("The brief states no questions yet (its Questions section is empty or "
                    "still the template), so there is nothing to give a verdict on. The "
                    "evidence by link follows.")
            self.not_done.append("brief.md states no questions; the verdict table is empty.")
        if empty_links:
            lead += (" Links with no evidence yet: " + ", ".join(empty_links) + ".")
        self.verdict_lead = lead
        self.written = self._written_answers(len(qs))

    def volume_caveat(self, cands: list[Row], bases: list[Row]) -> str:
        """Stream harness records of a unit and its baseline at the same point (the same
        params) that move a different volume per input beat: why their ratio is not like
        for like (``harness.stream.records.pairs_caveat``), "" otherwise. A candidate with no
        baseline at its point is no pair."""
        from agentsparse.harness.stream.records import pairs_caveat

        def counts(r: Row) -> dict[str, Any]:
            return {"in_beats": results.value(r, "in_beats"),
                    "out_beats": results.value(r, "out_beats"),
                    "cycles": results.value(r, "cycles")}

        def key(r: Row) -> str:
            return json.dumps(r.get("params", {}), sort_keys=True, default=str)

        at = {key(b): b for b in bases if b.get("harness") == "stream"}
        pairs = [(c, at[key(c)]) for c in cands
                 if c.get("harness") == "stream" and key(c) in at]
        if not pairs:
            return ""
        return pairs_caveat([(counts(c), counts(b)) for c, b in pairs],
                            "/".join(sorted({str(c.get("unit")) for c, _ in pairs})),
                            "/".join(sorted({str(b.get("unit")) for _, b in pairs})))

    def _unreadable(self, row: dict[str, Any], why: str) -> None:
        """Question ``row`` has a plan entry the dossier cannot read against the records:
        shown as unreadable, with ``why``, not as "no evidence yet"."""
        n = row["n"]
        row.update(state="unreadable", reason=why,
                   status=f"**Plan entry unreadable**: {why}")
        self.not_done.append(f"Question {n}'s evidence plan entry cannot be read: {why}. "
                             "Write it as the study-contract skill shows (`- Q"
                             f"{n}: <link> at `<tier>`, metrics `<name>`, ...`).")

    def _metrics_unmatched(self, entry: docs.PlanEntry | None) -> str:
        """Why an entry whose "metrics" clause no record carries is not "no evidence yet"
        when passing records sit at its own ``link at tier`` pairs: the names do not match.
        "" when the entry states no metrics, or nothing has run at its pairs yet (a golden
        model's records are no evidence of a simulation planned at ``sim_rtl``)."""
        if entry is None or not entry.metrics_stated:
            return ""
        pairs = entry.pairs or [(entry.link, entry.tier)]
        recs = [r for r in self.evidence if any(r["link"] == lk and (t is None or
                                                                   r["tier"] == t)
                                                for lk, t in pairs)]
        if not recs:
            return ""
        carried = sorted({m for r in recs for m in r.get("metrics", {})})
        named = ", ".join(f"`{m}`" for m in entry.metrics)
        shown = ", ".join(f"`{m}`" for m in carried[:6]) + (" ..." if len(carried) > 6
                                                            else "")
        at = "; ".join(f"`{lk}` at `{t}`" if t else f"`{lk}`" for lk, t in pairs)
        return (f"no record carries the metrics it names ({named}); {len(recs)} passing "
                f"record(s) at {at} carry {shown}")

    def _elsewhere(self, link: str, metrics: list[str], where: dict[str, list[Any]],
                   planned: str | None, planned_links: set[str] | None = None) -> str:
        """For a question with no record under any link its plan entry names (every
        ``link at tier`` pair, ``planned_links``): the records that carry its metrics under
        another link (at the plan's points when some sit there), so "no evidence yet"
        never hides evidence filed elsewhere. "" when there are none."""
        skip = (planned_links or set()) | {link}
        def carries(r: Row) -> bool:
            return any(results.value(r, m) is not None for m in metrics)

        at = f" at `{planned}`" if planned else ""
        found: list[str] = []
        for other in LINK_INFO:
            if other in skip:
                continue
            recs = [r for r in self.evidence if r["link"] == other and carries(r)]
            if not recs:
                continue
            tiers = ", ".join(f"`{t}`" for t in sorted({r["tier"] for r in recs}, key=rank))
            at_pts = (f", {sum(1 for r in recs if where_ok(r, where))} of them at the "
                      "plan's points" if where else "")
            found.append(f"{len(recs)} record(s) under link `{other}` ({tiers}{at_pts})")
        if not found:
            return ""
        named = ", ".join(f"`{lk}`" for lk in [link, *sorted(skip - {link})])
        at = at if len(skip) == 1 else ""
        return (f"no record under link {named}{at}; " + "; ".join(found)
                + " carry its metrics")

    def questions_section(self, num: int) -> None:
        """The audit's questions: one subsection per question, the full evidence as one
        bullet per metric, scope and variant, each number citing its record."""
        d = self.doc
        d.h(2, f"{num}. Questions in full", "verdict")
        d.p(self.verdict_lead, "lead")
        if self.qrows:
            d.p("Each answer summarises the latest record per design point at the tier "
                "shown; ranges cite the records at their ends. *Author's statement* is the "
                "`## Answer: Q<n>` section the author wrote (verdict.md or decisions.md), "
                "quoted, not generated; the records beside it are.", "small")
        for row in self.qrows:
            n = row["n"]
            d.h(3, f"Q{n}. {row['q']}", f"q{n}")
            meta = [row["status"]]
            if row["link"]:
                meta.append("link " + row["link"] + (" (inferred)" if row["inferred"]
                                                     else ""))
            if row["tier"]:
                meta.append(f"tier `{row['tier']}`, "
                            + ("estimated" if row["estimated"] else "measured"))
            elif row["planned"]:
                meta.append(f"planned `{row['planned']}`")
            d.p(" · ".join(meta))
            if row["prefix"]:
                d.p(f"From the records, {row['prefix']}:")
            elif row["parts"]:
                d.p("From the records:")
            d.ul(row["parts"])
            if row["suffix"]:
                d.p(row["suffix"] + ("" if row["suffix"].endswith(".") else "."), "small")
            if n in self.written:
                d.p(self.written[n])
        cov = []
        for link in LINK_INFO:
            gs = groups(self.ok, link)
            if not gs:
                cov.append([link, "**no evidence yet**", "", "0"])
                continue
            tiers = ", ".join(dict.fromkeys(_group_text(g) for g in gs))
            n = sum(len(g.latest) for g in gs)
            has_base = any(r["role"] == "baseline" for g in gs for r in g.latest)
            cov.append([link, tiers, "yes" if has_base else "no", str(n)])
        d.table(["Link", "Tiers with evidence (best first)", "Baseline records", "Points"],
                cov, caption="**Evidence by link.**")

    def _written_answers(self, n_questions: int) -> dict[int, str]:
        """Question number -> the author's ``## Answer: Q<n>`` text as a table cell, with
        the record ids it cites turned into references. verdict.md wins over decisions.md.
        An answer citing no record of the study is shown with a warning."""
        found: dict[int, tuple[str, str]] = {}
        for doc in (self.verdict_doc, self.decisions):
            if doc.exists:
                for n, text in docs.answers(doc).items():
                    if n in found:
                        if found[n][0] != doc.path.name:
                            self.not_done.append(
                                f"Question {n} is answered in both {found[n][0]} and "
                                f"{doc.path.name}; the verdict shows {found[n][0]}.")
                        continue
                    found[n] = (doc.path.name, text)
        out: dict[int, str] = {}
        for n, (src, text) in sorted(found.items()):
            if not 1 <= n <= n_questions:
                self.not_done.append(f"{src} has `## Answer: Q{n}`, but the brief has no "
                                     f"question {n}.")
                continue
            flat = " ".join(text.split())
            body, cited, problems = self._cite(flat)
            problems += self._number_problems(flat)
            if len(body) > 1500:
                body = body[:1500].rsplit(" ", 1)[0] + f" … (continued in {src})"
            if not body:
                problems.append("the section is empty")
            if not cited:
                problems.append("it cites no record of this study (give a record id or "
                                "its short id)")
                self.not_done.append(f"The author's answer to question {n} ({src}) cites "
                                     "no record, so it is shown with a warning.")
            elif problems:
                self.not_done.append(f"The author's answer to question {n} ({src}): "
                                     + "; ".join(problems) + ".")
            warn = (" **Warning: " + "; ".join(problems) + ".**") if problems else ""
            out[n] = f"*{src}, the author's statement:* {body}{warn}"
            self.written_raw[n] = (src, body, problems)
        return out

    def _number_problems(self, text: str) -> list[str]:
        """A number the author states beside a cited record that is not that record's, or
        not the active record's at its point (:func:`.declared.verdict_numbers`)."""
        everyone = [{"id": i} for i in self.all_ids]
        cites = []
        for m in docs.ID_TOKEN.finditer(text):
            try:
                cites.append((results.resolve(everyone, m.group(1)), m.start()))
            except KeyError:
                continue
        # a superseded record cited as a comparison is still checked against its own
        # numbers (it is history: not against the active record of its point)
        lookup = {**{r["id"]: r for r in self.superseded_rows}, **self.by_id}
        return declared.verdict_numbers(text, cites, lookup, self.ok, self.doc.short,
                                        history=set(self.superseded))

    def _cite(self, text: str) -> tuple[str, list[str], list[str]]:
        """``text`` with every record id (full, or the unique hex suffix the dossier prints)
        replaced by a reference; the ids cited and the problems found (a retracted or
        unknown full id, an ambiguous suffix). Other hex-looking words are left alone."""
        everyone = [{"id": i} for i in self.all_ids]
        cited: list[str] = []
        problems: list[str] = []

        def sub(m: re.Match[str]) -> str:
            token = m.group(1)
            try:
                rid = results.resolve(everyone, token)
            except KeyError as exc:
                if "suffix of" in str(exc) or "T" in token:
                    problems.append(str(exc.args[0]))
                return m.group(0)
            if rid in self.retracted:
                problems.append(f"it cites `{rid}`, which is retracted")
                return m.group(0)
            cited.append(rid)
            return _ref(rid)

        return docs.ID_TOKEN.sub(sub, text), cited, problems

    # .. link tables .......................................................................

    def _pairs(self, rows: list[Row], metric: str, tier: str) -> list[dict[str, Any]]:
        """``results.vs_baseline`` with the dossier's label rule: a candidate without a
        variant label pairs only with a baseline without one (at matching params, as
        ever); a labelled baseline stands for labelled candidates. Unlabelled records are
        shown, under their own group, but never borrow a labelled baseline's ratio."""
        by = {r["id"]: r for r in rows}
        out = []
        for p in results.vs_baseline(rows, metric, tier=tier, revision=self._revision()):
            cand = by.get(p["candidate_id"]) or {}
            base = (by.get(p["baseline_id"]) or {}) if p["baseline_id"] else {}
            if p["baseline_id"] and not cand.get("variant") and base.get("variant"):
                p = {**p, "baseline_id": None, "baseline": None, "ratio": None}
            elif p.get("cross_revision"):
                # the baseline ran on another framework or design revision (results.md, "Points and
                # pairing"): shown, marked, never a plain ratio or part of a span
                p = {**p, "ratio": None}
            out.append(p)
        return out

    def _varying(self, rows: list[Row]) -> list[str]:
        names: list[str] = []
        for r in rows:
            names += [k for k in r.get("params", {}) if k not in names]
        return [k for k in names if len({fmt(r.get("params", {}).get(k)) for r in rows}) > 1]

    def group_table(self, g: Group, *, consumed: bool = False) -> None:
        d = self.doc
        cands = [r for r in g.latest if r["role"] == "candidate"]
        metrics = sorted({m for r in g.latest for m in r.get("metrics", {})},
                         key=lambda m: (m.startswith("assumed_"), m.startswith("in_"),
                                        metric_sort_key(m)))
        # Contract metrics (and a projection's inputs) go in the table; tool-specific extras
        # are named below it, so a wide record does not make an unreadable table.
        main = [m for m in metrics if m in METRIC_ORDER or m.startswith(("in_", "assumed_"))
                or g.link == "projection"]
        extras = [m for m in metrics if m not in main] if main else []
        metrics = main or metrics
        # a band is one column, quoted as nominal (low .. high), never the nominal alone
        banded = {m for m in metrics for r in g.latest if _band_cell(r, m) is not None}
        metrics = [m for m in metrics if not any(m in (f"{b}_low", f"{b}_high")
                                                 for b in banded)]
        pair: dict[tuple[str, str], tuple[Any, float | None, str]] = {}
        latest_ids = {r["id"] for r in cands}
        for m in metrics:
            if m.startswith("assumed_"):
                continue  # stated on both sides alike; pairing them says nothing
            for p in self._pairs(g.all_ok, m, g.tier):
                if p["candidate_id"] in latest_ids and p["baseline_id"]:
                    # _pairs took the ratio of a cross-revision pair out: marked instead
                    pair[(p["candidate_id"], m)] = (p["baseline"], p["ratio"], p["baseline_id"],
                                                    p["ratio"] is None
                                                    and bool(p.get("cross_revision")))
        paired_bases = {v[2] for v in pair.values()}
        shown = cands + [r for r in g.latest if r["role"] == "baseline"
                         and r["id"] not in paired_bases]
        varying = self._varying(shown)
        fixed = []
        for k in dict.fromkeys(k for r in shown for k in r.get("params", {})):
            if k not in varying and all(k in r.get("params", {}) for r in shown):
                fixed.append(f"{k}={fmt(shown[0]['params'][k])}")

        def cell(r: Row, m: str) -> str:
            v = results.value(r, m)
            if v is None:
                return ""
            if m in banded:
                band = _band_cell(r, m)
                if band is not None:
                    return band
            if (r["id"], m) in pair:
                bv, ratio, _, cross = pair[(r["id"], m)]
                if cross:
                    return f"{fmt(v)} / {fmt(bv)} (baseline of another revision)"
                return f"{fmt(v)} / {fmt(bv)} ({fmt_ratio(ratio)})" if ratio is not None \
                    else f"{fmt(v)} / {fmt(bv)}"
            return fmt(v)

        folded, cols = [], []
        for m in metrics:
            cells = {cell(r, m) for r in shown}
            unit = _unit_of(shown, m)
            if len(shown) > 1 and len(cells) == 1 and "" not in cells:
                folded.append(f"{unit_label(m, unit)} {cells.pop()}")
            else:
                cols.append(m)
        multi = {k: len({str(r.get(k, "")) for r in shown}) > 1
                 for k in ("unit", "variant", "workload")}
        kinds = len({results.kind_of(r) for r in shown}) > 1
        has_role = any(r["role"] == "baseline" for r in shown)
        reruns = any(len(g.runs.get(r["id"], [])) > 1 for r in shown)
        power = [r for r in shown if results.conventions.is_power(r)]
        stated = bool(power)
        # variants side by side, then candidate before baseline
        shown.sort(key=lambda r: (r["unit"], r.get("variant", ""), r["role"],
                                  tuple(_sortable(r.get("params", {}).get(k)) for k in varying),
                                  r.get("tools", {}).get("projection_of", ""),
                                  stated_label(r)))
        of_model = any(r.get("tools", {}).get("projection_of") for r in shown)
        labels = g.link == "projection" and len({stated_label(r) for r in shown}) > 1
        # an engine run names what ran: the bitstream and the unit's commit, and whether
        # that unit is this study's design (bridge.engine_run.study_match)
        ran = any((r.get("tools") or {}).get("engine_run") for r in shown)
        header = ([k for k in ("unit", "variant", "workload") if multi[k]]
                  + (["what ran"] if ran else [])
                  + (["kind"] if kinds else [])
                  + (["projection of"] if of_model else [])
                  + (["stated inputs"] if labels else [])
                  + (["role"] if has_role else [])
                  + (["activity"] if stated else []) + varying
                  + [unit_label(m, _unit_of(shown, m)) for m in cols]
                  + (["runs"] if reruns else []) + (["consumed"] if consumed else [])
                  + ["record"])
        body = []
        for r in shown:
            row = [str(r.get(k, "") or ("(no label)" if k == "variant" else ""))
                   for k in ("unit", "variant", "workload") if multi[k]]
            row += [_ran_cell(r)] if ran else []
            row += [results.kind_of(r).replace("_", " ")] if kinds else []
            row += [f"`{r.get('tools', {}).get('projection_of', '')}`"] if of_model else []
            row += [stated_label(r) or "(none)"] if labels else []
            row += [r["role"]] if has_role else []
            if stated:
                row.append(activity_text(r) if results.conventions.is_power(r) else "")
            row += [_param_cell(r, k) for k in varying]
            row += [cell(r, m) for m in cols]
            if reruns:
                runs = g.runs.get(r["id"], [r])
                differ = same_values(runs)
                agree = "same values" if not differ else "differ: " + ", ".join(differ)
                row.append(str(len(runs)) if len(runs) == 1 else f"{len(runs)} ({agree})")
            if consumed:
                row.append(_refs(cited_ids(r), limit=4))
            ids = [r["id"]] + sorted({pair[(r["id"], m)][2] for m in cols + metrics
                                      if (r["id"], m) in pair})
            self.shown.update(ids)
            row.append(" / ".join(_ref(i) + (" **FAILED**" if i in self.negative
                                             or i in self.hang_failed else "")
                                  for i in ids))
            body.append(row)
        name = TIER_NAMES.get(g.tier, g.tier)
        where = scope_text(g.scope, g.wclass)
        caption = (f"**{name}** · tier `{g.tier}` · "
                   + ("**estimated**" if g.estimated else "measured")
                   + (f" · {where}" if where else "")
                   + f" · {len(shown)} point(s)")
        summary = self._collapse(shown, cols, varying, cell, multi, has_role)
        if summary is None:
            d.table(header, body, caption=caption)
        else:
            s_head, s_rows = summary
            d.table(s_head, s_rows, caption=caption + " · one row per module, variant and "
                    "role, the range over its points")
            full = Table(header, body)
            d.blocks.append(Details(f"All {len(body)} points of this table, one row each",
                                    [full]))
        extra = []
        if fixed:
            extra.append("Fixed parameters: " + ", ".join(fixed) + ".")
        if stated:
            extra.append("Power: *activity* is where the switching activity came from and "
                         "how much of the netlist it annotated; gate-level simulation is "
                         "the number to quote when several exist at a point.")
        if ran:
            extra.append("*what ran*: the engine run's bitstream (or backend) and the commit "
                         "of the unit study it ran; **other revision** marks a unit whose "
                         "files differ from this study's design (the first difference "
                         "named): a run of that revision, not evidence for the current one.")
        if any(r["id"] in self.negative for r in shown):
            extra.append("**FAILED** marks a run whose `ok` is false that the author cites "
                         "as a negative result (verdict.md or decisions.md).")
        if any(r["id"] in self.hang_failed for r in shown):
            extra.append("**FAILED** marks a stall check whose latest run at its point "
                         "failed (a deadlock, a timeout or a mismatch): it answers for the "
                         "point, cited or not, and an earlier pass there is not shown.")
        if banded:
            extra.append("A banded value reads *nominal (low .. high)*; a ratio band that "
                         "contains 1 reads INCONCLUSIVE and has no usable nominal.")
        if folded:
            extra.append("Same at every point: " + "; ".join(folded) + ".")
        if extras:
            extra.append("Also recorded at these points (see the records): "
                         + ", ".join(f"`{m}`" for m in extras) + ".")
        if pair:
            extra.append("A cell with a baseline reads *candidate / baseline (candidate ÷ "
                         "baseline)*; the record column cites both.")
        if reruns:
            extra.append("*runs*: records of the same point in this group; the table shows "
                         "the latest.")
        notes = sorted({study_note(r.get("note", "")) for r in shown if r.get("note")})
        if notes:
            extra.append("Recorded notes: " + " | ".join(
                (n if len(n) <= 600 else n[:600] + "…") for n in notes))
        for e in extra:
            d.p(e, "small")

    COLLAPSE_ROWS = 8  # a table longer than this is summarised, the full one collapsed

    def _collapse(self, shown: list[Row], cols: list[str], varying: list[str],
                  cell: Any, multi: dict[str, bool], has_role: bool
                  ) -> tuple[list[str], list[list[str]]] | None:
        """One row per (module, variant, role, workload): how many points, the range of
        each varying parameter and of each metric (cited at its ends), when the table has
        more than :attr:`COLLAPSE_ROWS` rows and some of them repeat a module."""
        keys = [k for k in ("unit", "variant", "workload") if multi[k]] + (
            ["role"] if has_role else [])
        by: dict[tuple, list[Row]] = {}
        for r in shown:
            by.setdefault(tuple(str(r.get(k, "")) for k in keys), []).append(r)
        if len(shown) <= self.COLLAPSE_ROWS or len(by) == len(shown):
            return None
        head = keys + ["points"] + varying + [unit_label(m, _unit_of(shown, m))
                                             for m in cols] + ["records"]
        rows = []
        for key, recs in by.items():
            row = [v or ("(no label)" if k == "variant" else "")
                   for k, v in zip(keys, key, strict=True)]
            row.append(str(len(recs)))
            for k in varying:
                vals = _values(recs, k)
                row.append("" if not vals else fmt(vals[0]) if len(vals) == 1
                           else f"{fmt(vals[0])}–{fmt(vals[-1])}" if len(vals) > 2
                           else f"{fmt(vals[0])}, {fmt(vals[1])}")
            ends: list[str] = []
            for m in cols:
                have = [r for r in recs if results.value(r, m) is not None]
                vals = [results.value(r, m) for r in have]
                if not have:
                    row.append("")
                    continue
                if all(isinstance(v, bool) for v in vals):
                    k = sum(1 for v in vals if v)
                    row.append(("yes" if len(vals) == 1 else f"yes at all {len(vals)}")
                               if k == len(vals) else f"yes at {k} of {len(vals)}")
                    continue
                nums = [(v, r) for v, r in zip(vals, have, strict=True)
                        if isinstance(v, int | float)]
                if not nums:
                    row.append(cell(have[0], m))
                    continue
                lo = min(nums, key=lambda x: x[0])
                hi = max(nums, key=lambda x: x[0])
                if fmt(lo[0]) == fmt(hi[0]):
                    row.append(cell(lo[1], m) if len(have) == 1 else
                               f"{fmt(lo[0])} at all {len(have)}")
                else:
                    row.append(f"{fmt(lo[0])} – {fmt(hi[0])}")
                    ends += [lo[1]["id"], hi[1]["id"]]
            if not ends:
                ends = [recs[0]["id"], recs[-1]["id"]]
            self.shown.update(r["id"] for r in recs)
            row.append(_refs(list(dict.fromkeys(ends)), limit=2))
            rows.append(row)
        return head, rows

    def mutation_table(self) -> None:
        """Mutation testing: evidence about the testbench. One row per point and mutated
        module (``asp mutate --module M`` records, or a run over every module), and one row
        per record whose module was not recorded. A row's survivors are those of every
        record of it that is not stale (a later, smaller sample does not erase an earlier
        one's survivors; one leaves only when a later record's mutants.json shows that same
        mutant killed or equivalent); its counts and sample are its latest record's. A
        survivor's state (justified, open) is read only from decisions.md's survivor lines
        (``survivor <file>:<line>: justified|open``), never from prose. Below the table, the
        study's line over every row, and the modules no record mutated.

        2026-11-27: before, every record shared one point (the latest per-module run stood
        for the study); then the latest record of a module stood for it (a smaller later
        run erased survivors), records with no module shared one row, and "justified" was
        any citing entry's match of "justif" (``not justified`` included)."""
        from .evidence import UNKNOWN_MODULE, mutated_label, survivor_states

        done = [r for r in self.mutations if r["ok"]]
        if not done:
            return
        from .evidence import mutation_rows

        d = self.doc
        varying = [k for k in self._varying(self.rows) if k != MUTATED]
        entries = docs.decisions(self.decisions) if self.decisions.exists else []
        prepared = mutation_rows(done, self._checker(), self.root)
        states = survivor_states(self.decisions.path.read_text(errors="replace")
                                 if self.decisions.exists else "",
                                 [x for p in prepared for x in p[3]], self.root)
        rows, summary = [], []
        for module, recs, fresh, survivors, sources in prepared:
            r = recs[-1]
            self.shown.update([r["id"], *sources])
            v = {m: results.value(r, m) for m in ("mutants_killed", "mutants_survived",
                                                   "mutants_equivalent", "mutants_invalid",
                                                   "mutation_score")}
            verdict = self._mutation_verdict(r, survivors, states, entries, fresh, recs)
            summary.append((module, survivors, bool(fresh), r))
            point = " ".join(f"{k}={fmt(r['params'][k])}" for k in varying
                             if k in r.get("params", {})
                             and r["params"][k] != _mode(self.rows, k))
            stale_n = len(recs) - len(fresh)
            runs = str(len(recs)) + (f" ({stale_n} stale)" if stale_n else "")
            sample = mutation_sample(r)
            ids = list(dict.fromkeys([r["id"], *sources]))
            rows.append([mutated_label(module), point or "base", runs,
                         f"{sample[0]} of {sample[1]}" if sample else "",
                         fmt(v["mutants_killed"]), fmt(v["mutants_survived"]),
                         fmt(v["mutants_equivalent"]), fmt(v["mutants_invalid"]),
                         fmt(v["mutation_score"]), str(len(survivors)), verdict,
                         _refs(ids, limit=3)])
        modules = [m for m, *_ in summary if m != UNKNOWN_MODULE]
        d.table(["mutated", "point", "runs", "sampled (latest)", "killed", "survived",
                 "equivalent", "invalid", "score", "survivors (all fresh runs)",
                 "testbench verdict",
                 "records"], rows,
                caption="**Mutation testing of the testbench** (`asp mutate`) · tier `sim_rtl`"
                f" · {len(modules)} module run(s)"
                + (f", {len(rows) - len(modules)} record(s) whose module was not recorded"
                   if len(rows) > len(modules) else ""))
        d.p(self._mutation_summary(summary, states, done), "small")
        d.p("A surviving mutant is a change to the RTL that no testbench notices: evidence "
            "about the testbench, not a failed run of the design. Score = killed ÷ (killed + "
            "survived), of the latest run. A survivor's state is decisions.md's line `survivor "
            "<file>:<line>: justified` (harmless, the reason after it) or `: open` (a bench "
            "gap); without one it is \"state not recorded\".", "small")

    def _survivors(self, fresh: list[Row]) -> tuple[list[str], list[str]]:
        """The survivors of a row's fresh records (``evidence.fresh_survivors``)."""
        from .evidence import fresh_survivors

        return fresh_survivors(self.root, fresh)

    @staticmethod
    def _mutation_verdict(r: Row, survivors: list[str], states: dict[str, str],
                          entries: list[Any], fresh: list[Row], recs: list[Row]) -> str:
        """A row's verdict: no survivor in its fresh runs, or its survivors by state as
        decisions.md's survivor lines record it (never a match in prose); whether
        decisions.md discusses the records is said, not read as a state."""

        if not fresh:
            return (f"all {len(recs)} run(s) stale: re-run asp mutate on this module "
                    "(the testbench verdict is not known for the design as it is)")
        if not survivors:
            if not results.value(r, "mutants_total"):
                return "no valid mutant (every one invalid): nothing about the testbench"
            return "every mutant killed or proved equivalent (in the fresh runs)"
        counts = {"justified": 0, "open": 0, "": 0}
        for s in survivors:
            counts[states.get(s, "")] += 1
        parts = [f"{counts['justified']} justified" if counts["justified"] else "",
                 f"{counts['open']} open" if counts["open"] else "",
                 f"{counts['']} state not recorded" if counts[""] else ""]
        text = f"{len(survivors)} survivor(s): " + ", ".join(x for x in parts if x)
        if counts[""]:
            ids = {x["id"] for x in fresh}
            citing = [e for e in entries
                      if any(i in f"{e.title} {e.body}" or i.rsplit("-", 1)[-1] in
                             f"{e.title} {e.body}" for i in ids)]
            text += (f"; discussed in decisions.md ({citing[-1].date}: {citing[-1].title})"
                     if citing else "; not discussed in decisions.md")
        return text

    def _mutation_summary(self, summary: list[tuple[str, list[str], bool, Row]],
                          states: dict[str, str], done: list[Row]) -> str:
        """The study's line over every row: survivors by module with their states, "every
        mutant killed or proved equivalent" only when no fresh record of any row has a
        survivor and no row is stale only, and the study's modules no record mutated (a run
        over every module covers the files its note names, else it does not say)."""
        from .evidence import (
            UNKNOWN_MODULE,
            mutated_files,
            mutated_label,
            mutated_module,
        )

        n_mod = sum(1 for m, *_ in summary if m != UNKNOWN_MODULE)
        n_unknown = len(summary) - n_mod
        head = (f"Over every fresh mutation record of {n_mod} module run(s)"
                + (f" and {n_unknown} record(s) whose module was not recorded"
                   if n_unknown else "") + ": ")
        with_surv, stale_only, stale_unknown = [], [], 0
        for m, surv, has_fresh, r in summary:
            if not has_fresh:
                if m == UNKNOWN_MODULE:
                    stale_unknown += 1
                else:
                    stale_only.append(mutated_label(m))
            elif surv:
                st = [states.get(s, "") for s in surv]
                bits = [f"{st.count(k)} {w}" for k, w in (("justified", "justified"),
                                                          ("open", "open"),
                                                          ("", "state not recorded"))
                        if st.count(k)]
                label = mutated_label(m) + (f" ({r['id'].rsplit('-', 1)[-1]})"
                                            if m == UNKNOWN_MODULE else "")
                with_surv.append(f"{label} {len(surv)} ({', '.join(bits)})")
        total = sum(len(s) for _, s, f, _ in summary if f)
        if with_surv:
            text = head + f"{total} survivor(s): " + ", ".join(with_surv) + "."
        elif not stale_only and not stale_unknown:
            text = head + "every mutant killed or proved equivalent."
        else:
            text = head + "no survivor in the fresh runs."
        if stale_only:
            text += (f" Only stale records for {len(stale_only)} module(s): "
                     + ", ".join(stale_only) + " (re-run them).")
        if stale_unknown:
            text += (f" {stale_unknown} record(s) whose module was not recorded are stale "
                     "(their survivors, if any, are not counted).")
        covered = {m for m, *_ in summary if m not in (ALL_MODULES, UNKNOWN_MODULE)}
        untold = False
        for r in done:
            if mutated_module(r) == ALL_MODULES:
                files = mutated_files(r)
                if files is None:
                    untold = True
                else:
                    covered |= {f.rsplit("/", 1)[-1].rsplit(".", 1)[0] for f in files}
        missing = [m for m in sorted(m for m in self.modules if m) if m not in covered]
        if missing:
            text += (f" No mutation record for {len(missing)} module(s): "
                     + ", ".join(f"`{m}`" for m in missing)
                     + (" (a run over every module does not say which modules it sampled)"
                        if untold else "") + ".")
        return text

    def _empty(self, link: str) -> None:
        info = LINK_INFO[link]
        self.doc.p(f"**No evidence yet.** Produced by {info.produced_by}.", "empty")
        self.not_done.append(f"{info.title}: no evidence yet (produced by {info.produced_by}).")

    def link_section(self, num: int, link: str, sub: tuple[str, ...] = ()) -> None:
        d = self.doc
        if sub:
            d.h(2, f"{num}. Function", link)
            for k, s in enumerate(sub, 1):
                info = LINK_INFO[s]
                d.h(3, f"{num}.{k} {info.title.split(': ', 1)[-1].capitalize()}")
                d.p(info.question)
                self._link_body(s)
                if s == "function":
                    self.mutation_table()
            return
        info = LINK_INFO[link]
        d.h(2, f"{num}. {info.title}", link)
        d.p(info.question)
        if link == "behaviour":
            h = self.st.harness
            d.p(f"Harness `{h.get('name', 'none')}`, baseline unit `{h.get('baseline', 'none')}` "
                "(study.toml).", "small")
        self._link_body(link)

    def _link_body(self, link: str) -> None:
        gs = groups(self.shown_rows, link)
        if not gs:
            self._empty(link)
            return
        for g in gs:
            self.group_table(g)
            if link == "behaviour":  # under the table that pairs them, when it applies
                caveat = self.volume_caveat([r for r in g.latest if r["role"] == "candidate"],
                                            [r for r in g.latest if r["role"] == "baseline"])
                if caveat:
                    self.doc.p(f"**{caveat}**", "small")
        if link in ("behaviour",) and not any(r["role"] == "baseline"
                                               for g in gs for r in g.latest):
            self.doc.p("No baseline records: these numbers stand alone, without the "
                       "reference unit run on the same job.", "empty")
            self.not_done.append("Behaviour has no baseline records to compare against.")

    # .. card runs of other designs .......................................................

    def foreign_section(self) -> None:
        """Card runs of other designs (``asp xclbin run`` in this study, ``harness =
        foreign``): one row per record with what ran (contract bridge.md, "What ran on the
        card"). Shown only when there are any; never in another table."""
        if not self.foreign:
            return
        from .brief import card_ran_text

        d = self.doc
        d.h(2, "Card runs of other designs", "foreign")
        d.p("Kernels of an xclbin that is not this study's design, run on the card with "
            "`asp xclbin run` (records with `harness = foreign`). They are not evidence for "
            "the study's design and take part in no other table, answer or check. "
            "*Identity*: what ran, read from the xclbin when the run was recorded "
            "(sha256, UUID, kernel clock achieved / requested, the card's interface UUID "
            "the load was checked against); UNVERIFIED says why it does not establish "
            "what ran. *kernel_us* is one call's host-timed span, not a throughput "
            "claim.", "small")
        rows, ids = [], []
        for r in sorted(self.foreign, key=when):
            t, m = r.get("tools") or {}, r.get("metrics") or {}
            eq, chk = results.value(r, "outputs_equal"), results.value(r, "outputs_checked")
            outputs = f"{fmt(eq)} of {fmt(chk)} equal" if chk is not None else "not checked"
            rows.append([
                _ref(r["id"]), "ok" if r.get("ok") else "**FAILED**", f"`{r['unit']}`",
                r.get("workload") or "", card_ran_text(t),
                outputs, fmt(results.value(r, "kernel_us")) if "kernel_us" in m else "",
                str(t.get("job") or "")])
            ids.append(r["id"])
        d.table(["record", "ok", "kernel", "workload", "what ran", "outputs", "kernel_us",
                 "job"], rows, row_ids=ids)
        self.shown.update(ids)

    # .. sequencer program runs ...........................................................

    def program_section(self) -> None:
        """Sequencer program runs (``asp seq record``, ``bridge.program_run``): one row per
        run with what ran (contract results.md, "Program runs"). Shown only when there are
        any; never in another table."""
        if not self.programs:
            return
        from .brief import card_ran_text

        d = self.doc
        d.h(2, "Sequencer program runs", "programs")
        d.p("Programs of calls run by the on-card call sequencer, each run one record "
            "(`asp seq record`). They are evidence about the call path (the calls, what the "
            "sequencer adds between them, the per-call configuration hashes, the outputs "
            "of the whole program), not a design point: they take part in no other table, "
            "answer or check. *Gap*: cycles from a call seen done to the next START "
            "answered, median (min-max), from the sequencer's trace; *cycles*: START to the "
            "halt; *hashes*: the trace's per-call configuration hashes against the golden "
            "walk (and the host-driven run's); *wall_us* is the host's view of the whole "
            "program, not a speed claim.", "small")
        rows, ids = [], []
        for r in sorted(self.programs, key=when):
            t = r.get("tools") or {}

            def v(k: str, r: dict = r) -> Any:
                return results.value(r, k)

            eq, chk = v("outputs_equal"), v("outputs_checked")
            outputs = f"{fmt(eq)} of {fmt(chk)} equal" if chk is not None else "not checked"
            hashes = {True: "equal", False: "**DIFFER**", None: "not compared"}[
                v("hashes_equal")]
            if v("hashes_equal_host") is not None:
                hashes += ", host " + ("equal" if v("hashes_equal_host") else "**DIFFER**")
            gap = (f"{fmt(v('gap_cycles_median'))} ({fmt(v('gap_cycles_min'))}-"
                   f"{fmt(v('gap_cycles_max'))})" if v("gap_cycles_median") is not None
                   else "")
            ran = card_ran_text(t) if t.get("backend") == "card" else (
                f"{t.get('backend')}" + (f", memory {t['memory']}" if t.get("memory") else ""))
            rows.append([
                _ref(r["id"]), "ok" if r.get("ok") else "**FAILED**", r["tier"],
                f"`{r['unit']}`", r.get("workload") or "",
                f"`{str(t.get('program_sha256', ''))[:12]}`",
                f"{fmt(v('calls'))} of {fmt(v('calls_planned'))}", str(t.get("halt", "")),
                outputs, hashes, fmt(v("program_cycles")), gap,
                fmt(v("wall_us")), ran])
            ids.append(r["id"])
        d.table(["record", "ok", "tier", "unit", "workload", "program", "calls", "halt",
                 "outputs", "hashes", "cycles", "gap", "wall_us", "what ran"], rows,
                row_ids=ids)
        self.shown.update(ids)

    # .. scenario runs ......................................................................

    def scenario_section(self) -> None:
        """Scenario runs (``bridge.scenario``): one row per run of an ordered sequence of
        calls over shared images (contract results.md, "Scenario runs"); the same scenario
        host-driven and as a sequencer program share its digest. Shown only when there are
        any; never in another table."""
        if not getattr(self, "scenarios", None):
            return
        d = self.doc
        d.h(2, "Scenario runs", "scenarios")
        d.p("Ordered calls of the kernel's units over shared resident images (a writer and a "
            "reader of one image), each call's output and the images judged against the "
            "references, the images at the end too. One record per run; *scenario* is the "
            "digest of the initial images and the calls in order, the same for a run made "
            "by the host call by call (*host*) and for the same calls as one sequencer "
            "program (*seq*); cycles per unit are each call's (the *cycle source* says how "
            "they were counted). A *control* row is a negative control: *caught* means a "
            "judgment failed where it had to. They take part in no other table, answer or "
            "check.", "small")
        rows, ids = [], []
        for r in sorted(self.scenarios, key=when):
            t = r.get("tools") or {}

            def v(k: str, r: dict = r) -> Any:
                return results.value(r, k)

            units = str(r.get("unit") or "").split("+")
            cyc = "; ".join(f"`{u}` {fmt(v(f'cycles_{u}_mean'))}" for u in units
                            if v(f"cycles_{u}_mean") is not None)
            judged = (f"{fmt(v('calls_equal'))} of {fmt(v('calls_judged'))}; images "
                      f"{fmt(v('images_equal'))} of {fmt(v('image_checks'))}")
            end = {True: "equal", False: "**DIFFERS**", None: ""}[v("end_bit_exact")]
            studies = ", ".join(f"{k.split(':', 1)[1]} `{val}`" for k, val in sorted(t.items())
                                if k.startswith("study_commit:"))
            ctl = (("caught" if v("control_caught") else "**NOT caught**") + f": {t['control']}"
                   if t.get("control") else "")
            ok = "ok" if r.get("ok") else "**FAILED**"
            rows.append([_ref(r["id"]), ok, f"{r['tier']} ({t.get('backend', '')})",
                         t.get("mode", ""), r.get("workload") or "",
                         f"`{str(t.get('scenario_sha256', ''))[:12]}`", judged, end, cyc,
                         fmt(v("cycles_per_step_mean")), ctl, studies])
            ids.append(r["id"])
        d.table(["record", "ok", "tier", "mode", "workload", "scenario", "outputs equal",
                 "end images", "cycles per call (mean)", "cycles per step", "control",
                 "studies"], rows, row_ids=ids)
        self.shown.update(ids)

    # .. system checks .......................................................................

    def system_check_section(self) -> None:
        """System checks (``asp bridge system check``, ``bridge.system.record``): one row per
        run of the kernel judged against its emulator (docs/system-check.md, "Proposal for
        the results contract", not adopted). Shown only when there are any; never in
        another table."""
        if not getattr(self, "system_checks", None):
            return
        d = self.doc
        d.h(2, "System checks", "system-checks")
        d.p("Runs of the whole kernel judged step by step against its emulator "
            "(`asp bridge system check`): per step and layer a block is *exact*, *clean* "
            "(within its arithmetic class's rule), *tie* (explained by codes off by one at "
            "a rounding boundary) or *failed*; *controls* are faults planted in the "
            "emulator that the check must catch (a pass that did not catch them all reads "
            "SENSITIVITY NOT SHOWN); a check of a *subset* of the run's steps is not a "
            "full check; *pair* rows compare two runs byte for byte. They take part in no "
            "other table, answer or check.", "small")
        rows, ids = [], []
        for r in sorted(self.system_checks, key=when):
            t = r.get("tools") or {}

            def v(k: str, r: dict = r) -> Any:
                return results.value(r, k)

            ok = "ok" if r.get("ok") else "**FAILED**"
            # the soft verdicts as the record carries them (bridge.system.record), never
            # searched for in the note, whose leads repeat names
            soft = {name for name, _, _ in soft_verdicts(r)}
            if _V.SENSITIVITY in soft:
                ok = "ok, **sensitivity not shown**"
            if _V.LOOSE in soft:
                ok = "ok, **declarations loose**"
            if _V.SUBSET in soft:
                ok = "ok on a **subset** only"
            ok += "".join(f", **{q.lower()}**" for q in (*SOFT_LEADS, _V.GAPS) if q in soft)
            if t.get("rung") == "4b":
                blocks = (f"pair: {fmt(v('probes_equal'))} of {fmt(v('probes_compared'))} "
                          "equal")
                ties = ctl = div = ""
            else:
                blocks = (f"{fmt(v('blocks_exact'))} / {fmt(v('blocks_clean'))} / "
                          f"{fmt(v('blocks_tie'))} / {fmt(v('blocks_failed'))}")
                ties = f"{fmt(v('ties'))} (budget {fmt(v('ties_expected_max'))})"
                ctl = f"{fmt(v('controls_caught'))} of {fmt(v('controls'))}"
                div = ("none" if not v("divergences") else
                       f"step {fmt(v('first_divergence_step'))}, " + (
                           "explained" if v("divergences_explained") else "**unexplained**"))
            rows.append([_ref(r["id"]), ok, f"{r['tier']} ({t.get('executor', '')})",
                         r.get("workload") or "",
                         (f"{fmt(v('steps_checked'))} of {fmt(v('steps_total'))}"
                          if v("steps_total") is not None else fmt(v("steps_checked"))),
                         blocks, ties,
                         fmt(v("block_err_max")), ctl, div,
                         f"`{str(t.get('manifest_sha256', ''))[:12]}`"])
            ids.append(r["id"])
        d.table(["record", "ok", "tier", "run", "steps", "blocks exact / clean / tie / "
                 "failed", "ties", "block error max", "controls caught", "divergence",
                 "manifest"], rows, row_ids=ids)
        self.shown.update(ids)

    # .. projection ........................................................................

    def projection_section(self, num: int) -> None:
        d = self.doc
        info = LINK_INFO["projection"]
        d.h(2, f"{num}. {info.title}", "projection")
        d.p(info.question + " Every number in this section is an estimate.")
        spot = self.brief.section("landing spot")
        if spot and not docs.is_template(spot):
            d.p(f"Landing spot (brief.md): {docs.first_paragraph(spot)}", "small")
        gs = groups(self.ok, "projection")
        if not gs:
            self._empty("projection")
            return
        for g in gs:
            try:
                model = proj_registry.get(g.model)
            except KeyError:
                model = None
            spot = landing.for_record(g.latest[0]) if g.spot else None
            d.h(3, f"Model `{g.model or 'unnamed'}`"
                + (f" at landing spot `{g.spot}`" if g.spot else ""))
            if model is None:
                d.p("This model is not registered in this package version; its assumptions "
                    "cannot be printed.", "empty")
            else:
                d.p(model.summary[0].upper() + model.summary[1:] + ".")
                if not g.spot:
                    d.p("Assumptions (stated by the model):")
                    d.ul(list(model.assumptions))
            if g.spot:
                self.spot_block(g, spot)
            self.group_table(g, consumed=True)
            if spot is not None:
                self.checklist(spot)
            d.p("`in_*` columns are measured coefficients the projection consumed (from the "
                "records under *consumed*); `assumed_*` values were stated, not measured.",
                "small")
            checks = model.checks if model else ()
            rows = []
            for m in checks:
                for tier in sorted({r["tier"] for r in self.ok if r["tier"] != "projection"
                                    and not r["estimated"]
                                    and results.value(r, m) is not None}, key=rank):
                    for c in compare_tiers(self.ok, m, tier, model=g.model):
                        rows.append([m, " ".join(f"{k}={fmt(v)}" for k, v in
                                                 c["params"].items()), f"`{tier}`",
                                     fmt(c["predicted"]), fmt(c["measured"]),
                                     "" if c["gap"] is None else f"{c['gap'] * 100:+.1f} %",
                                     f"{_ref(c['predicted_id'])} / {_ref(c['measured_id'])}"])
            if rows:
                d.table(["metric", "point", "measured at", "projected", "measured", "gap",
                         "records"], rows, caption="**Projection checked against "
                        "measurement** at the same design points (gap = projected ÷ measured "
                        "− 1).")
            elif checks:
                d.p("No measurement at the same design points to check this projection "
                    "against.", "small")
            else:
                d.p("This model projects to a place the harness does not measure, so it has "
                    "no measured counterpart to check against.", "small")

    def spot_block(self, g: Group, spot: landing.Spot | None) -> None:
        """What a reader must know before reading a projection at a landing spot: that it
        is provisional (unless the spot is the measured reference), how its bands read,
        and the spot's own assumptions (``landing.assumptions``), in place of the model's,
        which describe the harness profile."""
        d = self.doc
        if spot is None:
            d.p(f"**PROVISIONAL.** Landing spot `{g.spot}` is not known to this package "
                "version, so its assumptions and harness differences cannot be printed; "
                "read every number below as provisional.", "empty")
            self.not_done.append(f"Projections at landing spot `{g.spot}`: the spot is not "
                                 "known to this package version.")
            return
        inconclusive = [r for r in g.latest if any(
            (b := landing.band(r, m)) is not None and b.verdict == "inconclusive"
            for m in landing.RATIO_METRICS)]
        if spot.provisional:
            d.p(f"**PROVISIONAL.** `{spot.name}` is a provisional landing spot: its "
                "coefficients are stated from documents and ranges, not measured by this "
                "study. Every number below is quoted as its band (nominal, low .. high); a "
                "speedup band that contains 1 is INCONCLUSIVE and its nominal is not an "
                "answer. The harness differences to state beside these numbers follow the "
                "table.", "empty")
        else:
            d.p(f"`{spot.name}` is the measured reference spot; its coefficients carry no "
                "range, so the band is the point.", "small")
        if inconclusive:
            d.p(f"{len(inconclusive)} point(s) here are **inconclusive** at this spot: "
                + ", ".join(_ref(r["id"]) for r in inconclusive) + ".", "empty")
        d.p("Assumptions (stated by the landing spot, in place of the model's harness "
            "profile):")
        d.ul(landing.assumptions(spot))

    def checklist(self, spot: landing.Spot) -> None:
        """The spot's harness-difference checklist (``landing.checklist_markdown``) as a
        table beside its projection."""
        lines = landing.checklist_markdown(spot).splitlines()
        lead = lines[0] if lines else ""
        table = [ln for ln in lines if ln.startswith("|")]
        if len(table) < 2:
            return

        def cells_of(line: str) -> list[str]:
            parts = re.split(r"(?<!\\)\|", line.strip())[1:-1]
            return [x.strip().replace("\\|", "|") for x in parts]

        header, rows = cells_of(table[0]), [cells_of(x) for x in table[2:]]
        self.doc.table(header, rows, caption=f"**{lead.rstrip(':')}**")

    # .. tier fidelity .....................................................................

    def fidelity_section(self, num: int) -> None:
        d = self.doc
        d.h(2, f"{num}. Tier fidelity in this study", "fidelity")
        d.p("How far a cheaper tier was from a better one for the same design point, in this "
            "study, both records of one revision of the design (a record of an earlier "
            "revision pairs only with one of the same design under hw/). A ratio under ×1 "
            "means the cheaper tier under-predicts. Platform-wide "
            "history across studies: `asp results fidelity --across DIR`.")
        tiers = sorted({r["tier"] for r in self.ok if r["tier"] != "projection"}, key=rank)
        rows = []
        # two records pair only when they measured one revision of the design: a
        # simulation of the current RTL over a card run of an earlier bitstream is no
        # fidelity (dossier.staleness.revisions)
        rev = staleness.revisions(self._checker()) if _is_repo_root(self.root) else None
        apart: dict[tuple[str, str, str], list[Row]] = {}
        for m in FIDELITY_METRICS:
            for i, lo in enumerate(tiers):
                for hi in tiers[i + 1:]:
                    # one row per scope, workload class and memory preset: a ratio
                    # against one memory model is not pooled with another's
                    by_scope: dict[tuple[str, str, str], list[Row]] = {}
                    left: list[Row] = []  # the points left unpaired for their revisions
                    got = results.fidelity(self.ok, m, lo, hi, revision=rev, apart=left)
                    if left:
                        apart[(m, lo, hi)] = left
                    for p in got:
                        key = (scope_of(p), workload_class(p), _memory_of(p))
                        by_scope.setdefault(key, []).append(p)
                    for key in sorted(by_scope,
                                      key=lambda k: (scope_sort_key(k[0], k[1]), k[2])):
                        pairs = by_scope[key]
                        s = results.fidelity_summary(pairs)
                        ids = [x for p in pairs for x in (p["low_id"], p["high_id"])]
                        if s["n"]:
                            spread = _span(s["min"], s["max"])
                            geo = fmt_ratio(s["geomean"])
                        else:
                            spread, geo = "", "undefined (a value is 0 or not a number)"
                        unusable = f" ({s['n_unusable']} undefined)" if s["n_unusable"] else ""
                        mem = f"`{key[2]}`" if key[2] else ""
                        rows.append([m, key[0], key[1], mem, f"`{lo}`", f"`{hi}`",
                                     f"{len(pairs)}{unusable}", geo, spread,
                                     _refs(ids, limit=4)])
        if rows:
            # scope, workload and memory columns only when some pair has them
            keep = [i for i in (1, 2, 3) if any(r[i] for r in rows)]
            head = ["metric", "scope", "workload", "memory", "cheaper tier", "better tier",
                    "points", "cheaper ÷ better (geomean)", "range", "records"]
            drop = {1, 2, 3} - set(keep)
            d.table([h for i, h in enumerate(head) if i not in drop],
                    [[c for i, c in enumerate(r) if i not in drop] for r in rows],
                    caption="Pairs of one scope, workload class and memory preset are "
                    "summarised together; a cell and a core, or two memory models, are "
                    "never one ratio." if keep else "")
        else:
            d.p("**No evidence yet**: no design point has the same metric at two tiers.",
                "empty")
        if apart:
            n = len({_fid_point(p) for ps in apart.values() for p in ps})
            ex = next(iter(apart.values()))[0]
            d.p(f"{n} design point(s) measured at two tiers are not paired: the two "
                "records measured different revisions of the design ("
                + "; ".join(f"`{m}` `{lo}` ÷ `{hi}`: {len(ps)}"
                            for (m, lo, hi), ps in list(apart.items())[:6])
                + (" …" if len(apart) > 6 else "") + f"; for example "
                f"{_ref(ex['low_id'])} ÷ {_ref(ex['high_id'])}).", "small")

    # .. walkthrough .......................................................................

    def walkthrough_section(self, num: int) -> None:
        d = self.doc
        d.h(2, f"{num}. Hardware walkthrough index", "walkthrough")
        d.p("One row per hardware module (or HLS stage), from the header each source file "
            "carries, with the golden function it mirrors and its section in "
            "`walkthrough.md`.")
        try:
            from agentsparse import lint
            heads = lint.headers(self.st)
        except Exception as exc:  # noqa: BLE001 - the dossier still renders without lint
            heads = {}
            d.p(f"Module headers could not be read ({exc}).", "empty")
        sections = docs.walkthrough_sections(self.walk) if self.walk.exists else []
        rows = []
        for name, h in sorted(heads.items()):
            golden = "structural" if h.get("structural") else (h.get("golden") or "*missing*")
            in_walk = "yes" if name in sections else "**missing**"
            if name not in sections:
                self.not_done.append(f"walkthrough.md has no section for `{name}`.")
            fn, cost = self._module_evidence(name)
            rows.append([f"`{name}`", h.get("function", ""), h.get("latency", ""),
                         f"`{golden}`" if "missing" not in golden else golden, in_walk,
                         fn, cost, f"`{h.get('file', '')}`"])
        if rows:
            d.table(["Module", "Function", "Latency", "Golden", "Walkthrough",
                     "Function evidence", "Cost evidence", "File"], rows,
                    caption="*Function evidence*: bit-exact records of the module at its best "
                    "tier; *cost evidence*: its LUT and ASAP7 area at the best tier of each, "
                    "over its candidate points (sections 2 and 3 have the tables).")
        elif not heads:
            d.p("No hardware source found yet.", "empty")
            self.not_done.append("No hardware source (no module headers found).")
        if not self.walk.exists:
            d.p("There is no `walkthrough.md`.", "empty")
            self.not_done.append("walkthrough.md is missing.")
        if self.run_lint:
            try:
                from agentsparse import lint
                rep = lint.lint_study(self.st)
                verdict = "passes" if rep.ok else "**fails**"
                d.p(f"`asp lint` {verdict} on the current source (computed when this dossier "
                    f"was generated, not a record): {rep.summary()}.", "small")
                if not rep.ok:
                    self.not_done.append("`asp lint` fails on the current source.")
            except Exception as exc:  # noqa: BLE001
                d.p(f"`asp lint` could not run ({exc}).", "small")
        else:
            d.p("`asp lint` was not run for this dossier.", "small")

    def _module_evidence(self, name: str) -> tuple[str, str]:
        """For the walkthrough index: whether the module was shown bit-exact, at its best
        tier, and its LUT and area ranges, each cited."""
        latest: dict[tuple, Row] = {}  # the latest record per point, as the tables show
        for r in sorted((r for r in self.ok if tradeoff.design_module(r) == name
                         and results.kind_of(r) == "measurement"), key=when):
            latest[point_key(r)] = r
        mine = list(latest.values())
        fn = ""
        exact = [r for r in mine if isinstance(results.value(r, "bit_exact"), bool)]
        if exact:
            top = max(rank(r["tier"]) for r in exact)
            at = [r for r in exact if rank(r["tier"]) == top]
            k = sum(1 for r in at if results.value(r, "bit_exact"))
            fn = (f"bit-exact at {k} of {len(at)} point(s), `{at[0]['tier']}` "
                  + _refs([r["id"] for r in at], limit=2))
        cost = []
        for m, label in (("lut", "LUT"), ("area_um2", "µm²")):
            have = [r for r in mine if r["link"] == "cost" and r["role"] == "candidate"
                    and isinstance(results.value(r, m), int | float)
                    and not isinstance(results.value(r, m), bool)]
            if not have:
                continue
            top = max(rank(r["tier"]) for r in have)
            at = [r for r in have if rank(r["tier"]) == top]
            lo = min(at, key=lambda r: results.value(r, m))
            hi = max(at, key=lambda r: results.value(r, m))
            span = fmt(results.value(lo, m)) if lo is hi or results.value(lo, m) == \
                results.value(hi, m) else f"{fmt(results.value(lo, m))}–" \
                f"{fmt(results.value(hi, m))}"
            cost.append(f"{span} {label} `{at[0]['tier']}` "
                        + _refs(list(dict.fromkeys([lo["id"], hi["id"]])), limit=2))
        return fn, "; ".join(cost)

    # .. waivers and assumptions ...........................................................

    def waivers_section(self, num: int) -> None:
        d = self.doc
        d.h(2, f"{num}. Waivers and open assumptions", "assumptions")
        d.h(3, "Style waivers (study.toml)")
        waivers = self.st.style.get("waivers", []) or []
        if waivers:
            rows = []
            for w in waivers:
                rules = w.get("rule", w.get("rules", ""))
                rules = ", ".join(rules) if isinstance(rules, list) else str(rules)
                rows.append([f"`{w.get('file', '')}`", rules, w.get("reason", "")])
            d.table(["File", "Rules waived", "Reason"], rows)
        else:
            d.p("None.")
        from agentsparse.verify import portchk  # stream checkers left off a port

        sw = portchk.waivers(self.st.raw)
        if sw:
            d.h(3, "Stream-check waivers (study.toml [sim])")
            d.table(["Module", "Stream", "Waived", "Reason"],
                    [[f"`{w.get('module', '')}`", f"`{w.get('stream', '')}`",
                      str(w.get("check") or "the whole checker"),
                      str(w.get("reason") or "(no reason: not in force)")] for w in sw])
        d.h(3, "Interface contract")
        if not self.contract.exists:
            d.p("There is no `contract.md`: nothing was made precise or signed off.", "empty")
            self.not_done.append("contract.md is missing.")
            return
        cs = docs.contract_state(self.contract)
        d.p(f"Status: {_status_text(cs, bold=True)}.")
        gate = "the human gate before hardware has not been passed"
        if cs.state == "draft":
            self.not_done.append(f"The interface contract is a draft (\"{cs.line}\"); "
                                 f"{gate}.")
        elif cs.state == "approved-by-agent":
            self.not_done.append(f"The interface contract is approved by the agent only "
                                 f"(\"{cs.line}\"); the researcher has not reviewed it, so "
                                 f"{gate}.")
        elif cs.state == "unclear":
            self.not_done.append(f"The interface contract's status is unclear (\"{cs.line}\")"
                                 f": write `Status: draft`, `approved` or `approved-by-agent` "
                                 f"(docs/contracts/brief.md); until then {gate}.")
        elif cs.state == "missing":
            self.not_done.append(f"The interface contract states no status (no `Status:` "
                                 f"line); {gate}.")
        prov, other = docs.assumptions(self.contract)
        if not prov and not other:
            d.p("The contract's *Assumptions invented* section is empty or still the "
                "template.", "empty")
            self.not_done.append("contract.md lists no invented assumptions.")
            self._render_boundary()
            return
        if prov:
            d.p("Assumptions marked *provisional* (open until measured):")
            d.ul(prov)
        else:
            d.p("No assumption is marked provisional.")
        if other:
            d.p("Other assumptions stated as settled:")
            d.ul(other)
        self._render_boundary()

    def _render_boundary(self) -> None:
        """The contract's "Boundary and state" section beside the records: the boundary
        facts, the box diagram, the state inventory against each recorded cost point (a
        large gap is a question, not a failure) and the expectations against the measured
        ratios."""
        bs = self.boundary
        if bs is None:
            return
        d = self.doc
        d.h(3, "Boundary and state", "boundary")
        facts = [f"**{label}:** {text}" for label, text in bs.facts()]
        if facts:
            d.ul(facts)
        if bs.diagram:
            d.pre(bs.diagram)
        for problem in bs.problems:
            d.p(f"**Not read:** {problem}", "empty")
        chk = self.state_check
        if bs.state:
            d.p("State inventory (contract), in bits:")
            d.table(["State", "Formula", "In"],
                    [[s.name, f"`{s.formula}`", "memory" if s.memory else "flip-flops"]
                     for s in bs.state])
        if chk is not None:
            for problem in chk.problems:
                d.p(f"**Not evaluated:** {problem}", "empty")
            if chk.points:
                rows = []
                for pt in chk.points:
                    if pt.error:
                        rows.append([_ref(pt.rec["id"]), f"`{pt.rec['tier']}`",
                                     pt.label or "-", f"*{pt.error}*", "", "", ""])
                        continue
                    mem = (f"{pt.memory_bits:,.0f}" if pt.memory_bits else "0") + (
                        f" (uses at most {pt.memory_capacity:,.0f})"
                        if pt.memory_capacity is not None and pt.memory_bits else "")
                    rows.append([_ref(pt.rec["id"]), f"`{pt.rec['tier']}`", pt.label or "-",
                                 f"{pt.ff_bits:,.0f}", f"`{pt.metric}` {pt.measured:,.0f}",
                                 f"×{pt.ratio:.2f}" if pt.ratio is not None else "-", mem])
                d.p("The inventory at each recorded cost point of the unit (latest record "
                    "per tier and point), beside the measured flip-flops. "
                    f"A ratio above {boundary.GAP:g} or below 1/{boundary.GAP:g} is "
                    "asked about below; it is not a failure.", "small")
                head = ["Record", "Tier", "Point", "Flip-flop bits (inventory)", "Measured",
                        "Measured ÷ inventory", "Memory bits (inventory)"]
                if not any(s.memory for s in bs.state):  # no memory column without memory
                    head, rows = head[:-1], [r[:-1] for r in rows]
                d.table(head, rows)
                for pt in chk.questions:
                    d.p(f"**Question:** {pt.question}")
            elif bs.state and not chk.skipped:
                d.p("No cost record of the unit carries `ff` or `seq_cells` yet.", "small")
            if chk.skipped:
                lacks = sorted({n for _, ns in chk.skipped for n in ns})
                d.p(f"Not evaluated: {len(chk.skipped)} cost record(s) whose parameters lack "
                    + ", ".join(f"`{n}`" for n in lacks) + " (an older parameter set or "
                    "another design): " + _refs([r["id"] for r, _ in chk.skipped], 6) + ".",
                    "small")
        for exp in bs.expectations:
            line = f"**Expected (contract):** {exp.text.rstrip('.')}"
            if exp.metric and exp.factor is not None:
                got = boundary.measured_ratios(exp.metric, self.ok, self.is_unit,
                                               where=exp.where, revision=self._revision())
                top = [m for m in got if m.tier == got[0].tier] if got else []
                rest = sorted({m.tier for m in got} - {got[0].tier}) if got else []
                line += ((f"; measured at `{top[0].tier}`: " + ", ".join(
                    f"×{m.ratio:.2f}" + (f" at {m.label}" if m.label else "")
                    + f" ({_ref(m.cand)} ÷ {_ref(m.base)})" for m in top)
                    + (f" (also paired at {', '.join(f'`{t}`' for t in rest)})"
                       if rest else ""))
                    if got else f"; no paired `{exp.metric}` measurement yet") + "."
            d.p(line)

    # .. not done ..........................................................................

    def _revision(self) -> Any:
        """The design revision of a record, as fidelity and ``asp results vs-baseline``
        tell them apart (``staleness.revisions``), built once; ``None`` outside a git
        repository (results.md, "Points and pairing")."""
        if not self._rev:
            self._rev.append(staleness.revisions(self._checker())
                             if _is_repo_root(self.root) else None)
        return self._rev[0]

    def _checker(self) -> staleness.Checker:
        """The study's staleness checker (one per build: its git reads are cached), told
        the retracted and the superseded records so a projection citing either is stale."""
        if self._check is None:
            sup = {rid: str((by[-1].get("tools") or {}).get(results.retracts.SUPERSEDED_BY,
                                                            "?"))
                   for rid, by in self.superseded.items()}
            self._check = staleness.Checker(self.root, self.every, set(self.retracted), sup)
        return self._check

    def _staleness(self) -> list[str]:
        """Shown records whose source changed since (docs/dossier.md, "Staleness"): per
        commit and per kind of tier, only the files that tier depends on, and only
        changes that can change behaviour (comment, layout and import-order changes are
        ignored, and said so)."""
        out = []
        if not _is_repo_root(self.root):
            return ["The study is not a git repository, so whether the records match the "
                    "current source cannot be checked."]
        head = _git(self.root, "rev-parse", "--short", "HEAD") or ""
        check = self._checker()
        stale: dict[tuple[str, str, str], list[Row]] = {}
        cosmetic: dict[str, list[tuple[Row, list[str]]]] = {}
        unknown: dict[str, list[Row]] = {}
        shared: dict[tuple[str, str], list[Row]] = {}
        unrelated: list[Row] = []
        for r in (x for x in self.rows if x["id"] in self.shown):
            c = r["source"].get("commit") or ""
            # a record of HEAD is checked too: what does not depend on a diff of the study
            # (a cited record retracted or superseded, package HDL, the unit that ran, the
            # law its spec means now) can be stale at any commit; one without a commit is
            # unknown
            at_head = bool(c) and (head.startswith(c) or c.startswith(head))
            f = check.check(r)
            if f.unknown:
                unknown.setdefault(c, []).append(r)
                self.unknown_ids.add(r["id"])
            elif f.stale:
                what, kind = f.real[0]
                stale.setdefault((c, what, kind), []).append(r)
                self.stale_ids.add(r["id"])
                self.stale_causes[r["id"]] = staleness.cause(f) or staleness.CAUSE_SOURCE
            elif at_head:
                continue
            elif f.shared:
                for what, kind in f.shared:
                    shared.setdefault((what, kind), []).append(r)
            elif f.cosmetic:
                cosmetic.setdefault(c, []).append((r, f.cosmetic))
            else:
                unrelated.append(r)
        self.older_fresh = len(unrelated) + sum(len(v) for v in cosmetic.values())

        def tiers_of(recs: list[Row]) -> str:
            return ", ".join(f"`{t}`" for t in sorted({r["tier"] for r in recs}, key=rank))

        for c, recs in sorted(unknown.items()):
            out.append(f"{len(recs)} record(s) shown come from commit `{c}`, which is not in "
                       "this repository's history." if c else
                       f"{len(recs)} record(s) shown carry no commit (`source.commit` is "
                       "empty), so whether they describe the current source cannot be "
                       f"checked: {_refs([r['id'] for r in recs])}.")
        for (c, what, kind), recs in sorted(stale.items()):
            more = {x for r in recs for x, _ in check.check(r).real} - {what}
            also = f" and {len(more)} other input(s)" if more else ""
            ignored = {p for r in recs for p in check.check(r).cosmetic}
            skip = (f" ({len(ignored)} other file(s) changed only in comments, layout, "
                    "import order or unused imports, which is ignored)") if ignored else ""
            out.append(f"{len(recs)} record(s) shown ({tiers_of(recs)}) come from commit "
                       f"`{c}`; an input they consumed changed since (`{what}`: {kind}"
                       f"{also}), so they may not describe the current design{skip}.")
        for (what, kind), recs in sorted(shared.items()):
            # one line, not a stale mark per record: which of them used it is not known
            out.append(f"{len(recs)} record(s) shown ({tiers_of(recs)}) share this input: "
                       f"`{what}` ({kind}) changed since their commits. The golden tests "
                       "import it, and these records do not name what made them (no "
                       "golden-test log, script, twin or package module), so whether they "
                       "used it is not known; they are not marked stale.")
        for c, pairs in sorted(cosmetic.items()):
            recs = [r for r, _ in pairs]
            paths = sorted({p for _, ps in pairs for p in ps})
            self.fresh_notes.append(
                f"{len(recs)} record(s) ({tiers_of(recs)}) come from commit `{c}`; the "
                f"{len(paths)} file(s) they consumed that changed since changed only in "
                f"comments, layout, import order or unused imports (for example "
                f"`{paths[0]}`), so they still describe the current source.")
        if unrelated:
            self.fresh_notes.append(
                f"{len(unrelated)} record(s) ({tiers_of(unrelated)}) come from earlier "
                "commits, but nothing they consumed changed since (their point's "
                "parameters, the study.toml keys their tier reads, the files of their "
                "design; results contract, \"Staleness\"), so they still describe the "
                "current source.")
        dirty = [r["id"] for r in self.rows if is_dirty(r) and r["id"] in self.shown]
        self.dirty_ids = set(dirty)
        if dirty:
            out.append(f"{len(dirty)} record(s) shown were produced from a modified working "
                       "tree (the study's, the unit study's of an engine run, or the "
                       f"injector's): {_refs(dirty)}.")
        off = [r["id"] for r in self.rows if r["id"] in self.shown
               and (r.get("tools") or {}).get("framework_off_pin")]
        self.off_pin_ids = set(off)
        if off:
            out.append(f"{len(off)} record(s) shown were made by a framework other than the "
                       "one study.toml pins (`tools.framework_off_pin`, `[study] "
                       f"framework_pin = \"warn\"`): {_refs(off)}.")
        return out

    def not_done_section(self, num: int) -> None:
        d = self.doc
        d.h(2, f"{num}. What was not done", "not-done")
        h = self.st.harness
        if str(h.get("name", "none")) == "none":
            self.not_done.append("No harness is chosen (study.toml `[harness] name = "
                                 "\"none\"`): behaviour against a baseline needs the unit in "
                                 "a harness.")
        if str(self.st.target.get("asic", "none")) != "none" and not any(
                r["tier"] in ("synth_asic", "route_asic") for r in self.ok):
            self.not_done.append(f"ASIC cost (`{self.st.target.get('asic')}`) has not been "
                                 "run (`asp asic`).")
        if self.not_done:
            d.ul(list(dict.fromkeys(self.not_done)))
        else:
            d.p("Nothing found missing.")
        d.p("Records that may no longer describe the design, failed runs and withdrawn "
            "records are under *Record health* (section 10).", "small")

    def _control_staleness(self) -> None:
        """The control verdicts again with the staleness of their records (a control caught
        only on stale records reads "stale"), once the checker is at hand."""
        from agentsparse.results import controls as ctl

        decl = ctl.declared_quiet(self.st.raw)
        if not decl or not self.control_rows or not _is_repo_root(self.root):
            return
        check = self._checker()
        stale = {r["id"] for r in ctl.latest_rows(self.control_rows, decl)
                 if check.check(r).stale}
        self.controls = ctl.verdicts(self.control_rows + self.rows, decl, stale)

    def failed_runs(self) -> list[Row]:
        """Failed runs nobody cites (a cited one is a negative result, shown marked)."""
        return [r for r in self.rows if not r["ok"] and r["id"] not in self.negative]

    def health_section(self, num: int) -> None:
        """Records that are stale, from a modified tree, failed or retracted: what a reader
        checks before trusting a number."""
        d = self.doc
        d.h(2, f"{num}. Record health", "health")
        lines: list[str] = list(self.violation_notes)
        self._control_staleness()
        for v in self.controls:  # declared negative controls (results.controls)
            lines.append(v.line()[0].upper() + v.line()[1:]
                         + (f": {_refs(v.caught)}" if v.caught else "")
                         + (" **PROBLEM**" if v.problem else "") + ".")
        failed = self.failed_runs()
        if failed:
            lines.append(f"{len(failed)} run(s) failed (`ok: false`): "
                         + ", ".join(f"{_ref(r['id'])} ({r['link']} `{r['tier']}`"
                                     + (", stall check" if r.get("harness") == "stall"
                                        else "") + ")"
                                     for r in failed[:6])
                         + (" …" if len(failed) > 6 else "") + ".")
            for r in [r for r in failed if r.get("harness") == "stall"][:2]:
                # the hang it found, named: blocked streams, the producer, the full FIFO
                lines.append(f"Stall check {_ref(r['id'])}: {r.get('note') or 'failed'}.")
        lines += self._staleness()
        # a commit named without its tree's state (dossier.evidence.dirtiness_unknown):
        # counted apart, never read as clean (a study outside git included)
        unknown = [r["id"] for r in self.rows if dirtiness_unknown(r) and r["id"] in self.shown]
        self.dirty_unknown_ids = set(unknown)
        if unknown:
            lines.append(f"{len(unknown)} record(s) shown name their commit but not whether "
                         "the tree was clean (`source.dirty` null): dirtiness unknown, not "
                         f"clean: {_refs(unknown)}.")
        if self.negative:
            role = {r["id"]: r.get("role") for r in self.rows}
            shown = sorted(i for i in self.negative if role.get(i) == "candidate")
            held = sorted(i for i in self.negative if role.get(i) != "candidate")
            if shown:
                lines.append(f"{len(shown)} failed candidate run(s) the author cites are "
                             "shown as negative results, marked FAILED: "
                             + " ".join(_ref(i) for i in shown) + ".")
            if held:
                lines.append(f"{len(held)} failed baseline run(s) the author cites are left "
                             "out of the tables (a failed baseline is never a denominator): "
                             + " ".join(_ref(i) for i in held) + ".")
        cited_old = self._cited_ids(self.superseded_rows)
        from agentsparse.results.query import passed  # failed as read, timing misses too

        failed_old = sorted(r["id"] for r in self.superseded_rows if not passed(r))
        if failed_old:
            # every one: a failed run superseded with --force is still a failed run
            cited = [i for i in failed_old if i in cited_old]
            lines.append(f"{len(failed_old)} failed run(s) were superseded by a later design "
                         "revision (`--force`) and are left out of the tables"
                         + (f"; {len(cited)} the author cites stay negative results"
                            if cited else "") + ", FAILED: "
                         + " ".join(f"`{i}`" for i in failed_old) + ".")
        if self.no_identity:  # card_identity.without_identity: flagged, not dropped
            lines.append(f"{len(self.no_identity)} card records carry no bitstream identity "
                         "(made before the identity cutoff): no `xclbin_sha256` names the "
                         "bitstream they ran on: "
                         + _refs(sorted(r["id"] for r in self.no_identity)) + ".")
        if self.unverified:
            lines.append(f"{len(self.unverified)} card run(s) do not establish what ran on the "
                         "card (identity UNVERIFIED: "
                         + "; ".join(dict.fromkeys(card_identity.unverified_reason(r)
                                                   for r in self.unverified))
                         + ") and are in no table, answer, pairing or check: "
                         + _refs([r["id"] for r in self.unverified]) + ".")
        if self.unit_rechecked:
            lines.append(f"{len(self.unit_rechecked)} engine run(s) were imported as runs of "
                         "this study's unit (`unit_matches_study = true`, written at the "
                         "import), but a file of their design changed since the commit they "
                         "ran, or that commit is not in the history ("
                         + ", ".join(dict.fromkeys(f"`{p}`"
                                                   for p in self.unit_rechecked.values()))
                         + "): they ran an earlier (or an untold) revision and are listed "
                         "as such: "
                         + _refs(list(self.unit_rechecked)) + ".")
        if self.retracted:
            lines.append(f"{len(self.retracted)} record(s) retracted and left out of every "
                         "table (listed with the reason under the record list).")
        if self.superseded and not self.include_superseded:
            lines.append(f"{len(self.superseded)} record(s) superseded by a later design "
                         "revision (not wrong, not retracted) and left out of every table; "
                         "listed with the revision under the record list (`asp dossier "
                         "--include-superseded` shows them in the tables).")
        self.health = lines
        if lines:
            d.ul(lines)
        else:
            d.p("No record is stale, failed or retracted.")
        for note in self.fresh_notes:
            d.p(note, "small")

    def decisions_section(self, num: int) -> None:
        d = self.doc
        d.h(2, f"{num}. Decisions on record", "decisions")
        if not self.decisions.exists:
            d.p("There is no `decisions.md`.", "empty")
            return
        entries = docs.decisions(self.decisions)
        if not entries:
            d.p("`decisions.md` has no dated entries.", "small")
            return
        d.p("Dated entries of `decisions.md` (read the file for the reasoning):")
        d.ul([f"{e.date}: {e.title}" for e in entries])

    # .. appendix ..........................................................................

    def appendix(self) -> None:
        d = self.doc
        d.h(2, "Appendix: records", "records")
        if not self.rows:
            d.p("The study has no records yet (`results/records.jsonl` is empty or absent).",
                "empty")
            return
        d.p("Every record of the study, in file order. *shown*: the record is the latest of "
            "its design point and appears in a table above; *earlier run*: a later record of "
            "the same point superseded it; *failed*: `ok` is false.", "small")
        varying = self._varying(self.rows)
        rows, ids = [], []
        for r in self.rows:
            use = ("shown" if r["id"] in self.shown else
                   "failed" if not r["ok"] else "earlier run")
            tools = (f"projection `{r['tools']['projection']}`"
                     if r["link"] == "projection" and "projection" in r.get("tools", {})
                     else ", ".join(sorted(r.get("tools", {}))))
            params = " ".join(f"{k}={fmt(r['params'][k])}" for k in varying
                              if k in r.get("params", {}))
            commit = r["source"].get("commit") or ""
            if r["source"].get("dirty"):
                commit += " (dirty)"
            rows.append([_ref(r["id"]), f"`{r['id']}`", r["link"], f"`{r['tier']}`",
                         "yes" if r["estimated"] else "no", r["role"], r["unit"], params,
                         use, commit, tools])
            ids.append(r["id"])
        d.table(["ref", "id", "link", "tier", "estimated", "role", "unit", "params", "use",
                 "commit", "tools"], rows, row_ids=ids)
        if self.retracted_rows:
            d.h(3, "Retracted records")
            d.p("Records withdrawn with `asp results retract`: they take no part in any table "
                "above (`asp results table --include-retracted` shows them).", "small")
            d.table(["id", "link", "tier", "unit", "retracted by", "reason"],
                    [[f"`{r['id']}`", r["link"], f"`{r['tier']}`", r["unit"],
                      ", ".join(f"`{b['id']}`" for b in self.retracted[r["id"]]),
                      " | ".join(dict.fromkeys(b.get("note", "") for b in
                                               self.retracted[r["id"]]))]
                     for r in self.retracted_rows])
        if self.superseded_rows and not self.include_superseded:
            d.h(3, "Superseded records")
            d.p("Records of an earlier design revision, marked with `asp results supersede`: "
                "not wrong and not retracted, kept for comparison, and left out of the "
                "tables above (`asp results table --include-superseded`, `asp dossier "
                "--include-superseded` show them).", "small")
            d.table(["ref", "id", "link", "tier", "unit", "ok", "superseded by", "revision",
                     "reason"],
                    [[_ref(r["id"]), f"`{r['id']}`", r["link"], f"`{r['tier']}`", r["unit"],
                      "ok" if r.get("ok") else "**FAILED**",
                      ", ".join(f"`{b['id']}`" for b in self.superseded[r["id"]]),
                      ", ".join(dict.fromkeys(str(b["tools"].get(results.retracts
                                                                 .SUPERSEDED_BY, ""))
                                              for b in self.superseded[r["id"]])),
                      " | ".join(dict.fromkeys(b.get("note", "") for b in
                                               self.superseded[r["id"]]))]
                     for r in self.superseded_rows],
                    row_ids=[r["id"] for r in self.superseded_rows])


def _status_text(cs: docs.ContractStatus, bold: bool = False) -> str:
    """How the contract's status reads: the text as written, with what it means when it
    is not a plain approval; an unclear line is quoted."""
    b = "**" if bold else ""
    if cs.state == "missing":
        return "*no status line*"
    if cs.state == "unclear":
        return (f"{b}status unclear{b}: \"{cs.line}\" (the vocabulary is draft, approved, "
                "approved-by-agent)")
    if cs.state == "approved-by-agent":
        return f"{b}{cs.text}{b} (approved by the agent; not yet reviewed by the researcher)"
    return f"{b}{cs.text}{b}"


def _projection_runs(rows: list[Row]) -> list[tuple[str, list[Row]]]:
    """Projection rows split by run (upstream model and stated inputs), so answers from
    different stated inputs are never one range; other rows stay together."""
    runs: dict[str, list[Row]] = {}
    for r in rows:
        key = ""
        if r.get("link") == "projection":
            of = r.get("tools", {}).get("projection_of", "")
            key = " ".join(x for x in ((f"of `{of}`" if of else ""),
                                       (f"[{stated_label(r)}]" if stated_label(r) else ""))
                           if x)
        runs.setdefault(key, []).append(r)
    if len(runs) == 1:
        return [("", rows)]
    return sorted(runs.items())


def _distinct(rows: list[Row], k: str) -> int:
    return len({fmt(r.get("params", {}).get(k)) for r in rows})


def _determined(rows: list[Row], axis: str | None, k: str) -> bool:
    """Every value of ``axis`` comes with one value of ``k`` (a width derived from it)."""
    if axis is None:
        return False
    seen: dict[str, set[str]] = {}
    for r in rows:
        p = r.get("params", {})
        if axis in p and k in p:  # a record without the parameter says nothing either way
            seen.setdefault(fmt(p[axis]), set()).add(fmt(p[k]))
    return all(len(v) == 1 for v in seen.values())


def _values(rows: list[Row], k: str) -> list[Any]:
    """The distinct values of parameter ``k``, sorted; a value may be a table or a list
    (an imported document's nested option), so they are told apart by their printed form."""
    seen = {fmt(r["params"][k]): r["params"][k] for r in rows if k in r.get("params", {})}
    return sorted(seen.values(), key=_sortable)


def _param_cell(r: Row, k: str) -> str:
    """A record's value of a parameter column; a synthesis record with no ``io_delay_ns``
    says ``untimed`` there, never blank (its WNS means another thing than a timed one's)."""
    from agentsparse.results.query import IO_PARAM, PORT_TIMED_TIERS

    v = r.get("params", {}).get(k)
    if v is None and k == IO_PARAM and r.get("tier") in PORT_TIMED_TIERS:
        return "untimed"
    return fmt(v)


def _mode(rows: list[Row], k: str) -> Any:
    vals = [fmt(r["params"][k]) for r in rows if k in r.get("params", {})]
    return max(_values(rows, k), key=lambda v: vals.count(fmt(v))) if vals else ""


_answers = answers_group  # names kept for readers of this module
_where_ok = where_ok


def build(root: str | Path, *, lint: bool = True, public: bool = False) -> Doc:
    """The dossier of the study at or above ``root``. ``public`` asserts the report is for
    public release and refuses a private study or any private record."""
    b = Builder(Path(root), lint=lint)
    if public and b.private:
        raise DossierError(f"study {b.st.name!r} is private (or holds private records); a "
                           "public dossier is refused")
    return b.build()


def _fid_point(p: Row) -> tuple[Any, ...]:
    """The design point of a fidelity pair (``results.fidelity``), whichever records."""
    import json

    return (p.get("study"), p.get("unit"), p.get("variant"), p.get("workload"),
            json.dumps(p.get("params") or {}, sort_keys=True, default=str))


def _ran_cell(r: Row) -> str:
    """What an engine run ran, for a table cell: the bitstream build (or the backend), the
    unit study's commit, and **other revision** when that unit is not this study's design."""
    t = r.get("tools") or {}
    if not t.get("engine_run"):
        return ""
    where = str(t.get("bitstream_build") or (f"{t['backend']} backend" if t.get("backend")
                                             else "?"))
    if t.get("clk_mhz") and t.get("bitstream_build"):
        where += f" ({t['clk_mhz']} MHz)"
    if t.get("unit_study_commit"):
        where += f", unit `{t['unit_study_commit']}`"
    if ran_other_design(r):
        um = str(t.get("unit_matches_study", ""))
        diff = um.removeprefix("false").removeprefix("unknown").lstrip(":").strip()
        where += (" · **other revision**" if um.startswith("false") else
                  " · **revision not known**") + (f" (differs at `{diff}`)" if diff and
                                                  um.startswith("false") else
                                                  f" ({diff})" if diff else "")
    return where
