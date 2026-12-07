"""What a study holds right now, as ``asp next`` reads it (no tool runs, no model calls).

Every reader here is forgiving: a missing or half-written document is a state to report,
never an error. The documents are parsed with the dossier's readers
(:mod:`agentsparse.dossier.docs`), so ``asp next`` and ``asp dossier`` agree on what a
written section, a question, the contract's status and an evidence-plan entry are.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentsparse import results
from agentsparse import study as study_mod
from agentsparse.dossier import docs
from agentsparse.dossier.evidence import (
    is_call_path_run,
    is_foreign,
    is_mutation,
    model_of,
    point_key,
    ran_other_design,
    scope_of,
    spot_of,
    workload_class,
)
from agentsparse.dossier.report import KEYWORD_LINKS
from agentsparse.hwtools.site import authorization_mode
from agentsparse.project.tiers import TIER_ORDER, ladder_rank, rank, when
from agentsparse.results.query import formal_verdict as record_verdict
from agentsparse.results.query import passed, timing_miss

Row = dict[str, Any]

BRIEF_FIELDS = ("unit", "landing spot", "workload", "baseline", "questions", "limits")
# Fields that must say something; the others may honestly be "unknown" (brief.md contract).
BRIEF_REQUIRED = ("unit", "questions", "limits")
CONTRACT_SECTIONS = ("restatement", "interface", "data formats", "parameters",
                     "assumptions invented", "correctness definition", "module plan",
                     "evidence plan")
UNKNOWN_WORDS = ("unknown", "explore", "tbd", "none", "n/a")

# The template's worked example (agentsparse-hw-template). A study replaces it; while
# these files exist, lint and the regression still test the example, not the study.
# Every file of both flavors' examples but the testbench directories tb/<m>/ (named by
# WORKED_EXAMPLE_MODULES); a property file hw/fv/<m>_props.sv goes with its module.
WORKED_EXAMPLE = ("model/sparsify.py", "model/test_sparsify.py", "hw/rtl/sparsify_unit.sv",
                  "hw/rtl/abs_mag.sv", "hw/rtl/keep_filter.sv", "hw/rtl/kept_counter.sv",
                  "hw/fv/sparsify_unit_props.sv", "hw/fv/keep_filter_props.sv",
                  "hw/fv/kept_counter_props.sv",
                  # hls: the C++ top, its stages and header, the slot wrapper, the C
                  # testbench and the vector writer it reads
                  "hw/hls/sparsify_hls.cpp", "hw/hls/sparsify_stages.h",
                  "hw/hls/sparsify_hls.h", "hw/rtl/sparsify_hls.sv",
                  "hw/fv/sparsify_hls_props.sv", "model/gen_vectors.py",
                  "tb/hls/tb_sparsify_hls.cpp")
WORKED_EXAMPLE_TOPS = ("sparsify_unit", "sparsify_hls")
WORKED_EXAMPLE_MODULES = ("sparsify_unit", "abs_mag", "keep_filter", "kept_counter",
                          "sparsify_hls")  # tb/<m>/
_PROPS = "_props"  # hw/fv/<module>_props.sv
# The root commit `asp new` makes ("Study <name> created by asp new (<flavor>) from ...").
ASP_NEW_COMMIT = "created by asp new"

# Words of the brief's Limits section -> the highest tier they allow, most specific
# first. "sim" is sim_rtl in both flavors (hls: on the generated RTL, before synthesis;
# co-simulation, the rung above it, is named for itself).
_STOP_WORDS: tuple[tuple[str, str], ...] = (
    (r"\bcard\b|bitstream|on the fpga\b|\bon-?fpga\b", "fpga"),
    (r"post-?route asic|asap7 post-?route|openroad|\broute_asic\b", "route_asic"),
    (r"\basap7\b|\basic\b|\bsynth_asic\b", "synth_asic"),
    (r"place and route|place-and-route|\bp&r\b|\bimplementation\b|\broute_fpga\b",
     "route_fpga"),
    (r"synthesis|\bsynth\b|\bsynth_fpga\b", "synth_fpga"),
    (r"co-?simulation|\bcosim\b", "cosim"),
    (r"simulation|\bsim\b|\bsim_rtl\b|\bsim_c\b", "sim"),
)
_NEGATION = re.compile(r"\b(no|not|without|never|nor|excluding|except|skip)\b", re.I)
_CLAUSE_END = re.compile(r"[.;,:()\n]")


@dataclass
class Question:
    n: int
    text: str
    # from the evidence plan's entry (its first ``link at tier`` pair); None while the
    # question has no entry: no link is guessed from the question's words
    link: str | None
    link_inferred: bool  # no plan entry (kept for --json readers; link is then None)
    planned_tier: str | None
    evidence_tiers: list[str] = field(default_factory=list)  # ok records of its links
    # every (link, tier) pair of its plan entry, first = (link, planned_tier)
    pairs: list[tuple[str, str | None]] = field(default_factory=list)
    misfits: list[tuple[str, str]] = field(default_factory=list)  # pairs no tool records
    answered: bool = False  # a "## Answer: Q<n>" section exists (verdict.md, decisions.md)
    answer_cites: bool = False  # ... and it names at least one record id
    plan_points: dict[str, list[Any]] = field(default_factory=dict)  # "at N = 16" in plan
    plan_metrics: list[str] = field(default_factory=list)  # backticked metric names
    unknown_metrics: list[str] = field(default_factory=list)  # ... no record of its link has
    # the planned tiers of its plan with no passing record yet: a metric name no record
    # carries may come from one of them, so the plan is not (yet) wrong
    awaiting_tiers: list[str] = field(default_factory=list)
    awaiting_failed: list[str] = field(default_factory=list)  # ... of those, ran and failed
    # its plan asks whether the design hangs (deadlock_free) and no stall check has run:
    # the answer is the stall step's (study.toml [stall]), not a fix of the plan
    needs_stall: bool = False


HANG_METRIC = "deadlock_free"  # the stall step's (harness.stall.step)


@dataclass
class State:
    root: Path
    study: study_mod.Study | None
    error: str = ""  # study.toml or config.py could not be read
    # git
    is_repo: bool = False
    head: str = ""
    changed: list[str] = field(default_factory=list)  # uncommitted paths (tracked + new)
    # documents
    brief: dict[str, str] = field(default_factory=dict)  # field -> written|unknown|empty
    stop_tier: str | None = None  # this phase's stop tier (the Phase: line's, else Limits')
    stop_text: str = ""
    # the words of Limits that exclude Vivado ("No Vivado or Vitis", "no licence"), "" when
    # none do: asp next then offers no step that runs it, whatever the stop tier
    no_vivado: str = ""
    # Limits that stop at a Vivado tier and also exclude Vivado: the words, reported for
    # the author to resolve (no_vivado is then left empty: the stop tier stands)
    vivado_conflict: str = ""
    phase: str = ""  # the brief's optional "Phase:" entry in Limits, as written
    final_tier: str | None = None  # the study's stop tier: Limits without the Phase: line
    # every planned tier is model or eval, or the phase stops there: no hardware in this
    # phase, so the harness starter and the modules wait (asp next asks for eval points)
    no_hardware: bool = False
    # contract keys that are no longer read (max_modules, ff_budget, ...): one notice each
    ignored_keys: list[str] = field(default_factory=list)
    # golden tests the latest golden-model record says were skipped: (test, reason)
    golden_skips: list[tuple[str, str]] = field(default_factory=list)
    contract_exists: bool = False
    contract_state: str = "missing"  # docs.STATUS_WORDS, "unclear" or "missing"
    contract_line: str = ""
    contract_missing: list[str] = field(default_factory=list)  # sections not written
    authorization: str = "interactive"  # site.json "authorization" / $ASP_AUTH_MODE
    authorization_error: str = ""
    boundary: docs.BoundaryState | None = None  # contract "Boundary and state" (optional)
    # its state inventory against the records: questions, never failures
    state_questions: list[str] = field(default_factory=list)
    state_problems: list[str] = field(default_factory=list)  # formulas that cannot be read
    questions: list[Question] = field(default_factory=list)
    plan_missing: list[int] = field(default_factory=list)  # questions with no Q<n> entry
    # of those, the ones whose plan line exists but does not read (dossier.docs
    # .plan_unreadable): question -> why, the dossier's wording ("plan entry unreadable")
    plan_unreadable: dict[int, str] = field(default_factory=dict)
    planned_modules: list[str] = field(default_factory=list)
    # hardware
    modules: list[str] = field(default_factory=list)
    # hls: the top function and its slot wrapper(s), which are no stages but are the plan's
    # modules when it names them
    hls_parts: list[str] = field(default_factory=list)
    # the framework (flow.framework): a pin not met, the installed framework against the
    # last passing regression, and the framework commits the cited evidence ran on
    framework_pin: str = ""
    framework_pin_mode: str = "refuse"  # [study] framework_pin (results.records.pin_mode)
    framework_drift: dict[str, Any] | None = None
    framework_spread: dict[str, Any] = field(default_factory=dict)
    framework_cited: str = ""  # "verdict.md" or "the latest records"
    framework_known: bool = True  # the installed framework's commit can be read (git)
    worked_example: list[str] = field(default_factory=list)
    example_modules: list[str] = field(default_factory=list)  # defined in those files
    harness: str = "none"
    harness_ready: bool = True
    lint_ok: bool | None = None  # None: not run
    lint_violations: int = 0
    lint_first: str = ""
    # evidence
    n_records: int = 0
    n_superseded: int = 0  # records superseded by a later design revision, left out
    n_foreign: int = 0  # card runs of other designs (harness foreign), left out
    params: dict[str, Any] = field(default_factory=dict)  # the base point
    latest: list[Row] = field(default_factory=list)  # latest active record per point
    base_tiers: dict[str, list[str]] = field(default_factory=dict)  # link -> ok tiers
    # every run that did not pass (results.query.passed: ok false, timing or DRC missed, a
    # proof without a verdict or with a counterexample), as the dossier counts them
    failed_runs: list[Row] = field(default_factory=list)
    failed: list[Row] = field(default_factory=list)  # ... the latest of their point, uncited
    negative: list[Row] = field(default_factory=list)  # ... cited in decisions.md / verdict.md
    # (record, what changed) of the evidence the dossier shows (:func:`evidence_rows`): to
    # re-run; a projection citing only superseded records is in cites_superseded instead,
    # one stale only by a package property or checker file in stale_checker
    stale: list[tuple[Row, str]] = field(default_factory=list)
    stale_checker: list[tuple[Row, str]] = field(default_factory=list)
    unknown: list[Row] = field(default_factory=list)  # their commit cannot be checked
    # (projection, the record it cites, the revision that superseded that record)
    cites_superseded: list[tuple[Row, str, str]] = field(default_factory=list)
    superseded_rows: dict[str, Row] = field(default_factory=dict)  # those cited records
    dirty: list[Row] = field(default_factory=list)
    # (latest record, metrics an earlier record of the same point and tier had and it
    # lacks): the dossier reads only the latest record of a point
    shadowed: list[tuple[Row, list[str]]] = field(default_factory=list)
    failed_tiers: set[tuple[str, str]] = field(default_factory=set)  # (link, tier) with a
    # failed latest record: the ladder does not ask for that rung again
    unpaired: list[Row] = field(default_factory=list)  # candidates with no baseline
    # declared negative controls (study.toml [[negative_control]], results.controls): their
    # records are evidence about the checks, in no failed-run or baseline count
    controls: list[Any] = field(default_factory=list)  # results.controls.Verdict
    control_error: str = ""  # an unreadable [[negative_control]] declaration
    # files pinned from other studies (study.toml [[depends]], flow.depends): problems only
    depends: list[Any] = field(default_factory=list)  # flow.depends.Finding
    # a kernel study's units (study.toml [kernel], kernel.units): one report per unit, and
    # the declaration's problems; units other studies build are no modules to write here
    kernel_units: list[Any] = field(default_factory=list)  # kernel.units.UnitReport
    kernel_problems: list[str] = field(default_factory=list)
    # study.toml [target] io_delay_ns, when declared, and the latest synthesis record of
    # each point (its io_delay_ns aside) whose ports were timed otherwise (study.md)
    io_declared: tuple[float, float] | None = None
    ports_otherwise: list[Row] = field(default_factory=list)
    # system checks whose latest record at a point is a soft pass (exit 3, ok: true; the
    # verdicts of bridge.system.record.soft_verdicts): (record, [(verdict, detail, lift)])
    system_soft: list[tuple[Row, list[tuple[str, str, str]]]] = field(default_factory=list)
    # the `## Answer: Q<n>` sections of decisions.md and verdict.md: (n, text) each
    answer_sections: list[tuple[int, str]] = field(default_factory=list)
    baseline_declared: bool = False
    cost_without_speed: bool = False
    dossier: str = "missing"  # missing | stale | current
    dossier_changed: list[str] = field(default_factory=list)  # inputs changed since it
    dossier_exact: bool = True  # False: no fingerprint in it, file times decided
    verdict_exists: bool = False

    @property
    def brief_complete(self) -> bool:
        return all(self.brief.get(f) == "written" for f in BRIEF_REQUIRED) and all(
            self.brief.get(f) in ("written", "unknown") for f in BRIEF_FIELDS)

    @property
    def flavor(self) -> str:
        return self.study.flavor if self.study else "rtl"

    @property
    def n_stale(self) -> int:
        """Stale records as the dossier counts them (any cause: to re-run, citing a
        superseded record, only a checker file changed)."""
        return len({r["id"] for r, _ in self.stale} | {r["id"] for r, _ in self.stale_checker}
                   | {r["id"] for r, _, _ in self.cites_superseded})

    def to_dict(self) -> dict[str, Any]:
        def rid(r: Row) -> str:
            return str(r["id"])

        return {
            "root": str(self.root), "study": self.study.name if self.study else None,
            "error": self.error, "git": {"repo": self.is_repo, "head": self.head,
                                         "changed": self.changed},
            "brief": self.brief, "stop_tier": self.stop_tier,
            **({"phase": self.phase, "final_tier": self.final_tier} if self.phase else {}),
            "no_hardware": self.no_hardware,
            "golden_skips": [list(s) for s in self.golden_skips],
            "ignored_keys": self.ignored_keys,
            "contract": {"exists": self.contract_exists, "state": self.contract_state,
                         "line": self.contract_line, "missing": self.contract_missing,
                         "authorization": self.authorization,
                         "plan_missing": self.plan_missing,
                         "plan_unreadable": self.plan_unreadable,
                         "planned_modules": self.planned_modules,
                         **({"boundary": self.boundary.to_dict(),
                             "state_questions": self.state_questions,
                             "state_problems": self.state_problems}
                            if self.boundary is not None else {})},
            "questions": [q.__dict__ for q in self.questions],
            "hardware": {"modules": self.modules, "worked_example": self.worked_example,
                         "harness": self.harness, "harness_ready": self.harness_ready,
                         "lint_ok": self.lint_ok, "lint_violations": self.lint_violations},
            "evidence": {"records": self.n_records, "superseded": self.n_superseded,
                         "foreign": self.n_foreign,
                         "base_point": self.params,
                         "base_tiers": self.base_tiers,
                         "failed_runs": [rid(r) for r in self.failed_runs],
                         "failed": [rid(r) for r in self.failed],
                         "negative": [rid(r) for r in self.negative],
                         "stale": [rid(r) for r, _ in self.stale],
                         "stale_checker": [rid(r) for r, _ in self.stale_checker],
                         "stale_total": self.n_stale,
                         "unknown": [rid(r) for r in self.unknown],
                         "cites_superseded": [[rid(r), cited, rev]
                                              for r, cited, rev in self.cites_superseded],
                         "dirty": [rid(r) for r in self.dirty],
                         "unpaired": [rid(r) for r in self.unpaired],
                         # every count the printed line is made of, stale ones too
                         "negative_controls": [v.to_dict() for v in self.controls],
                         "ports_otherwise": [rid(r) for r in self.ports_otherwise],
                         "system_soft": [{"id": rid(r), "verdicts": [v for v, _, _ in vs]}
                                         for r, vs in self.system_soft],
                         "baseline_declared": self.baseline_declared,
                         "cost_without_speed": self.cost_without_speed},
            "dossier": self.dossier,
            "dossier_changed": self.dossier_changed, "dossier_exact": self.dossier_exact,
            **({"kernel": {"units": [{"name": r.unit.name, "study": r.unit.study,
                                      "commit": r.commit or r.unit.commit,
                                      "layouts": r.layouts, "line": r.line(),
                                      "healthy": r.healthy if r.unit.study else None}
                                     for r in self.kernel_units],
                           "problems": self.kernel_problems}}
               if self.kernel_units or self.kernel_problems else {}),
        }


# --- documents ----------------------------------------------------------------------------


def brief_field(doc: docs.Document, name: str) -> str:
    """``written``, ``unknown`` (the researcher said so: acceptable for landing spot,
    workload and baseline) or ``empty`` (missing, or still the template's guidance)."""
    body = doc.section(name)
    if body is None:
        return "empty"
    text = body.strip().lower().rstrip(".")
    if not text:
        return "empty"
    if text.split()[0].strip(".,;:") in UNKNOWN_WORDS and len(text.split()) <= 12:
        return "unknown"
    return "empty" if docs.is_template(body) else "written"


def stop_tier(limits: str, flavor: str) -> tuple[str | None, str]:
    """The highest evidence tier the brief's Limits allow, and the words it was read from.
    Backticked tier names win over words; a word in a negated clause ("no card", "not
    the bitstream") is ignored. ``None`` when nothing names a tier."""
    sim = "sim_rtl"  # hls too: the generated RTL's simulation, before any synthesis

    def negated(text: str, start: int, end: int) -> bool:
        before = _CLAUSE_END.split(text[:start])[-1]
        after = _CLAUSE_END.split(text[end:])[0]
        return bool(_NEGATION.search(before) or re.match(r"\s*(not|none|no)\b", after, re.I))

    found: list[tuple[str, str]] = []
    for m in re.finditer(r"`([a-z_]+)`", limits):
        if m.group(1) in TIER_ORDER and not negated(limits, m.start(), m.end()):
            found.append((m.group(1), m.group(0)))
    if not found:
        low = limits.lower()
        for pattern, tier in _STOP_WORDS:
            for m in re.finditer(pattern, low):
                if not negated(low, m.start(), m.end()):
                    found.append((sim if tier == "sim" else tier, m.group(0)))
    if not found:
        return None, ""
    tier, text = max(found, key=lambda t: ladder_rank(t[0]))
    return tier, text


# The brief's optional "Phase:" entry in Limits (brief.md 1.1, amended): from "Phase:"
# at the start of a line (a bullet or bold allowed) to the end of its sentence or paragraph.
_PHASE = re.compile(r"(?im)^[ \t]*(?:[-*+][ \t]+)?\**phase\**[ \t]*:\**[ \t]*"
                    r"((?:(?!\.\s|\.$|\n[ \t]*\n).)*\.?)", re.S)


def phase_line(limits: str) -> tuple[str, str]:
    """``(phase, rest)``: the text of the brief's ``Phase:`` entry (one sentence, its line
    wraps joined) and Limits without it; ``("", limits)`` when there is none."""
    m = _PHASE.search(limits)
    if not m:
        return "", limits
    text = " ".join(m.group(1).split()).rstrip(".")
    return text, limits[:m.start()] + limits[m.end():]


# "No Vivado", "without a vendor licence", "no use of Vivado": the negation right before
# the tool (an article or "use of" between at most), and nothing in the rest of the clause
# that turns it round ("No Vivado licence is needed", "no Vivado jobs beyond 4"). Read
# conservatively (2026-11-29): a miss costs one suggested command the author
# skips; a false match drops evidence the study needs.
# Also the plain instructions (2026-11-29): "Do not use Vivado.",
# "Don't run Vitis or Vivado.", "Avoid Vivado.", "Vivado must not be used.", a sentence
# "Not Vivado.", "Nothing that needs Vivado."; each only when the clause ends right after
# the tool (_END), so an instruction about how or when to use Vivado ("Do not run Vivado
# before sim_rtl passes", "Never invoke Vivado directly", "Do not use Vivado IP cores")
# leaves Vivado allowed. A hard-wrapped line is no clause end; a paragraph break or the
# next list item is: a bullet "-", "*" or "+"; inside a numbered list ("1." or "1)"), the
# next numbered line whatever its text (_numbered_apart); after running text, a numbered
# line whose text starts with a capital, so a wrapped line that happens to begin "2. jobs"
# is no item. The
# tool may be in backticks ("Do not use `vivado`."). A sentence starts after ".", ";" or
# "!" (a line break after it allowed), but not after the period of "e.g.", "vs." or "cf.",
# which bring an example or a comparison: "Use yosys for area, e.g. not Vivado." names a
# source, not a rule. "i.e." restates the clause before it ("Open tools only, i.e. not
# Vivado." is a rule), and "etc." usually ends its sentence, so both start one.
_ITEM = r"(?:[-*+]|\d+[.)](?=[ \t]+(?-i:[A-Z`*_\[])))"
_TOOL = r"`?(?:vivado(?:\s+licen[cs]es?)?|vendor\s+(?:tools?|licen[cs]es?))\b`?"
_END = (r"(?:\s+(?:or|and|nor)\s+(?:vitis(?:\s+hls)?|any\s+(?:other\s+)?vendor\s+tools?))?"
        r"(?:\s+at\s+all)?[ \t]*(?=[.;!]|\n\s*(?:\n|" + _ITEM + r"\s)|\s*\Z)")
_SENTENCE = r"(?:(?<!\be\.g)(?<!\bvs)(?<!\bcf)\.|[;!])(?:[ \t]+|[ \t]*\n[ \t]*)"
_NO_VIVADO = re.compile(
    r"(?:\b(?:no|without|never)\s+(?:(?:a|any|the|use of|using|running|access to)\s+)?"
    + _TOOL
    + r"|\b(?:do\s+not|don[\'\u2019]?t|must\s+not|should\s+not|never|cannot|"
    r"can[\'\u2019]?t)\s+(?:use|run|start|call|invoke|launch)\s+(?:a\s+|any\s+|the\s+)?"
    r"(?:vitis(?:\s+hls)?\s+(?:or|and|nor)\s+)?" + _TOOL + _END
    + r"|\bavoid\s+(?:using\s+|running\s+)?(?:vivado|vendor\s+tools?)\b" + _END
    + r"|\bvivado\s+(?:(?:must|should)\s+not|is\s+not\s+to)\s+be\s+(?:used|run)\b" + _END
    + r"|(?:^[ \t]*" + _ITEM + r"[ \t]+|\A\s*|" + _SENTENCE + r"|\n\s*\n\s*)not\s+"
    r"(?:with\s+|using\s+)?vivado\b" + _END
    + r"|\bnothing\s+that\s+(?:needs|uses|runs|requires)\s+vivado\b" + _END + ")"
    r"(?![^.;:,\n]*\b(?:needed|need|needs|required|requires|problem|ok|fine|beyond|"
    r"more|than|jobs?|limit|allowed)\b)", re.I | re.M)
# the stop tiers that run Vivado: a brief stopping at one of them while saying "No
# Vivado" contradicts itself; the conflict is reported, neither side applied silently
VIVADO_STOPS = ("synth_fpga", "route_fpga", "fpga")


_NUMBERED = re.compile(r"^[ \t]*\d+[.)][ \t]")


def _numbered_apart(limits: str) -> str:
    """``limits`` with a blank line before each numbered line that follows a numbered item
    (its own line or the lines wrapped under it), so the item before it ends its clause
    there whatever the next item's text ("1. Do not use Vivado" then "2. 300 MHz
    target."). A numbered line after running text is left as it is (``_ITEM`` reads it)."""
    out: list[str] = []
    in_list = False
    for line in limits.split("\n"):
        if _NUMBERED.match(line):
            if in_list:
                out.append("")
            in_list = True
        elif not line.strip():
            in_list = False
        out.append(line)
    return "\n".join(out)


def vivado_excluded(limits: str) -> str:
    """The words of the brief's Limits that exclude Vivado ("No Vivado or Vitis", "without
    a vendor licence"), or ``""`` (2026-11-29, a fresh-user study: the brief stopped at
    synth_asic and said "No Vivado", and asp next offered a Vivado step first, synth_fpga
    ranking below synth_asic). "licence" counts only beside "vendor" or "Vivado"."""
    m = _NO_VIVADO.search(_numbered_apart(limits))
    return " ".join(m.group(0).split()) if m else ""


def phase_tiers(limits: str, flavor: str) -> tuple[str | None, str, str, str | None]:
    """``(stop tier, read from, phase, final tier)``. With a ``Phase:`` entry the stop tier
    is the phase's (``asp next`` climbs to it) and the final tier is the rest of Limits';
    without one both are Limits' (as before the brief.md 1.1 amendment)."""
    phase, rest = phase_line(limits)
    if not phase:
        tier, text = stop_tier(limits, flavor)
        return tier, text, "", tier
    final, final_text = stop_tier(rest, flavor)
    tier, text = stop_tier(phase, flavor)
    if tier is None:  # a Phase line naming no tier: the study's tier stands
        return final, final_text, phase, final
    return tier, text, phase, final


# Tiers that need no hardware of the study: the golden model and the model evaluation.
NO_HARDWARE_TIERS = ("model", "eval")

# Which (link, tier) pairs a tool records (results.md, "Tiers"; harness.md): a plan pair
# outside these is one no record will have (`function` at `eval`).
LINK_TIERS: dict[str, tuple[str, ...]] = {
    "function": ("model", "sim_c", "sim_rtl", "cosim", "sim_gate", "formal", "fpga"),
    "accuracy": ("eval",),
    "cost": ("model", "est_fpga", "est_hls", "synth_fpga", "route_fpga", "synth_asic",
             "route_asic"),
    "behaviour": ("model", "sim_c", "sim_rtl", "cosim", "sim_gate", "fpga"),
    "projection": ("projection", "model"),
}

# Contract keys earlier versions read and 1.1 does not (brief.md: no budget, no module
# count): written in a contract, they are ignored; asp next says so once.
IGNORED_CONTRACT_KEYS = ("max_modules", "ff_budget", "state_bits", "sram_bytes",
                         "external_buffers", "uncounted_writes")


def ignored_keys(contract: docs.Document) -> list[str]:
    """Keys of :data:`IGNORED_CONTRACT_KEYS` that the contract still writes (as
    `` `key`: value `` or ``key = value``, outside fenced blocks)."""
    if not contract.exists:
        return []
    text = "\n".join([contract.preamble, *contract.sections.values()])
    return [k for k in IGNORED_CONTRACT_KEYS
            if re.search(rf"(?<![A-Za-z0-9_])`?{k}`?\s*[:=]", text)]


def plan_metrics(text: str) -> list[str]:
    """The metric names an evidence-plan entry's "metrics" clause names
    (:func:`agentsparse.dossier.docs.plan_metrics`, the dossier's reading)."""
    return docs.plan_metrics(text, TIER_ORDER)


def _git_bytes(root: Path, *args: str) -> bytes | None:
    try:
        from agentsparse.hwtools import launch

        proc = launch.git(["-C", str(root), *args], timeout=60, text=False)
    except OSError:
        return None
    return proc.stdout if proc.returncode == 0 else None


def _example_reference(root: Path, rel: str) -> bytes | None:
    """The template's copy of the worked-example file ``rel``: as the study's root commit
    holds it when `asp new` made that commit (the template at creation time), else as the
    site config's template checkout holds it; None when neither is at hand."""
    roots = (_git_bytes(root, "rev-list", "--max-parents=0", "HEAD") or b"").split()
    if roots:
        message = _git_bytes(root, "log", "-1", "--format=%s", roots[0].decode()) or b""
        if ASP_NEW_COMMIT in message.decode(errors="replace"):
            return _git_bytes(root, "show", f"{roots[0].decode()}:{rel}")
    try:
        from agentsparse.flow.new import template_dir

        copy = template_dir(None) / rel
    except Exception:  # no template configured, or not a template checkout
        return None
    return copy.read_bytes() if copy.is_file() else None


def _example_names(rel: str) -> tuple[str, str]:
    """(module or file stem, regex that finds another file using it) for one
    worked-example path: an instantiation in RTL, an include in HLS, an import in Python."""
    stem = rel.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    if rel.endswith(".sv"):
        return stem, rf"(?m)^\s*{stem}\s*(#\s*\(|[A-Za-z_]\w*\s*\()"
    if rel.endswith((".h", ".cpp")):
        return stem, rf'#\s*include\s*"{re.escape(rel.rsplit("/", 1)[-1])}"|\b{stem}\s*\('
    return stem, rf"(?m)^\s*(from\s+{stem}\s+import|import\s+{stem}\b)"


def worked_example(root: Path, planned: list[str] | tuple[str, ...] = ()) -> list[str]:
    """The template's worked-example files still in the study: each must be the template's
    copy unmodified (:func:`_example_reference`; kept when no reference is at hand), named
    nowhere in the contract's module plan, and used (instantiated, included, imported) by
    no study file outside the example. A study that adopted an example module (edited it,
    planned it, or built on it) keeps it, and it is no longer the example."""
    present = [p for p in WORKED_EXAMPLE if (root / p).is_file()]
    cands = []
    for rel in present:
        ref = _example_reference(root, rel)
        stem, _ = _example_names(rel)
        if (ref is None or ref == (root / rel).read_bytes()) and stem not in planned:
            cands.append(rel)
    sources = [p for d in ("hw", "model") if (root / d).is_dir()
               for p in sorted((root / d).rglob("*"))
               if p.is_file() and p.suffix in (".sv", ".svh", ".v", ".h", ".cpp", ".py")]
    texts = {p.relative_to(root).as_posix(): p.read_text(errors="replace") for p in sources}
    changed = True
    while changed:  # a file used by anything outside the example is the study's own
        changed = False
        for rel in list(cands):
            stem, pattern = _example_names(rel)
            users = [f for f, t in texts.items()
                     if f not in cands and f != rel and re.search(pattern, t)]
            if users:
                cands.remove(rel)
                changed = True
    # a property file binds to its module: kept while the study keeps the module
    return [rel for rel in cands if not (rel.startswith("hw/fv/") and any(
        p not in cands and p.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        == _example_names(rel)[0].removesuffix(_PROPS) for p in present))]


def infer_link(question: str) -> str | None:
    low = question.lower()
    for pattern, link in KEYWORD_LINKS:
        if re.search(pattern, low):
            return link
    return None


def hls_parts(root: Path, top: str) -> list[str]:
    """An hls study's top function (defined in ``hw/hls``) and its hand-written wrapper
    modules (``hw/rtl/*.sv`` outside ``gen/``): what a module plan may name beside the
    stages."""
    out = []
    hls = root / "hw" / "hls"
    pat = re.compile(rf"\b{re.escape(top)}\s*\([^;{{]*\)\s*\{{", re.S)
    if hls.is_dir() and any(pat.search(p.read_text(errors="replace"))
                            for p in sorted(hls.glob("*")) if p.suffix in
                            (".cpp", ".cc", ".cxx", ".h", ".hpp")):
        out.append(top)
    rtl = root / "hw" / "rtl"
    for p in sorted(rtl.glob("*.sv")) if rtl.is_dir() else []:
        for m in re.finditer(r"^\s*module\s+([A-Za-z_]\w*)", p.read_text(errors="replace"),
                             re.M):
            if m.group(1) not in out:
                out.append(m.group(1))
    return out


def library_cells() -> set[str]:
    """The package library's modules (``asp lib list``: ours and the vendored cells)."""
    try:
        from agentsparse.harness.lib import catalogue

        return set(catalogue.names())
    except Exception:  # noqa: BLE001 - a package without the library: none
        return set()


def present_modules(state: State) -> set[str]:
    """The study's own parts a module plan's names are looked up in: the lint headers'
    modules or stages, and for hls the top function and its wrapper (:func:`hls_parts`)."""
    return set(state.modules) | set(state.hls_parts)


def plan_present(state: State) -> set[str]:
    """What a module plan entry may name and count as present: :func:`present_modules` and
    the package library's cells (:func:`library_cells`): a plan names the cells it uses
    (the study-contract skill asks it to), which the study never writes. Before 2026-11-27
    a plan naming ``asp_mac_lanes`` counted it as a module to write, and asp next held back
    every evidence step. A kernel study's entries that units of other studies
    provide count too (``[[kernel.unit]]`` with ``study``, each name of its ``provides``
    found in that study at its pin, the study judged there): before 2026-11-27 the kernel
    study read "module plan 0/21 present" for units it never writes; a
    unit not verified at its pin, or a plan entry no unit provides, is not present."""
    return present_modules(state) | library_cells() | set(other_units(state))


def other_units(state: State) -> list[str]:
    """Module-plan names that verified units of other studies provide at their pins."""
    from agentsparse.kernel import units

    return sorted(units.plan_names(state.kernel_units))


def unverified_units(state: State) -> list[str]:
    """Module-plan names declared units of other studies would provide, not verified."""
    from agentsparse.kernel import units

    return sorted(units.unverified_names(state.kernel_units))


def planned_modules(contract: docs.Document) -> list[str]:
    """Module names of the contract's module plan: the backticked identifier each item or
    table row starts with (study-contract skill: "each starting with the module name in
    backticks"). Once any row starts with one, a row that does not (a note, a module the
    plan removed, written without backticks) names no module. A plan with no backticked
    row at all is read by the first word of each row."""
    body = contract.section("module plan")
    if body is None or docs.is_template(body):
        return []
    out: list[str] = []
    table = [ln.strip().strip("|").split("|")[0] for ln in body.splitlines()
             if ln.strip().startswith("|")]
    rest = "\n".join(ln for ln in body.splitlines() if not ln.strip().startswith("|"))
    rows = [row.strip().lstrip("├└│─ ") for row in docs.items(rest) + table]
    ticked = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)`")
    strict = any(ticked.match(row) for row in rows)
    for row in rows:
        m = ticked.match(row) or (None if strict else re.match(
            r"([a-z_][a-z0-9_]*)\b(?![./])", row))
        if m and m.group(1).lower() not in ("module", "name", "stage") \
                and not set(m.group(1)) <= {"-"} and m.group(1) not in out:
            out.append(m.group(1))
    return out


# --- git ----------------------------------------------------------------------------------


def _git(root: Path, *args: str) -> str | None:
    try:
        from agentsparse.hwtools import launch

        proc = launch.git(["-C", str(root), *args], timeout=30)
    except OSError:
        return None
    return proc.stdout if proc.returncode == 0 else None


# --- records ------------------------------------------------------------------------------


def golden_skips(rec: Row) -> list[tuple[str, str]]:
    """``(test, reason)`` of the golden tests a golden-model record says were skipped
    (``tools.skipped_tests``, JSON written by ``asp regress``'s golden step), less those
    the study declares expected on a host without the injector's environment
    (``tools.expected_skips``: study.toml ``[golden] expected_skips``)."""
    raw = (rec.get("tools") or {}).get("skipped_tests")
    if not raw:
        return []
    try:
        items = json.loads(raw)
    except (TypeError, ValueError):
        return [("?", str(raw))]
    try:
        expected = set(json.loads((rec.get("tools") or {}).get("expected_skips") or "[]"))
    except (TypeError, ValueError):
        expected = set()
    return [(str(i.get("test", "?")), str(i.get("reason", ""))) for i in items
            if isinstance(i, dict) and i.get("test") not in expected]


def is_agreement_test(name: str) -> bool:
    """A test comparing the study's golden model with the policy's (bridge.md): its name
    says ``agree``/``agreement`` or it is ``check_agreement``."""
    return bool(re.search(r"agree", name, re.I))


def at_point(rec: Row, point: dict[str, Any]) -> bool:
    """``rec``'s parameters agree with ``point`` on every name both carry (records add
    harness or cell parameters the study's config does not define)."""
    params = rec.get("params") or {}
    common = set(params) & set(point)
    # A harness job's record carries the job's knobs, none of the study's parameters: it
    # is not at another point of the study, so it counts as the base point.
    return all(params[k] == point[k] for k in common)


def _pair_key(rec: Row) -> tuple:
    return (rec["link"], rec["harness"], rec.get("workload", ""), rec["tier"],
            results.query._params_key(rec), results.clock_of(rec))


_HEX_RUN = re.compile(r"[0-9a-f]+")


def cited_in(rows: list[Row], text: str) -> list[Row]:
    """The records of ``rows`` that ``text`` cites: by full id, or by the hex suffix of
    the id standing alone (not inside a longer run of hex digits). The text's hex runs are
    collected once, so a study of tens of thousands of records is read in one pass."""
    if not text:
        return []
    runs = set(_HEX_RUN.findall(text))
    out = []
    for r in rows:
        tail = r["id"].rsplit("-", 1)[-1]
        if r["id"] in text:
            out.append(r)
        elif _HEX_RUN.fullmatch(tail):
            if tail in runs:
                out.append(r)
        elif re.search(rf"(?<![0-9a-f]){re.escape(tail)}(?![0-9a-f])", text):
            out.append(r)
    return out


def _framework(state: State, st: study_mod.Study, rows: list[Row]) -> None:
    """The framework facts of the study (:mod:`agentsparse.flow.framework`): its pin, the
    installed framework against its last passing regression, and which framework commits
    the evidence it cites ran on (the ids verdict.md cites, else the latest records)."""
    from agentsparse.flow import framework

    state.framework_pin = framework.pin_problem(st)
    state.framework_known = framework.commit_known()
    state.framework_pin_mode = framework.pin_mode(st)
    try:
        state.framework_drift = framework.drift(st.root, rows)
    except OSError:
        state.framework_drift = None
    verdict = st.root / "verdict.md"
    text = verdict.read_text(errors="replace") if verdict.is_file() else ""
    cited = cited_in(rows, text)
    state.framework_cited = "verdict.md" if cited else "the latest records"
    use = cited or [r for r in state.latest if passed(r)]
    state.framework_spread = framework.spread(use)


def _dossier_point(r: Row) -> tuple:
    """The point of a record as the dossier's tables take "the latest record of a point":
    its link, tier and :func:`dossier.evidence.point_key`, within one table group (estimated
    or not, projection model, scope, workload class, landing spot: ``evidence.groups``)."""
    return (r["link"], r["tier"], bool(r.get("estimated")), model_of(r), scope_of(r),
            workload_class(r), spot_of(r), *point_key(r))


def evidence_rows(st: study_mod.Study, active: list[Row], cited: set[str]) -> list[Row]:
    """The records the dossier shows as evidence, whose staleness its record health
    counts: the latest passing record of each point (:func:`_dossier_point`; the one rule,
    ``results.query.passed``; a card run whose identity is unverified is in no table), a
    failed candidate the author cites shown in its place as a negative result, the baseline
    each engine-run candidate is paired with (the same bitstream, ``query.ran_on``, which
    two runs of one point on two bitstreams do not share) and the rows of the study's
    declared tables (``[[dossier.tables]]``, which prefer a clean record of a point to a
    later dirty one); and every sequencer program run, scenario run and card run of
    another design, which have tables of their own (failed ones too). ``active``: the
    study's active records; ``cited``: ids of failed runs the author cites."""
    from agentsparse.dossier.evidence import identity_unverified
    from agentsparse.results.query import _params_key, clock_of, kind_of, profile_of, ran_on

    shown: dict[tuple, Row] = {}
    bases: dict[tuple, Row] = {}
    passing: list[Row] = []
    own = [r for r in active if not is_foreign(r) and not is_call_path_run(r)]

    def pair(r: Row) -> tuple:  # results.query.vs_baseline's point, per unit
        return (r.get("unit"), r.get("link"), r.get("harness"), r.get("workload"), r["tier"],
                _params_key(r), clock_of(r), kind_of(r), profile_of(r), ran_on(r))

    for r in sorted(own, key=when):
        ok = passed(r) and not identity_unverified(r)
        if ok and not is_mutation(r):
            passing.append(r)
            if r.get("role") == "baseline" and ran_on(r):
                bases[pair(r)] = r
        if ok or (r["id"] in cited and r.get("role") == "candidate"
                  and not is_mutation(r)):
            shown[_dossier_point(r)] = r
    out = {r["id"]: r for r in shown.values()}
    # their own tables (Builder.program_section, scenario_section, foreign_section)
    out.update({r["id"]: r for r in active if is_foreign(r) or is_call_path_run(r)})
    for r in list(out.values()):
        b = bases.get(pair(r)) if r.get("role") == "candidate" and ran_on(r) else None
        if b is not None:
            out.setdefault(b["id"], b)
    try:
        import dataclasses

        from agentsparse.dossier import declared

        by_id = {r["id"]: r for r in passing}
        for spec in declared.config(st.raw).tables:
            table = declared.build_table(dataclasses.replace(spec, max_rows=10**9), passing)
            for row in table.rows:
                out.update({i: by_id[i] for i in row.ids if i in by_id and i not in out})
    except Exception:  # noqa: BLE001 - a table the dossier refuses: asp dossier says why
        pass
    return list(out.values())


def _read_depends(state: State, st: study_mod.Study) -> None:
    from agentsparse.flow import depends

    try:
        found = depends.check(st.root, depends.declared(st.raw))
    except depends.DependsError as exc:
        found = [depends.Finding("study.toml", "mismatch", str(exc))]
    state.depends = [f for f in found if f.kind != "ok"]
    from agentsparse.kernel import units

    state.kernel_units, state.kernel_problems = units.report(st.root, st.raw)


def _ports_otherwise(rows: list[Row], declared: tuple[float, float]) -> list[Row]:
    """The latest ok ``synth_fpga`` / ``route_fpga`` record of each point, its
    ``io_delay_ns`` left out of the point (a timed and an untimed run of one design are the
    same question), whose ports were not timed as the study declares (study.md, ``[target]
    io_delay_ns``)."""
    from agentsparse.results.query import (
        IO_PARAM,
        PORT_TIMED_TIERS,
        kind_of,
        ports_timed_otherwise,
    )

    latest: dict[tuple, Row] = {}
    for r in sorted((r for r in rows if r.get("link") == "cost" and r.get("ok")
                     and r["tier"] in PORT_TIMED_TIERS and kind_of(r) == "measurement"),
                    key=when):
        bare = {**r, "params": {k: v for k, v in (r.get("params") or {}).items()
                                if k != IO_PARAM}}
        latest[(r["tier"], *point_key(bare))] = r
    return [r for r in latest.values() if ports_timed_otherwise(r, declared)]


def _system_soft(active: list[Row]) -> list[tuple[Row, list[tuple[str, str, str]]]]:
    """The latest system-check record of each point (link, tier and point: the run judged
    is the workload) whose verdict is soft, with its verdicts. A later plain pass or a
    failure at the point replaces it (a failure is the record health's to show)."""
    from agentsparse.bridge.system.record import is_system_check, soft_verdicts

    latest: dict[tuple, Row] = {}
    for r in sorted((r for r in active if is_system_check(r)), key=when):
        latest[(r["link"], r["tier"], *point_key(r))] = r
    out = [(r, soft_verdicts(r)) for r in latest.values()]
    return sorted(((r, vs) for r, vs in out if vs), key=lambda x: when(x[0]))


def _read_records(state: State, st: study_mod.Study) -> None:
    _read_depends(state, st)
    if not st.records_path.is_file():
        return
    every = results.load(st.root)
    state.n_records = len(every)
    state.n_superseded = len(results.superseded(every))
    active = results.active(every)
    from agentsparse.results import controls as ctl

    try:
        declared_controls = ctl.declared(st.raw)
    except ctl.ControlError as exc:
        declared_controls, state.control_error = {}, str(exc)
    control_rows = [r for r in active if ctl.is_control(r, declared_controls)]
    state.controls = ctl.verdicts(active, declared_controls)  # staleness below
    # a record of a declared negative control (a variant that must fail) is evidence about
    # the checks, as a mutation record is: out of every count and step below
    active = [r for r in active if not ctl.is_control(r, declared_controls)]
    state.system_soft = _system_soft(active)
    # every run that did not pass, by the one rule (results.query.passed), as the dossier's
    # record health counts it: an author's citation makes it a negative result, still failed
    state.failed_runs = [r for r in active if not passed(r)]
    # card runs of other designs (`asp xclbin run`, harness foreign) are not evidence for
    # the study's design: no rung, no question's tier, no failure to discuss (as the
    # dossier, dossier.evidence.is_foreign); counted and said
    # sequencer program runs (asp seq record) likewise: the call path, their own table
    rows = [r for r in active if not is_foreign(r) and not is_call_path_run(r)]
    state.n_foreign = sum(1 for r in active if is_foreign(r))
    state.io_declared = study_mod.io_delay_of(st.target)
    if state.io_declared is not None:
        state.ports_otherwise = _ports_otherwise(rows, state.io_declared)
    latest: dict[tuple, Row] = {}
    seen: dict[tuple, set[str]] = {}
    for r in sorted(rows, key=when):
        key = (r["link"], r["tier"], *point_key(r))
        if passed(r):
            # by kind: a metric only an estimate of the point carried is not hidden by a
            # later measurement (re-running to put the estimate in front would hide it)
            seen.setdefault((*key, bool(r.get("estimated"))), set()).update(
                r.get("metrics", {}))
        latest[key] = r
    state.latest = list(latest.values())
    _framework(state, st, rows)
    asked = {m for q in state.questions for m in q.plan_metrics}
    for key, r in latest.items():
        lost = sorted((seen.get((*key, bool(r.get("estimated"))), set())
                       - set(r.get("metrics", {}))) & asked)
        if lost and passed(r):
            state.shadowed.append((r, lost))
    # the one rule for "did this record pass" (results.query.passed; the dossier's): a cost
    # record that missed timing or DRC, a proof without a verdict or with a counterexample
    # failed whatever its ok says
    ok = [r for r in state.latest if passed(r) or is_mutation(r)]
    # a proof without a verdict has a step of its own (the budget it ran under)
    failed = [r for r in state.latest if not passed(r) and not is_mutation(r)
              and record_verdict(r) != "unknown"]
    # a failed run whose id the author cites is a negative result on record, not an
    # open failure (a timing miss is evidence that the design is too slow)
    prose = " ".join((st.root / f).read_text() for f in ("decisions.md", "verdict.md")
                     if (st.root / f).is_file())
    cited = {r["id"] for r in cited_in([r for r in rows if not passed(r)
                                        and not is_mutation(r)], prose)}
    state.failed = [r for r in failed if r["id"] not in cited]
    state.negative = [r for r in state.failed_runs if r["id"] in cited]
    state.failed_tiers = {(r["link"], r["tier"]) for r in failed}
    # an imported evaluation whose injector tree was modified is as untraceable as a
    # record of a modified study tree (tools.injector_dirty, results/importer)
    state.dirty = [r for r in state.latest if (r.get("source") or {}).get("dirty")
                   or str((r.get("tools") or {}).get("injector_dirty", "")).lower() == "true"]
    golden = [r for r in state.latest if r["link"] == "function" and r["tier"] == "model"
              and r["role"] == "candidate" and "passed" in (r.get("metrics") or {})]
    if golden:
        state.golden_skips = golden_skips(max(golden, key=when))
    base: dict[str, set[str]] = {}
    # an engine run of another revision of the unit (unit_matches_study false) is no rung
    # of this design's ladder and no evidence tier of a question (it is listed as stale)
    for r in ok:
        if ran_other_design(r):
            continue
        if r["role"] == "candidate" and (not state.params or at_point(r, state.params)):
            base.setdefault(r["link"], set()).add(r["tier"])
    state.base_tiers = {k: sorted(v, key=rank) for k, v in base.items()}
    baselines = {_pair_key(r) for r in ok if r["role"] == "baseline"}
    # a baseline that missed timing at the point is its answer there, a negative result:
    # the candidate is paired with it (no ratio), not asked for again (2026-11-29)
    baselines |= {_pair_key(r) for r in state.latest
                  if r["role"] == "baseline" and timing_miss(r)}
    # an asp fit record measures the kernel with its shell: a check before a link, no
    # candidate a baseline is run beside
    state.unpaired = [r for r in ok if r["role"] == "candidate" and not is_mutation(r)
                      and r["link"] in ("cost", "behaviour") and _pair_key(r) not in baselines
                      and not (r.get("tools") or {}).get("fit")]
    speed = {"cycles_per_elem", "latency_cycles", "cycles"}
    has_cost = any(r["link"] == "cost" for r in ok)
    has_speed = any(speed & set(r.get("metrics", {})) and rank(r["tier"]) >= rank("sim_c")
                    for r in ok if r["link"] in ("function", "behaviour"))
    state.cost_without_speed = has_cost and not has_speed
    every_ok = [r for r in rows if passed(r) and not ran_other_design(r)]
    # a cost question may name the throughput of its point, which a simulation record
    # carries: a metric counts as known when any record carries it
    carried = {m for r in every_ok for m in r.get("metrics", {})}
    for q in state.questions:
        links = {lk for lk, _ in q.pairs} or {q.link}
        mine = [r for r in every_ok if r["link"] in links]
        q.evidence_tiers = sorted({r["tier"] for r in mine}, key=rank)
        if mine:
            q.unknown_metrics = [m for m in q.plan_metrics if m not in carried]
            have = {(r["link"], r["tier"]) for r in mine}
            q.awaiting_tiers = list(dict.fromkeys(t for lk, t in q.pairs
                                                  if t and (lk, t) not in have))
            ran = {(r["link"], r["tier"]) for r in rows if r["link"] in links}
            q.awaiting_failed = [t for t in q.awaiting_tiers
                                 if any((lk, t) in ran for lk in links)]
        stalled = any(r.get("harness") == "stall" for r in rows)  # any run, passed or not
        if HANG_METRIC in q.plan_metrics and not stalled:
            q.needs_stall = True
            q.unknown_metrics = [m for m in q.unknown_metrics if m != HANG_METRIC]
    if state.is_repo and state.head:
        from agentsparse.dossier import staleness

        # a projection citing a record retracted proper is stale; one citing a record
        # superseded by a later design revision is told so, with the revision
        from agentsparse.results.retracts import SUPERSEDED_BY

        sup = {rid: str((by[-1].get("tools") or {}).get(SUPERSEDED_BY, "?"))
               for rid, by in results.superseded(every).items()}  # as the dossier's
        check = staleness.Checker(st.root, every, set(results.withdrawn(every)),
                                  superseded=sup)
        # the dossier's rules (Builder._staleness): every record it shows is checked, those
        # of HEAD too (a cited record retracted or superseded, package HDL, the unit that
        # ran and the law its spec means now do not depend on a diff of the study); a
        # record whose commit cannot be read (none, or not in the history) is unknown, not
        # fresh; one stale only by a package property or checker file is said as such
        try:
            for r in evidence_rows(st, active, cited):
                f = check.check(r)
                if f.unknown:
                    state.unknown.append(r)
                    continue
                if not f.stale:
                    continue
                if staleness.cause(f) == staleness.CAUSE_CHECKER:
                    what, kind = f.real[0]
                    state.stale_checker.append((r, f"{what}: {kind}"))
                    continue
                real = []
                for what, kind in f.real:
                    if kind.startswith(staleness.SUPERSEDED + " "):
                        sid = what.removeprefix("record ")
                        state.cites_superseded.append(
                            (r, sid, kind[len(staleness.SUPERSEDED) + 1:]))
                        if sid in check.by_id:
                            state.superseded_rows[sid] = check.by_id[sid]
                    else:
                        real.append((what, kind))
                if real:
                    what, kind = real[0]
                    state.stale.append((r, f"{what}: {kind}"))
            # a control caught only on records that may no longer describe the design is
            # not shown to be caught now (results.controls: "stale")
            stale_controls = {r["id"] for r in ctl.latest_rows(control_rows, declared_controls)
                              if check.check(r).stale}
            if stale_controls:
                state.controls = ctl.verdicts(control_rows + active, declared_controls,
                                              stale_controls)
        finally:
            check.close()


def _check_state(state: State, st: study_mod.Study) -> None:
    """The contract's state inventory evaluated at the latest cost records of the unit."""
    if state.boundary is None:
        return
    from agentsparse.dossier import boundary, tradeoff

    raw_units = (st.raw.get("study") or {}).get("units")
    units = [str(u) for u in raw_units] if isinstance(raw_units, list) and raw_units else [st.top]
    mod_set = set(state.modules)
    chk = boundary.check(state.boundary, [r for r in state.latest if passed(r)],
                         lambda r: any(tradeoff.is_top_level(r, u, mod_set) for u in units))
    state.state_problems = list(state.boundary.problems) + chk.problems
    state.state_problems += [pt.error for pt in chk.points if pt.error]
    state.state_problems = list(dict.fromkeys(state.state_problems))
    state.state_questions = [re.sub(r"\{rec:[^}]*?-?([0-9a-f]{6})\}", r"\1", pt.question)
                             for pt in chk.questions]


# --- the whole state ----------------------------------------------------------------------


def read(start: str | Path | None = None, *, lint: bool = True) -> State:
    """Read the study at or above ``start``. A directory that is not a study gives a
    State with ``study=None`` and ``error`` saying why."""
    try:
        st = study_mod.load(start)
    except study_mod.StudyError as exc:
        return State(root=Path(start or Path.cwd()).resolve(), study=None, error=str(exc))
    root = st.root
    state = State(root=root, study=st, harness=str(st.harness.get("name", "none")))
    try:
        state.authorization = authorization_mode()
    except ValueError as exc:
        state.authorization = "invalid"
        state.authorization_error = str(exc)

    top = _git(root, "rev-parse", "--show-toplevel")
    state.is_repo = top is not None and Path(top.strip()).resolve() == root.resolve()
    if state.is_repo:
        state.head = (_git(root, "rev-parse", "--short", "HEAD") or "").strip()
        status = _git(root, "status", "--porcelain", "--untracked-files=all") or ""
        state.changed = [ln[3:] for ln in status.splitlines() if ln.strip()]

    try:
        state.params = study_mod.params(root)
    except Exception as exc:  # a broken config.py is a state too (golden step fails)
        state.error = f"model/config.py: {exc}"

    brief = docs.read(root / "brief.md")
    state.brief = {f: brief_field(brief, f) for f in BRIEF_FIELDS}
    if state.brief["limits"] == "written":
        state.stop_tier, state.stop_text, state.phase, state.final_tier = phase_tiers(
            brief.section("limits") or "", st.flavor)
        state.no_vivado = vivado_excluded(brief.section("limits") or "")
        if state.no_vivado and state.stop_tier in VIVADO_STOPS:
            state.vivado_conflict, state.no_vivado = state.no_vivado, ""

    contract = docs.read(root / "contract.md")
    state.contract_exists = contract.exists
    if contract.exists:
        cs = docs.contract_state(contract)
        state.contract_state, state.contract_line = cs.state, cs.line
        state.contract_missing = [s for s in CONTRACT_SECTIONS if not contract.written(s)]
        state.planned_modules = planned_modules(contract)
        state.boundary = docs.boundary_state(contract)
        state.ignored_keys = ignored_keys(contract)
    plan = docs.evidence_plan(contract, TIER_ORDER) if contract.exists else {}
    unreadable = docs.plan_unreadable(contract, TIER_ORDER) if contract.exists else {}
    decided = docs.answers(docs.read(root / "decisions.md"))
    verdict = docs.answers(docs.read(root / "verdict.md"))
    written = {**decided, **verdict}
    state.answer_sections = [*decided.items(), *verdict.items()]
    for n, text in enumerate(docs.questions(brief), 1):
        entry = plan.get(n)
        # no guessed link: a link read from the question's words beside real state reads
        # as a judgement (asp next names the link once the plan entry exists)
        link = entry.link if entry and entry.link else None
        answer = written.get(n, "")
        q = Question(n, text, link, not (entry and entry.link), entry.tier if entry else None,
                     answered=bool(answer), answer_cites=bool(docs.ID_TOKEN.search(answer)))
        state.questions.append(q)
        if entry is None:
            state.plan_missing.append(n)
            if n in unreadable:
                state.plan_unreadable[n] = unreadable[n]
        else:
            if not entry.link:  # a Q<n>: entry with no pair: unreadable, as the dossier says
                state.plan_unreadable[n] = docs.NO_PAIR
            q.pairs = list(entry.pairs)
            q.misfits = [(lk, t) for lk, t in entry.pairs
                         if t is not None and t not in LINK_TIERS.get(lk, (t,))]
            q.plan_metrics = plan_metrics(entry.text)
            if state.params:
                q.plan_points = docs.plan_where(entry.text, set(state.params))
    planned = [t for q in state.questions for _, t in q.pairs if t]
    state.no_hardware = bool(state.questions) and not state.plan_missing and (
        (bool(planned) and all(t in NO_HARDWARE_TIERS for t in planned))
        or (bool(state.phase) and state.stop_tier in NO_HARDWARE_TIERS))
    state.verdict_exists = (root / "verdict.md").is_file()

    state.worked_example = worked_example(root, state.planned_modules)
    if st.top in WORKED_EXAMPLE_TOPS and not state.worked_example:
        state.worked_example = [f"study.toml [study] top = {st.top!r}"]
    from agentsparse import lint as lint_mod

    try:
        headers = lint_mod.headers(root)
    except Exception:  # an unparsable file: lint (below, or asp lint) says which
        headers = {}
    state.modules = sorted(headers)
    # modules (hls: stages) whose header is in a worked-example file still present
    state.example_modules = sorted(m for m, h in headers.items()
                                   if isinstance(h, dict) and h.get("file")
                                   in state.worked_example)
    if st.flavor == "hls":
        state.hls_parts = hls_parts(root, st.top)
    example_modules = {p.rsplit("/", 1)[-1].rsplit(".", 1)[0] for p in state.worked_example}
    own_modules = [m for m in state.modules if m not in example_modules]
    if state.harness in ("memory-path", "stream", "mem-ctrl", "operator"):
        # each harness's `asp harness init` writes [harness] unit
        state.harness_ready = bool(st.harness.get("unit"))
    elif state.harness == "replay":
        # init writes [harness] cell; a study that already has its own cells (written
        # before the starter existed, run with --cell) has nothing left for the starter
        state.harness_ready = bool(st.harness.get("cell")) or bool(own_modules)
    elif state.harness == "kernel-slot":
        state.harness_ready = bool(st.seam)
    if lint:
        try:
            report = lint_mod.lint_study(root)
            state.lint_ok = report.ok
            state.lint_violations = len(report.unwaived)
            if report.unwaived:
                state.lint_first = report.unwaived[0].format()
        except Exception as exc:  # lint must not stop the advice; say it could not run
            state.lint_ok, state.lint_first = False, f"lint could not run: {exc}"
            state.lint_violations = 1

    state.baseline_declared = bool(st.baseline_params) or str(
        st.harness.get("baseline", "none")) != "none"
    _read_records(state, st)
    _check_state(state, st)

    dossier = root / "dossier.md"
    if dossier.is_file():
        state.dossier, state.dossier_changed, state.dossier_exact = dossier_state(root, dossier)
    return state


def dossier_state(root: Path, dossier: Path) -> tuple[str, list[str], bool]:
    """(``current`` or ``stale``, the inputs that changed, whether the answer is exact).

    Exact over the inputs it lists: the fingerprint ``asp dossier`` wrote into ``dossier``
    (:mod:`agentsparse.dossier.inputs`: records, verdict, brief, contract, decisions,
    study.toml) compared with the files as they are now; ``model/config.py`` and the module
    headers are not covered. A dossier without a readable fingerprint (written before
    fingerprints, or damaged) is judged by file times over the same inputs (stale when one
    is newer than the dossier), which a checkout scrambles (a fresh clone writes every file
    at checkout time, in no useful order); regenerating it once makes the answer exact."""
    from agentsparse.dossier import inputs as dossier_inputs

    changed = dossier_inputs.changed(root, dossier)
    if changed is not None:
        return ("stale" if changed else "current"), changed, True
    files = [root / name for name in dossier_inputs.INPUTS]
    newest = max((p.stat().st_mtime for p in files if p.is_file()), default=0.0)
    return ("current" if dossier.stat().st_mtime >= newest else "stale"), [], False
