"""From a study's state to an ordered list of steps (``asp next``).

The order is the study's operating procedure (the template's ``AGENTS.md``): brief,
contract and its approval, the harness's starter, golden model and modules, a clean tree,
evidence from the cheapest tier up to the brief's stop tier, baselines beside candidates,
written answers, the dossier and its review. A step that a later phase depends on (the brief, the
contract, the approval gate) is *blocking*: nothing after it is listed, because doing
it first is the point.
"""

from __future__ import annotations

import re
import shlex
import sys
from dataclasses import asdict, dataclass, field
from typing import Any

from agentsparse.dossier.evidence import is_call_path_run, is_foreign, is_mutation
from agentsparse.project.tiers import TIER_NAMES, ladder_rank, rank

from .state import (
    BRIEF_REQUIRED,
    CONTRACT_SECTIONS,
    LINK_TIERS,
    NO_HARDWARE_TIERS,
    WORKED_EXAMPLE,
    WORKED_EXAMPLE_MODULES,
    Question,
    State,
    is_agreement_test,
    library_cells,
    other_units,
    plan_present,
    unverified_units,
)

# The skills a step may name: served by the package (`asp skill show <name>`, guide/skills.py;
# a test checks that each exists there).
SKILLS = ("study-brief", "study-contract", "new-module", "harness-fit", "evidence-ladder",
          "study-review")

# Harnesses whose behaviour records come from `asp harness sim` (it dispatches on
# study.toml [harness] name and runs the harness baseline beside the unit).
SIM_HARNESSES = ("memory-path", "stream", "mem-ctrl", "operator")
HARNESSES = ("memory-path", "stream", "operator", "mem-ctrl", "replay")
# An operator card session takes the card lock itself: an outer flock of the same file
# waits on itself (harness/operator/README.md, "The card lock").
OPERATOR_CARD = ("asp deploy build && asp deploy run   (not inside flock: the session takes "
                 "the card lock itself)")

# Tiers that need a human go-ahead (contracts/brief.md, "Human gates") or a GPU.
GATED = {"fpga": "a bitstream build and card run need the researcher's go-ahead",
         "eval": "a model evaluation needs a GPU and the brief's permission"}
# An injector evaluation outside the replay harness: the result documents of a sweep go
# into the study's records in one idempotent import of their directory.
EVAL_COMMAND = ("tmi eval -m MODEL -t TASK --spec SPEC.json ... --output-dir DIR   (the "
                "injector's environment), then asp results import DIR")


@dataclass
class Step:
    phase: str  # brief, contract, gate, golden, modules, harness, function, cost, ...
    title: str
    why: str
    commands: list[str] = field(default_factory=list)
    skill: str = ""  # .claude/skills/<name>/SKILL.md in the study
    gate: str = ""  # who must act: "researcher" for a human gate
    blocking: bool = False

    def __post_init__(self) -> None:
        if self.skill and self.skill not in SKILLS:
            raise ValueError(f"unknown skill {self.skill!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sim(state: State) -> str:
    """The bit-exact simulation tier: sim_rtl, also for an hls study whose generated RTL
    runs in a wrapper (flow.hls); cosim for one without."""
    if state.flavor != "hls":
        return "sim_rtl"
    from agentsparse.flow.hls import has_rtl_view

    return "sim_rtl" if state.study is not None and has_rtl_view(state.study.root) else "cosim"


def _has_descriptors(state: State) -> bool:
    """Every unit of an operator study has its descriptor ``model/<unit>.py`` (what the
    kernel-level ``asp harness sim`` needs)."""
    st = state.study
    raw = (st.raw.get("study") or {}).get("units") if st is not None else None
    names = raw if isinstance(raw, list) and raw else [st.top] if st is not None else []
    spec = (st.harness.get("operator") or {}) if st is not None else {}
    return all((state.root / str((spec.get(u) or {}).get("descriptor")
                                 or f"model/{u}.py").partition(":")[0]).is_file()
               for u in names)


def _fit_step(state: State) -> Step | None:
    """Before the link of a large unit: ``asp fit`` (``asp deploy build`` refuses without
    its record; flow/fit.py, docs/fit.md). None for a small unit or one fitted at the point
    the study builds (its base point, as ``asp deploy build`` without ``--set`` does), and
    outside the harnesses whose kernel ``asp fit`` builds (``fit.FIT_HARNESSES``: the
    operator kernel; it refuses a stream or memory-path study)."""
    from agentsparse.flow import fit
    from agentsparse.flow import params as flow_params

    if state.study is None or state.harness not in fit.FIT_HARNESSES:
        return None

    try:
        point = fit.build_point(state.root, flow_params.effective(state.root, {}))
    except (flow_params.ParamError, OSError):
        point = None
    s = fit.status(state.root, state.study.top, point)
    if not s["large"] or s["fit"] is not None:
        return None
    loose = s.get("unverdicted")
    if loose:  # a fit ran and gave no verdict: say so, not "fit missing"
        call = (loose.get("tools") or {}).get("fit_call") or "no verdict"
        return Step("cost", "Fit the kernel: no fit verdict yet",
                    f"the last asp fit of {state.study.top} ({loose.get('id')}) gave no "
                    f"verdict ({call}): it is no evidence of a fit, and asp deploy build "
                    "refuses the link until a fit has one. Give it the budget it needs "
                    "(--budget-min) or fix what the record's note names.",
                    ["asp fit"], skill="evidence-ladder")
    return Step("cost", "Fit the kernel before the link",
                f"{state.study.top} synthesized at {s['lut']:,} LUT (threshold "
                f"{s['threshold']:,}): out-of-context timing is no bound for a unit this size "
                f"in a shell ({fit.large_links_note()}). asp fit places and routes the kernel "
                "in the platform's region in tens of minutes and records routability, "
                "congestion and a clock at route_fpga; asp deploy build refuses a large unit "
                "without that record (--no-fit-check overrides).",
                ["asp fit"], skill="evidence-ladder")


def command_for(link: str, tier: str, state: State) -> str:
    """The command that produces a ``link`` record at ``tier`` in this study."""
    h = state.harness
    if h == "replay" and link in ("function", "cost"):
        through = {"model": "model", "sim_rtl": "sim", "synth_fpga": "synth",
                   "route_fpga": "impl", "synth_asic": "asic", "route_asic": "asic-route"}
        return f"asp replay run --through {through.get(tier, 'synth')}"
    if link == "accuracy" or tier == "eval":
        return "asp replay eval" if h == "replay" else EVAL_COMMAND
    if link == "behaviour":
        if h == "mem-ctrl" and tier == "fpga":
            return "(mem-ctrl has no card path: its behaviour tier is sim_rtl)"
        if tier == "fpga":
            return OPERATOR_CARD if h == "operator" else "asp deploy build && asp deploy run"
        if h == "operator" and state.study is not None and not _has_descriptors(state):
            # a unit with its own top testbench but no runtime descriptor (SIGNATURE):
            # its testbench measures the traffic in the harness's unit environment
            return ("asp harness sim --level unit   (each unit's top testbench on the card "
                    "memory model; report_traffic in tb/<unit>/)")
        if h in SIM_HARNESSES:
            return "asp harness sim"
        if h == "replay":
            return "(the replay harness records function, cost and accuracy: see harness-fit)"
        return "(no harness yet: see harness-fit)"
    if link == "projection" or tier == "projection":
        return "asp project list && asp project <model> --describe"
    return {
        "model": "asp regress --through golden",
        "est_fpga": ("asp synth --est   (the yosys estimate alone, no vendor tool; "
                     "asp regress --through est_fpga: the whole regression up to it)"
                     if state.flavor != "hls" else
                     "(the hls flavor has no rung that stops at the yosys estimate: its "
                     "est_fpga record comes with `asp regress --through synth_fpga`, which "
                     "runs Vivado)"
                     if state.stop_tier and ladder_rank(state.stop_tier) < ladder_rank(
                         "synth_fpga") else
                     "asp regress --through synth_fpga   (the yosys estimate, then Vivado)"),
        "est_hls": "asp regress --through hls   (Vitis csynth's estimate; hls flavor)",
        "sim_c": "asp regress --through sim_c",
        "sim_rtl": "asp regress --through sim_rtl",
        "cosim": "asp regress --through cosim",
        "synth_fpga": "asp regress --through synth_fpga",
        "route_fpga": "asp synth --impl",
        "sim_gate": "asp gls",
        "formal": "asp prove   (one formal record per verdict; budgets: study.toml [prove])",
        "synth_asic": "asp asic",
        "route_asic": "asp asic --route",
        "fpga": "asp deploy build && asp deploy run",
    }.get(tier, "asp regress")


# Tiers off the hardware ladder the brief's stop tier limits: a model evaluation on the GPU
# (its own authorization, AGENTS.md rule 6) and a projection (arithmetic on recorded
# coefficients). TIER_ORDER puts them after the card, but "eval above route_asic" is no
# breach of a hardware stop tier.
OFF_LADDER = frozenset({"eval", "projection"})


# The words that settle "no baseline the tools can produce" for a harness study's cost
# record: in the cost question's own `## Answer:` section, beside the record's id.
NO_COST_BASELINE = "no same-tier cost baseline"


def _cost_questions(state: State) -> list[int]:
    return [q.n for q in state.questions
            if q.link == "cost" or any(lk == "cost" for lk, _ in q.pairs)]


def _baseline_settled(state: State, rec: dict[str, Any]) -> bool:
    """The author stated it, deliberately: the `## Answer:` section (decisions.md or
    verdict.md) of a question whose plan asks for cost cites ``rec`` (its id or the id's
    last part) and says "no same-tier cost baseline" (:data:`NO_COST_BASELINE`). Another
    answer that names a baseline beside the record settles nothing."""
    short = str(rec["id"]).rsplit("-", 1)[-1]
    cite = re.compile(rf"(?<![0-9a-f]){re.escape(short)}(?![0-9a-f])")
    cost = set(_cost_questions(state))
    return any(n in cost and cite.search(t) and NO_COST_BASELINE in " ".join(t.lower().split())
               for n, t in state.answer_sections)


# the tiers whose step runs Vivado (bounds.vendor_tier): none is within a brief whose
# Limits exclude it (state.no_vivado), whatever its stop tier
# (sim_gate is not one: asp gls simulates the yosys netlist where Vivado is absent)
VIVADO_TIERS = frozenset({"synth_fpga", "route_fpga", "fpga"})


def declares_cosim(state: State) -> bool:
    """An hls study whose study.toml has a ``[cosim]`` section: its default regression
    runs the co-simulation (flow/regress.py ``planned``), and asp next offers it."""
    study = getattr(state, "study", None)
    return state.flavor == "hls" and study is not None and "cosim" in (study.raw or {})


def declares_stall(state: State) -> bool:
    """An hls study whose study.toml has a ``[stall]`` section: its regression runs the
    stall step (flow/regress.py ``planned``), so a command kept below Vivado still reaches
    it (guide.bounds ``stall``)."""
    study = getattr(state, "study", None)
    return state.flavor == "hls" and study is not None and "stall" in (study.raw or {})


def _within(state: State, tier: str) -> bool:
    if state.no_vivado and tier in VIVADO_TIERS:
        return False
    if tier in OFF_LADDER and state.stop_tier not in OFF_LADDER:
        return True
    return state.stop_tier is None or ladder_rank(tier) <= ladder_rank(state.stop_tier)


def _ids(rows: list[dict[str, Any]], n: int = 4) -> str:
    text = ", ".join(str(r["id"]).rsplit("-", 1)[-1] for r in rows[:n])
    return text + (" ..." if len(rows) > n else "")


def _before_hardware(state: State) -> list[Step]:
    """Brief, contract, approval. Each of these blocks everything after it."""
    if state.study is None:
        return [Step("brief", "This is not a study", state.error or "no study.toml here",
                     ["asp new <dir> --flavor rtl", "asp -C <study dir> next"],
                     blocking=True)]
    if not state.brief_complete:
        empty = [f for f, s in state.brief.items() if s != "written"
                 and (f in BRIEF_REQUIRED or s == "empty")]
        return [Step("brief", "Fill brief.md with the researcher: " + ", ".join(empty),
                     "Everything after the brief is built from it. Unit, Questions and "
                     "Limits must say something; Landing spot, Workload and Baseline may "
                     "say 'unknown' but must not be left as the template's guidance.",
                     ["asp next   (again, once brief.md is written)"], skill="study-brief",
                     gate="researcher", blocking=True)]
    if state.stop_tier is None:
        return [Step("brief", "Say in brief.md Limits which tier to stop at",
                     "Limits names no evidence tier, so nobody can tell when the study is "
                     "done. Write it as a tier name in backticks, e.g. 'Stop at "
                     "`synth_fpga`; no card'.", skill="study-brief", blocking=True)]
    if not state.contract_exists or state.contract_missing or state.plan_missing:
        what = []
        if state.contract_missing:
            what.append("sections not written: " + ", ".join(state.contract_missing))
        absent = [n for n in state.plan_missing if n not in state.plan_unreadable]
        if absent:
            what.append("evidence plan has no entry for " + ", ".join(f"Q{n}" for n in absent))
        for n, why in sorted(state.plan_unreadable.items()):  # the dossier's wording
            what.append(f"Q{n}: plan entry unreadable: {why}")
        from agentsparse.harness.describe import PACKAGES

        # the harness constrains the Interface section, and its starter comes after the
        # contract: its ports and parameters are read first
        first = ([f"asp harness describe {state.harness}   (its ports, parameters and "
                  "baseline: write the Interface section against them)"]
                 if state.harness in PACKAGES else [])
        return [Step("contract", "Write contract.md (Status: draft)",
                     "; ".join(what) or "contract.md is missing. No hardware is written "
                     "before the contract is approved (contracts/brief.md).", first,
                     skill="study-contract", blocking=True)]
    if state.authorization_error:
        return [Step("contract", "Fix site authorization setting",
                     state.authorization_error, blocking=True)]
    if state.contract_state in ("unclear", "missing"):
        return [Step("contract", "Fix the contract's Status line",
                     f"'{state.contract_line or 'no Status line'}' is not one of draft, "
                     "approved, approved-by-agent (contracts/brief.md), so the gate "
                     "cannot be read.", skill="study-contract", blocking=True)]
    if state.contract_state == "draft":
        if state.authorization == "interactive":
            return [Step("gate", "Ask the researcher to approve contract.md",
                         "Interactive authorization mode (the default; `site.json` "
                         "`authorization` / `$ASP_AUTH_MODE`): no hardware before human "
                         "approval. Show them "
                         "the restatement's worked example"
                         + (", the boundary and state section" if state.boundary else "")
                         + " and the invented assumptions; they set 'Status: **approved** "
                         "(date, by whom)'. (`approved-by-agent` does not pass this gate in "
                         "interactive mode; a site that delegates approval to the agent "
                         "sets `\"authorization\": \"autonomous\"` in site.json, or "
                         "`ASP_AUTH_MODE=autonomous`.)",
                         gate="researcher", blocking=True)]
        return [Step("gate", "Ask the researcher to approve contract.md",
                     "Human gate: no hardware before approval. Show them the restatement's "
                     "worked example and the invented assumptions. They set 'Status: "
                     "**approved** (date, by whom)'. Only if they cannot be reached and "
                     "the brief allows it: 'Status: **approved-by-agent** (date, reason)', "
                     "which the dossier reports as a pending gate.",
                     gate="researcher", blocking=True)]
    if state.contract_state == "approved-by-agent" and state.authorization == "interactive":
        return [Step("contract", "Ask the researcher to approve contract.md (interactive mode)",
                     "Site authorization is `interactive` (the default; `site.json` "
                     "`authorization` or `$ASP_AUTH_MODE`): `Status: approved-by-agent` "
                     "does not pass the "
                     "pre-RTL gate. Have the researcher review `contract.md` and set "
                     "'Status: **approved** (date, by whom)' before any more hardware. A "
                     "site that delegates approval to the agent sets `\"authorization\": "
                     "\"autonomous\"` in site.json, or `ASP_AUTH_MODE=autonomous`.",
                     skill="study-contract", gate="researcher", blocking=True)]
    return []


# Harnesses whose `asp harness init` removes the template's unmodified worked example
# (harness/cli.py drop_worked_example; the replay and operator starters): not mem-ctrl.
STARTERS_DROP_EXAMPLE = ("memory-path", "stream", "replay", "operator")


def _hardware(state: State) -> list[Step]:
    out: list[Step] = []
    if state.no_hardware:
        # a phase whose evidence is the golden model and the model evaluation: the
        # harness starter and the module plan wait for the phase that writes hardware
        pass
    elif not state.harness_ready and state.harness == "kernel-slot":
        out.append(Step("harness", "Describe the kernel-slot seam",
                        "study.toml names the kernel-slot harness but has no [seam] section "
                        "(manifest, slot), so the seam check has nothing to check. It has no "
                        "starter (asp harness init covers " + ", ".join(HARNESSES) + ").",
                        skill="harness-fit"))
    elif not state.harness_ready:
        out.append(Step("harness", f"Give the {state.harness} study its starter",
                        "study.toml names a harness but its starter is not in place. The "
                        "harness fixes the unit's ports and widths, so do this before "
                        "writing the unit's RTL.",
                        ["asp harness init"], skill="harness-fit"))
    behaviour = [q for q in state.questions
                 if any(lk == "behaviour" for lk, _ in q.pairs) or q.link == "behaviour"]
    if behaviour and state.harness == "none" and not state.no_hardware:
        out.append(Step("harness", "Choose a harness for the behaviour question(s)",
                        "Q" + ", Q".join(str(q.n) for q in behaviour) + " ask about "
                        "behaviour against a baseline, which needs the unit in a harness. "
                        "Pick it with the harness-fit skill (memory-path: the unit reads "
                        "memory; stream: a producer-to-consumer stage; operator: called from "
                        "a model with resident operands; mem-ctrl: inside the memory "
                        "controller; replay: an arithmetic cell), then give it its starter, "
                        "which sets [harness] in study.toml.",
                        ["asp harness init --harness NAME [UNIT]   (NAME: "
                         + " | ".join(HARNESSES) + ")"], skill="harness-fit"))
    present = plan_present(state)
    # names a declared unit of another study would provide but that are not verified at
    # its pin: not present, and not modules to write here either (the units step says why)
    elsewhere = set(unverified_units(state))
    missing = [] if state.no_hardware else [m for m in state.planned_modules
                                            if m not in present and m not in elsewhere]
    if state.worked_example:
        files = [p for p in state.worked_example if not p.startswith("study.toml")]
        flagged = {p.rsplit("/", 1)[-1].rsplit(".", 1)[0] for p in files}
        tbs = [f"tb/{m}" for m in WORKED_EXAMPLE_MODULES
               if m in flagged and (state.root / "tb" / m).is_dir()]
        # the starters of these harnesses remove the unmodified example themselves: while
        # their init is pending (listed above), a git rm would be done twice
        by_init = not state.harness_ready and state.harness in STARTERS_DROP_EXAMPLE
        cmds = ["git rm -r " + " ".join(files + tbs)] if (files or tbs) and not by_init \
            else []
        out.append(Step("golden", "Replace the template's worked example",
                        "Still present: " + ", ".join(state.worked_example) + ". While it "
                        "is there, lint and the regression test the example, not your unit. "
                        + ("`asp harness init` (the step above) removes it and sets [study] "
                           "top to your unit; then write your golden model first, then "
                           "each module." if by_init else
                           "Write your golden model first, then each module; remove the "
                           "example's files, its testbenches and its walkthrough sections, "
                           "and set [study] top to your unit."),
                        cmds, skill="new-module"))
    if missing:
        out.append(Step("modules", f"Write module {missing[0]} (golden function first)",
                        "The contract's module plan names " + ", ".join(missing)
                        + " but no hardware file defines it. Order: golden function and "
                        "its test, header, testbench, lint.",
                        ["asp regress --through golden", "asp lint"], skill="new-module"))
    example = {p.rsplit("/", 1)[-1].split(".")[0] for p in WORKED_EXAMPLE} | set(
        state.example_modules)
    extra = [m for m in state.modules if state.planned_modules
             and m not in state.planned_modules and m not in example]
    if extra:
        out.append(Step("modules", "Module(s) outside the contract's module plan: "
                        + ", ".join(extra),
                        "The walkthrough follows the plan. Add them to the plan (and a "
                        "decisions.md entry saying why) or remove them."))
    if state.lint_ok is False:
        out.append(Step("modules", f"Fix lint ({state.lint_violations} violation(s))",
                        f"First: {state.lint_first}. A violation fails asp regress; a "
                        "waiver needs a reason in study.toml and is printed in the dossier.",
                        ["asp lint"], skill="new-module"))
    if state.error:
        out.append(Step("golden", "model/config.py does not load", state.error,
                        ["asp regress --through golden"]))
    return out


def _metric(r: dict[str, Any], name: str) -> Any:
    m = (r.get("metrics") or {}).get(name)
    return m.get("value") if isinstance(m, dict) else m


def _prove_budget_step(unknown: list[dict[str, Any]]) -> Step:
    """Proofs that ended unknown: the budget they ran under and a larger one to try (the
    engine study's nine property files went from 4 proven to 9 with study budgets)."""
    rows = []
    timeout = depth = 0
    for r in sorted(unknown, key=lambda r: str(r.get("unit"))):
        t, d = _metric(r, "timeout_s") or 0, _metric(r, "depth") or 0
        timeout, depth = max(timeout, int(t)), max(depth, int(d))
        rows.append(f"{r.get('unit')} ({int(t)} s, depth {int(d)}, {r['id']})")
    new_t, new_d = max(600, 4 * timeout), max(40, 2 * depth)
    return Step("function", f"{len(unknown)} proof(s) ended unknown: give them a budget",
                "An unknown verdict is no evidence either way; it ran out of time or depth: "
                + "; ".join(rows[:6]) + (" ..." if len(rows) > 6 else "")
                + f". Try a larger budget for the study (study.toml [prove] timeout = "
                f"{new_t}, depth = {new_d}; jobs = N runs files at once) or for one file "
                f"(a `// prove: timeout={new_t} depth={new_d}` line); a counter that only "
                "needs a narrow point proves at it (`// prove: COUNT_W=8`); engine = "
                "\"portfolio\" races pdr against the word-level engines.",
                [f"asp prove {rows and unknown[0].get('unit') or ''} --timeout {new_t} "
                 f"--depth {new_d}".replace("  ", " "), "asp prove -j 4"])


def replacement_command(rec: dict[str, Any] | None) -> str:
    """``asp results table`` narrowed to the point of ``rec`` (unit, link, tier, workload):
    the active records there are what replaced a superseded record."""
    import shlex

    cmd = "asp results table"
    for key in ("unit", "link", "tier", "workload"):
        if rec and rec.get(key):
            cmd += f" --{key} {shlex.quote(str(rec[key]))}"
    return cmd


def _superseded_inputs_step(state: State) -> Step:
    """Projections citing a record superseded by a later design revision (not retracted:
    the record is kept as a comparison, but the projection no longer describes the
    design)."""
    proj, cited, rev = state.cites_superseded[0]
    revs = sorted({v for _, _, v in state.cites_superseded})
    n = len({r["id"] for r, _, _ in state.cites_superseded})
    return Step(
        "projection", f"{n} projection(s) cite records superseded by a later design "
        "revision", f"Projection {_ids([proj])} cites record {cited}, superseded by {rev}"
        + (f" (revisions: {', '.join(revs)})" if len(revs) > 1 else "")
        + ": it is kept as a comparison and is not wrong, but the projection no longer "
        "describes the design. The first command lists the records that replaced it at "
        "that point; re-derive the projection from them, or mark the projection superseded "
        "by the same revision if it is kept as a comparison too.",
        [replacement_command(state.superseded_rows.get(cited)),
         f"asp results supersede {_ids([proj])} --by {rev} --reason '...'"],
        skill="evidence-ladder")


def _framework_steps(state: State, *, late: bool = False) -> list[Step]:
    """The framework under the study (flow.framework): a pin the installed framework does
    not meet, a framework newer than the last passing regression, cited records that ran
    on several framework commits or on an unknown one."""
    from ..flow import framework

    out: list[Step] = []
    if late:  # after the other evidence steps: which framework the cited records ran on
        return _framework_spread(state)
    if state.framework_pin:
        out.append(Step("commit", "The installed framework is not the one this study pins",
                        state.framework_pin + (
                            ". Records are kept, marked off the pin (tools.framework_off_pin)."
                            if state.framework_pin_mode == "warn" else
                            ". Records are refused until they agree."),
                        ["git -C <agentsparse checkout> worktree add <dir> <pinned commit>",
                         # the interpreter asp runs on: the login shell's python may be
                         # another one (AGENTS.md)
                         f"PYTHONPATH=<dir> {shlex.quote(sys.executable)} -m agentsparse.cli "
                         "regress ..."]))
    d = state.framework_drift
    if d and not d.get("unknown"):  # an unknown commit is said in the header, not a move
        last = d["last"]
        out.append(Step("function", "The framework moved since the last passing regression",
                        " ".join(framework.drift_lines(d)) + ". A framework change can "
                        "break a study's regression (a new live check, a changed library "
                        "cell) without any record saying so: run the regression again "
                        "(no record needed) before trusting new runs.",
                        [f"asp regress --through {last['through']} --no-record --keep-going"]))
    return out


def _framework_spread(state: State) -> list[Step]:
    from ..flow import framework

    out: list[Step] = []
    sp = state.framework_spread
    if sp and not state.framework_known and not sp["commits"]:
        return out  # no commit anywhere, the installed one's included: the header says why
    text = framework.spread_text(sp) if sp else ""
    if text:
        out.append(Step("cost", f"The evidence of {state.framework_cited} ran on more than "
                        "one framework" if len(sp["commits"]) > 1 else
                        f"Records of {state.framework_cited} name no framework commit",
                        f"Records of {state.framework_cited} {text}. A measurement campaign "
                        "whose records span framework commits may compare two flows; say in "
                        "verdict.md which commit each number ran on, re-run on one, or pin "
                        "the framework for the campaign (study.toml [study] framework = "
                        "\"<commit>\").",
                        ["asp results table --columns id,tier,source.package"]))
    return out


def _controls(state: State) -> list[Step]:
    """Declared negative controls (results.controls): one not caught is a problem; one
    not run yet is a step; an unreadable declaration is named."""
    out: list[Step] = []
    if state.control_error:
        out.append(Step("function", "Fix the [[negative_control]] declaration in study.toml",
                        state.control_error + " (results.controls)"))
    for v in state.controls:
        if v.state == "design fails":
            pairs = "; ".join(f"{c} beside the design's {d}" for c, d in v.design_fails[:6])
            out.append(Step(
                "function", f"PROBLEM: the unmodified design fails the same check as "
                f"negative control {v.variant}",
                f"A check failed on variant {v.variant} ({pairs}), but the unmodified design "
                "fails the same check at the same point and commit, so the control shows "
                "nothing about the planted fault. Fix or explain the design's failing check, "
                "then re-run the control.", blocking=True))
        elif v.problem:
            others = (" Its other failures catch nothing: " + "; ".join(
                f"{i} ({k})" for i, k in v.other[:6]) + "." if v.other else "")
            out.append(Step(
                "function", f"PROBLEM: negative control {v.variant} was not caught",
                f"No check failed at any latest point of variant {v.variant} "
                f"({', '.join(v.passed[:6]) or 'none passed'}"
                f"{' ...' if len(v.passed) > 6 else ''}): the planted fault"
                f"{' (' + v.why + ')' if v.why else ''} went unseen, so the checks that "
                "should catch it do not, or the fault was not planted. Find out which before "
                "trusting the passing records of the design." + others, blocking=True))
        elif v.state == "stale":
            cmds, how = _control_command(state, v)
            out.append(Step("function", f"Re-run the negative control {v.variant}",
                            (f"It was caught ({', '.join(v.caught_stale[:6])}) only on "
                             if v.caught_stale else "Its records are all ")
                            + "records that may no longer describe the design: whether the "
                            "checks still catch it is not known until it runs again." + how,
                            cmds))
        elif v.state == "not run":
            cmds, how = _control_command(state, v)
            out.append(Step("function", f"Run the negative control {v.variant}",
                            f"Declared in study.toml{': ' + v.why if v.why else ''}; no "
                            "record of the variant yet. Run the harness or bench on the "
                            f"planted fault with --variant {v.variant}." + how, cmds))
    return out


_ASP_COMMAND = re.compile(r"`?(asp [^`()]+?)`?(?:\)|$|;)")


def _control_command(state: State, v: Any) -> tuple[list[str], str]:
    """The command that runs a control, and a sentence when it is not derived from the
    declaration: one its ``why`` names (``... (asp harness sim ... --variant X)``), else
    one built from its planted ``params`` (the harness run, or the regression to sim_rtl),
    else none, saying why (a fault planted with ``--src`` is a file neither the declaration
    nor its records name). Before 2026-11-27 the step had no command."""
    own = re.compile(rf"--variant\s+{re.escape(v.variant)}(?:\s|$)")  # a whole token
    for m in _ASP_COMMAND.finditer(v.why or ""):
        if own.search(m.group(1).strip()):
            return [m.group(1).strip()], ""
    if v.params:
        sets = " ".join(f"--set {shlex.quote(f'{k}={val}')}" for k, val in v.params)
        if state.harness in SIM_HARNESSES:
            return ([f"asp harness sim {sets} --variant {v.variant}"],
                    " (Add the --points file its earlier runs used, if any.)")
        return [f"asp regress --through sim_rtl {sets} --variant {v.variant}"], ""
    return [], (" No command is derived: the declaration plants no parameter, so the fault "
                "is a source file (--src) that neither it nor its records name; write the "
                "command in its why, as `(asp ... --variant " + v.variant + ")`, and this "
                "step prints it.")


def _depends(state: State) -> list[Step]:
    """Files pinned from other studies (flow.depends): a copy or source off its pin, a pin
    not verified here, another study that moved since the pin."""
    out: list[Step] = []
    bad = [f.text for f in state.depends if f.kind == "mismatch"]
    if bad:
        out.append(Step("golden", "A file pinned from another study is off its pin",
                        "; ".join(bad) + ". The golden step fails until the vendored copy "
                        "and the pin agree again (restore the copy, or re-pin it).",
                        ["asp depends check"], blocking=True))
    moved = [f for f in state.depends if f.kind == "moved"]
    for name in dict.fromkeys(f.dep for f in moved):
        texts = [f.text for f in moved if f.dep == name]
        if any(": layouts " in t for t in texts):  # a kernel's layout file (kernel.emit)
            out.append(Step("golden", f"Re-pin / regenerate {name}: the kernel's layouts "
                            "moved since the pin",
                            "; ".join(texts) + ". The headers this study holds were "
                            "generated from the pinned layouts; to follow the kernel, print "
                            "the new block (it keeps each file's streams and emit), replace it "
                            "in study.toml, regenerate the headers, and run the golden tests "
                            "and the benches again.",
                            [f"asp depends pin {name} <path> HEAD <file> ...",
                             f"asp kernel streams emit --pin {name}",
                             "asp regress --through golden"]))
            continue
        out.append(Step("golden", f"Re-pin {name}: the other study moved since the pin",
                        "; ".join(texts) + ". This study still reads the pinned version "
                        "(its vendored copies, the exported snapshot), never the other "
                        "study's working tree. To follow it: update the copies, print the "
                        "new block with asp depends pin, replace it in study.toml, and run "
                        "the golden tests again.",
                        ["asp depends check",
                         f"asp depends pin {name} <path> HEAD <file> ..."]))
    gaps = [f.text for f in state.depends if f.kind == "gap"]
    if gaps:
        out.append(Step("golden", "A pin to another study is not verified on this host",
                        "; ".join(gaps) + ". The vendored copies are checked against their "
                        "digests; the source itself could not be.", ["asp depends check"]))
    return out


def _units(state: State) -> list[Step]:
    """A kernel study's units (study.toml [kernel], kernel.units): its declaration's
    problems, and per unit another study builds: not verifiable here, evidence not healthy
    at the pin, built against older layouts, or a unit study that moved since the pin."""
    out: list[Step] = []
    if state.kernel_problems:
        out.append(Step("units", "The kernel's [kernel] declaration or layouts have problems",
                        "; ".join(state.kernel_problems) + ".",
                        ["asp kernel streams check", "asp kernel units"]))
    for r in state.kernel_units:
        u = r.unit
        if not u.study:
            continue
        if r.repo is None:
            out.append(Step("units", f"Unit {u.name} is not verified here",
                            "; ".join(r.problems) + ". Its pin and its evidence cannot be "
                            "read on this host.", ["asp kernel units"]))
            continue
        if r.health is not None and not r.health.healthy:
            out.append(Step("units", f"Unit {u.name}: its study's evidence is not healthy "
                            "at the pin", f"{u.study} at {r.commit}: {r.health.text()}. The "
                            "kernel stands on that study's records as they were at the pin; "
                            "fix them there (its asp next), commit, and re-pin.",
                            [f"asp -C {u.study} next", "asp kernel units"]))
        if r.layouts in ("older", "values", "not pinned", "elsewhere", "unknown"):
            out.append(Step("units", f"Unit {u.name} was not built against this kernel's "
                            "current layouts", f"{u.study} at {r.commit}: {r.layouts_text}. "
                            "In that study: re-pin the layout file and regenerate its "
                            "headers (its asp next says how), commit; then re-pin the unit "
                            "here.", [f"asp -C {u.study} next", "asp kernel units"]))
        missing = [x for x in u.provides if x not in r.provided]
        if missing and r.verified:
            out.append(Step("units", f"Unit {u.name} does not provide {', '.join(missing)} "
                            "at its pin", f"[[kernel.unit]] {u.name} provides = "
                            f"{u.provides}, but {u.study} at {r.commit} defines no module or "
                            f"HLS part {', '.join(missing)}: the module plan counts it as not "
                            "present. Correct provides (or top), or re-pin a commit that "
                            "builds it.", ["asp kernel units"]))
        if r.ancestry:
            out.append(Step("units", f"Unit {u.name}: the pin is not on its study's history",
                            f"{u.study}: {r.ancestry}. The kernel stands on a commit the "
                            "study's checked-out branch does not contain: re-pin to a commit "
                            "of its branch.", [f"git -C {u.study} log --oneline -3",
                                               "asp kernel units"]))
        if r.after:
            out.append(Step("units", f"Unit {u.name}: its study moved since the pin",
                            f"{u.study} has {r.after} commit(s) after {r.commit}. The kernel "
                            "reads the unit at its pin, never the study's working tree; "
                            "re-pin ([[kernel.unit]] commit) when the kernel should follow.",
                            [f"git -C {u.study} log --oneline {r.commit}..HEAD",
                             "asp kernel units"]))
    return out


def _system_soft(state: State) -> list[Step]:
    """System checks whose latest record at a point passed softly (exit 3): the record
    stays ok, with the verdict in its note; the step names each verdict
    and what would lift it, and blocks nothing."""
    out: list[Step] = []
    shown = state.system_soft[-4:]  # the latest four points; the rest are counted
    for r, verdicts in shown:
        where = r.get("workload") or r.get("unit") or "the run"
        names = ", ".join(v for v, _, _ in verdicts)
        why = " ".join(f"{v}{' (' + d + ')' if d else ''}. To lift it: {lift}."
                       for v, d, lift in verdicts)
        out.append(Step("system", f"System check of {where} passed softly: {names}",
                        f"Record {r['id']} ({r['tier']}, unit {r.get('unit')}) is ok, and its "
                        f"verdict leaves something unshown. {why} Until then quote it with "
                        "its verdict, not as a plain pass (docs/system-check.md, \"How a "
                        "study reaches exit 0\").",
                        ["asp bridge system check [MANIFEST] RUN_DIR"]))
    if len(state.system_soft) > len(shown):
        out[-1].why += (f" {len(state.system_soft) - len(shown)} more point(s) with a soft "
                        "system check are not listed here (the dossier's System checks).")
    return out


def _ports(state: State) -> list[Step]:
    """Synthesis records whose ports were timed otherwise than study.toml [target]
    io_delay_ns declares (study.md): the latest of their point does not answer at the
    declared timing, so a run with it is the next step (the dossier marks the cells)."""
    if not state.ports_otherwise or state.io_declared is None:
        return []
    from agentsparse.results.query import port_delays, timing_text

    rows = state.ports_otherwise
    tiers = sorted({r["tier"] for r in rows}, key=rank)
    inp, out = state.io_declared
    how = "; ".join(f"{r['id']} ({r['tier']}, {timing_text(port_delays(r))})"
                    for r in rows[:4]) + (f"; and {len(rows) - 4} more" if len(rows) > 4
                                          else "")
    return [Step("cost", f"Synthesise with the declared port timing (in {inp:g} ns / out "
                 f"{out:g} ns)",
                 f"study.toml [target] io_delay_ns declares timed ports, and the latest "
                 f"synthesis record of {len(rows)} point(s) was timed otherwise: {how}. "
                 "Those numbers do not answer at the declared timing (the dossier marks "
                 "them); without --io-delay, asp synth applies the declaration.",
                 ["asp synth --impl" if "route_fpga" in tiers else "asp synth"],
                 skill="evidence-ladder")]


def _evidence(state: State) -> list[Step]:
    out: list[Step] = (_depends(state) + _units(state) + _controls(state)
                       + _system_soft(state) + _ports(state))
    if not state.baseline_declared and state.brief.get("baseline") == "written":
        out.append(Step("baseline", "Declare the brief's baseline in study.toml",
                        "brief.md names a baseline but study.toml declares none, so no run "
                        "records one. A point of the same unit: [baseline] params = {NAME = "
                        "VALUE}; a harness: [harness] baseline. Then every candidate gets its "
                        "baseline beside it.", skill="evidence-ladder"))
    # a record's dirty flag looks at the study's sources only: prose (*.md), results/,
    # the generated reports and housekeeping cannot make it dirty
    # (results.records.affects_records)
    from ..results.records import affects_records

    code_changed = [p for p in state.changed if affects_records(p)]
    if code_changed:
        out.append(Step("commit", f"Commit your work ({len(code_changed)} changed path(s))",
                        "A record carries the commit it ran at; one made on a modified tree "
                        "is marked dirty and cannot be traced to a source. Commit, then "
                        "record. First: " + ", ".join(code_changed[:3])
                        + (" ..." if len(code_changed) > 3 else ""),
                        ["git add -A && git commit -m '<what changed>'"]))
    out += _framework_steps(state)
    # earlier failed runs a later run of their point replaced: the dossier still counts
    # them under record health until they are cited or retracted
    from agentsparse.results.query import formal_verdict as record_verdict

    open_ids = {r["id"] for r in state.failed} | {r["id"] for r in state.negative}
    latest_ids = {x["id"] for x in state.latest}
    earlier = [r for r in state.failed_runs if r["id"] not in open_ids
               and record_verdict(r) != "unknown" and not is_mutation(r)
               and not is_foreign(r) and not is_call_path_run(r)
               and r["id"] not in latest_ids]
    if state.failed or earlier:
        why = (("Records " + _ids(state.failed) + ". ") if state.failed else "") + (
            f"{len(earlier)} earlier failed run(s) not cited ({_ids(earlier)}) are counted "
            "by the dossier's record health although a later run of their point "
            "replaced them. " if earlier else "")
        # a failed stall check names its hang in the note: said here, as the dossier does
        hangs = [r for r in state.failed if r.get("harness") == "stall" and r.get("note")]
        why += "".join(f"Stall check {str(r['id']).rsplit('-', 1)[-1]}: {r['note']}. "
                       for r in hangs[:2])
        title = (f"{len(state.failed)} latest run(s) failed (ok: false)" if state.failed
                 else f"{len(earlier)} earlier failed run(s) are not cited")
        out.append(Step("function", title,
                        why + "Read the run's output first. "
                        "If the evidence says the design is wrong or too slow (not "
                        "bit-exact, timing missed), it is a negative result: write a dated "
                        "decisions.md entry citing the id, then fix the design or report the "
                        "limit. If the run itself broke (build failure, wrong parameters, "
                        "wrong tool), it is not evidence: fix the cause, re-run, and retract "
                        "the broken record with a reason. Never edit records.jsonl.",
                        ["asp results table --json", "asp results retract ID --reason '...'"]))

    unknown = [r for r in state.latest if record_verdict(r) == "unknown"]
    if unknown:
        out.append(_prove_budget_step(unknown))
    unwitnessed = [r for r in state.latest if record_verdict(r) == "vacuity_unchecked"]
    if unwitnessed:
        out.append(Step("function", f"{len(unwitnessed)} proof(s) hold under assumptions no "
                        "cover shows to be satisfiable: add covers",
                        "Not proven: the assertions hold in every state the assumptions "
                        "allow, but with no cover statement nothing shows they allow any "
                        "behaviour (assumptions that rule everything out make every "
                        "assertion hold): " + ", ".join(
                            f"{r.get('unit')} ({r['id']})" for r in unwitnessed[:6])
                        + ". Add a cover of the behaviour the assertions are about (a "
                        "transfer, the case a property guards) to the property file and "
                        "prove again.", ["asp prove"]))
    if state.stale:
        tiers = sorted({r["tier"] for r, _ in state.stale}, key=rank)
        cmds = list(dict.fromkeys(command_for(r["link"], r["tier"], state)
                                  for r, _ in state.stale))
        out.append(Step("function", f"Re-run {len(state.stale)} stale record(s) ("
                        + ", ".join(tiers) + ")",
                        f"An input they consumed changed since they ran ({state.stale[0][1]}), "
                        "so they may not describe the current design.", cmds[:3],
                        skill="evidence-ladder"))
    if state.stale_checker:
        recs = [r for r, _ in state.stale_checker]
        out.append(Step("function", f"Re-check {len(recs)} record(s) whose checker changed ("
                        + ", ".join(sorted({r["tier"] for r in recs}, key=rank)) + ")",
                        f"Only a package property or checker file they bound changed "
                        f"({state.stale_checker[0][1]}): what they checked changed, not "
                        "their design. They are stale until re-run against the current "
                        "checker (the dossier counts them apart).",
                        list(dict.fromkeys(command_for(r["link"], r["tier"], state)
                                           for r in recs))[:3], skill="evidence-ladder"))
    if state.unknown:
        out.append(Step("function", f"{len(state.unknown)} record(s) whose commit cannot be "
                        "checked",
                        "Records " + _ids(state.unknown) + " carry no commit, or one that "
                        "is not in this repository's history, so whether they describe the "
                        "current source cannot be told (they are not fresh). Re-run them "
                        "from a commit of this repository; retract one that is wrong.",
                        list(dict.fromkeys(command_for(r["link"], r["tier"], state)
                                           for r in state.unknown))[:3],
                        skill="evidence-ladder"))
    if state.cites_superseded:
        out.append(_superseded_inputs_step(state))
    if state.shadowed:
        r, lost = state.shadowed[0]
        out.append(Step(r["link"], f"{len(state.shadowed)} latest record(s) hide metrics "
                        "the evidence plan asks for",
                        f"Record {_ids([r])} ({r['tier']}) is the latest of its point and lacks "
                        + ", ".join(lost[:4]) + ", which an earlier run of the point recorded; "
                        "the dossier reads only the latest record of a point. A clock "
                        "search (asp synth --fmax) and asp mutate are records of their own "
                        "kind and hide nothing; the cause is a later run of the same point "
                        "and tier that recorded less (another command, or a testbench that "
                        "reports fewer metrics). Re-run the command that answered the "
                        "question so its record is the latest (the values should reproduce; "
                        "if not, that is a finding). If two questions need both runs, cite "
                        "both record ids in verdict.md: the dossier can show only one.",
                        ["asp synth --fmax" if "fmax_mhz" in lost
                         else command_for(r["link"], r["tier"], state)],
                        skill="evidence-ladder"))
    if state.dirty:
        out.append(Step("commit", f"{len(state.dirty)} record(s) came from a modified tree",
                        "Records " + _ids(state.dirty) + " cannot be traced to a commit. "
                        "Commit and re-run them before quoting them."))

    if state.golden_skips:
        agree = [t for t, _ in state.golden_skips if is_agreement_test(t)]
        names = "; ".join(f"{t} ({why})" if why else t for t, why in state.golden_skips[:3])
        out.append(Step("function", "The agreement check with the policy did not run"
                        if agree else f"{len(state.golden_skips)} golden test(s) were skipped",
                        "The latest golden-model record passed with skipped test(s): " + names
                        + ". A skipped test checked nothing: "
                        + ("the study's golden model is not shown to be the arithmetic the "
                           "accuracy numbers came from. Run it where both sides import (the "
                           "site key `injector_python` makes asp regress run skipped tests "
                           "with the injector's interpreter), or say in decisions.md how "
                           "agreement was checked." if agree else
                           "make it run in this environment or say why in decisions.md."),
                        ["asp regress --through golden"], skill="evidence-ladder"))

    have = state.base_tiers
    sim = _sim(state)
    ladder: list[tuple[str, str, str]] = [
        ("function", "model", "golden-model tests at the base point")]
    if not state.no_hardware:
        ladder.append(("function", sim, "bit-exact simulation at the base point"))
        if state.flavor == "hls":
            ladder.insert(1, ("function", "sim_c", "C simulation at the base point"))
        if declares_cosim(state) and sim != "cosim" and _within(state, "cosim"):
            ladder.append(("function", "cosim", "co-simulation at the base point (study.toml "
                           "[cosim])"))
    if _within(state, "synth_fpga") and ladder_rank(state.stop_tier or "") >= ladder_rank(
            "synth_fpga") \
            and not state.no_hardware and not state.no_vivado:
        ladder.append(("cost", "synth_fpga", "FPGA cost and timing at [target] clk_mhz"))
    for q in state.questions:
        for link, tier in q.pairs:
            if tier and _within(state, tier) and (link, tier) not in q.misfits:
                ladder.append((link, tier, f"Q{q.n} is planned at this tier"))
    # a question's evidence may sit at its own points (a sweep, harness jobs)
    anywhere: dict[str, list[str]] = {}
    for q in state.questions:
        for link in {lk for lk, _ in q.pairs}:
            anywhere.setdefault(link, []).extend(q.evidence_tiers)
    seen: set[tuple[str, str]] = set()
    evals: list[str] = []  # why of each (accuracy, eval) rung still open
    for link, tier, why in ladder:
        if (link, tier) in seen and not (tier == "eval" and why.startswith("Q")):
            continue
        seen.add((link, tier))
        tiers = have.get(link, []) + (anywhere.get(link, []) if why.startswith("Q") else [])
        if any(rank(t) >= rank(tier) for t in tiers) or (link, tier) in state.failed_tiers:
            continue  # a failed run at the rung is handled by the failed-run step
        if tier == "eval" and state.harness != "replay":
            evals.append(why.split()[0])
            continue
        cmd = command_for(link, tier, state)
        if tier == "fpga":
            fit_step = _fit_step(state)
            if fit_step is not None:
                out.append(fit_step)
        if tier in GATED:
            out.append(Step("card" if tier == "fpga" else link,
                            f"Human gate: {TIER_NAMES.get(tier, tier)}",
                            GATED[tier] + f" ({why}).", [cmd], gate="researcher"))
            continue
        out.append(Step(link, f"Get {link} evidence at {tier} ({TIER_NAMES.get(tier, tier)})",
                        why + ". Cheapest first: the step below it on the ladder must "
                        "already pass.", [cmd], skill="evidence-ladder"))
    if evals:
        qs = ", ".join(dict.fromkeys(q for q in evals if q.startswith("Q")))
        granted = state.stop_tier == "eval"  # the brief (or its phase) stops at eval
        out.append(Step("accuracy", f"Run the eval points of {qs or 'the plan'}, then "
                        "asp results import", "The evidence plan answers "
                        + (qs or "a question") + " with the model's task accuracy (tier "
                        "eval): run the injector at the plan's points and import the result "
                        "documents (one import of their directory; importing again appends "
                        "nothing new). "
                        + ("The brief's Limits stop at eval, which grants the GPU run."
                           if granted else GATED["eval"] + "."),
                        [EVAL_COMMAND], skill="evidence-ladder",
                        gate="" if granted else "researcher"))
    for q in state.questions:
        for link, tier in q.misfits:
            if link == "accuracy":
                continue  # its own step below: accuracy is the model's, at eval
            fits = ", ".join(LINK_TIERS.get(link, ()))
            out.append(Step("contract", f"Q{q.n}'s plan pairs {link} with {tier}",
                            f"No tool records {link} at {tier}, so no record will answer this "
                            f"pair ({link} is recorded at {fits}). Name the tier the evidence "
                            "comes from, one `link at tier` pair each "
                            "(`Q<n>: function at `model`; accuracy at `eval``), and note the "
                            "change in decisions.md.", skill="study-contract"))
    if state.vivado_conflict:
        out.append(Step("brief", f"brief.md Limits stop at {state.stop_tier}, which runs "
                        f"Vivado, and say '{state.vivado_conflict}'",
                        "The stop tier is followed; resolve the contradiction in Limits with "
                        "the researcher (another stop tier, or the Vivado words removed).",
                        skill="study-brief", gate="researcher"))
    for q in state.questions:
        # every `link at tier` pair of the entry (before 2026-11-25 only the first one)
        tiers = list(dict.fromkeys(t for _, t in (q.pairs or [(q.link, q.planned_tier)])
                                   if t))
        for tier in tiers:
            if _within(state, tier):
                continue
            if state.phase and (state.final_tier is None
                                or ladder_rank(tier) <= ladder_rank(state.final_tier)):
                continue  # a later phase's evidence (the brief's Phase: line)
            out.append(Step("contract", f"Q{q.n} is planned at {tier}, which the brief's "
                            f"Limits exclude ('{state.no_vivado}': it runs Vivado)"
                            if state.no_vivado and tier in VIVADO_TIERS
                            and (state.stop_tier is None or state.stop_tier in OFF_LADDER
                                 or ladder_rank(tier) <= ladder_rank(state.stop_tier)) else
                            f"Q{q.n} is planned at {tier}, above the "
                            f"brief's stop tier {state.stop_tier}",
                            "The contract asks for evidence the brief does not allow. Ask "
                            "the researcher, or plan it at a tier within the limits (a "
                            "contract change: note it in decisions.md).", gate="researcher"))
        base = state.study.baseline_params if state.study else {}
        at_base = [k for k, vs in q.plan_points.items() if base.get(k) in vs
                   and state.params.get(k) not in vs]
        if at_base:
            out.append(Step("contract", f"Q{q.n}'s evidence-plan entry names the baseline "
                            "point (" + ", ".join(f"{k} = {base[k]}" for k in at_base) + ")",
                            "A 'NAME = value' in an evidence-plan entry is read as the point "
                            "the question is answered at, so the candidate's records at the "
                            "base point will not match it. Name the baseline in words "
                            "(study.toml [baseline] declares it) and note the change in "
                            "decisions.md.", skill="study-contract"))
        for tier in [t for lk, t in q.pairs if lk == "accuracy" and t and t != "eval"]:
            out.append(Step("contract", f"Q{q.n} is planned as accuracy at {tier}",
                            "The accuracy link is the model's task accuracy under the unit's "
                            "arithmetic, measured through the injector (tier eval, a GPU job). "
                            "The error of the unit itself over its inputs (error rate, mean "
                            "relative error, worst case) is the function link. Change the link "
                            "word, or plan eval if the brief grants a GPU.",
                            skill="study-contract"))
        if q.needs_stall:
            hls = bool(state.study and state.study.flavor == "hls")
            out.append(Step(
                "function", f"Q{q.n} asks whether the design hangs: no stall check has run",
                ("Its plan names `deadlock_free`, which only the stall step records: the "
                 "generated RTL under seeded back-pressure with the C testbench's words "
                 "(C simulation runs one process after another and cannot show a deadlock). "
                 "Add a [stall] section to study.toml (study contract, `[stall]`), make the "
                 "C testbench write each case's words (#include \"hls_tb_stall.h\"; "
                 "hls_tb::stall_stream and hls_tb::stall_scalar in run_case), commit, and "
                 "run the step. A step that is SKIPPED (Verilator or Vitis HLS absent) "
                 "has not answered it.") if hls else
                ("Its plan names `deadlock_free`, which only the stall step of an hls study "
                 "records. On RTL of your own run asp harness stall (no record), or plan "
                 "the question with the metrics your testbenches record."),
                ["asp regress --through stall"] if hls else [],
                skill="evidence-ladder"))
        if q.unknown_metrics and q.awaiting_tiers:
            tiers = ", ".join(q.awaiting_tiers)
            how = "; ".join(f"{t} ran and failed" if t in q.awaiting_failed
                            else f"{t} has not run" for t in q.awaiting_tiers)
            out.append(Step(q.link or "contract",
                            f"Q{q.n}'s {', '.join(q.unknown_metrics)}: no record yet, its "
                            f"planned {how}",
                            f"The plan places Q{q.n} at {tiers}, and no passing record of the "
                            "study is there yet (a run that SKIPPED it because its tool is "
                            "absent has not run it), so the names may well come from that "
                            "tier: the contract needs no change for this. Run the tier where "
                            "its tool is available. If the names are still missing once it "
                            "has run, the plan names a metric no tool emits.",
                            skill="evidence-ladder"))
        elif q.unknown_metrics:
            out.append(Step("contract", f"Q{q.n}'s evidence plan names metric(s) no record "
                            "carries: " + ", ".join(q.unknown_metrics),
                            "No record of the study carries them, so nothing can answer "
                            "with these names. `asp results table --json --link "
                            f"{q.link}` shows the names the tools emit (results contract, "
                            "'Metric names'); fix the plan and note it in decisions.md.",
                            ["asp results table --json --link " + q.link],
                            skill="study-contract"))
        if q.link is None:
            out.append(Step("contract", f"Q{q.n} names no link",
                            "Add a 'Q<n>: <link> at `<tier>`' entry to the evidence plan.",
                            skill="study-contract"))
    if state.ignored_keys:
        keys = ", ".join(f"`{k}`" for k in state.ignored_keys)
        out.append(Step("contract", f"contract.md writes {keys}: no tool reads it any more",
                        "brief.md 1.1 has no budget for logic, area or state and no target "
                        "for how a design is split (the Boundary and state section replaced "
                        "the budget section), so the line changes nothing the tools check or "
                        "report. Remove it, or keep it as prose for people.",
                        skill="study-contract"))
    if state.cost_without_speed:
        out.append(Step("cost", "Record a throughput figure beside the cost",
                        "Area without speed is half an answer (results contract): a "
                        "simulation record with cycles_per_elem or latency_cycles at the "
                        "same point.", [command_for("function", sim, state)]))
    asic = str(state.study.target.get("asic", "none")) if state.study else "none"
    if asic != "none" and state.stop_tier and ladder_rank(state.stop_tier) < ladder_rank(
            "synth_asic"):
        out.append(Step("cost", "Set [target] asic = \"none\" (ASIC is above the stop tier)",
                        f"study.toml targets {asic}, so the dossier lists ASIC cost as not "
                        "done; the brief's stop tier puts it out of scope. Say so in "
                        "study.toml (a key no record reads, so nothing goes stale)."))
    harness_cost = [r for r in state.unpaired if r["link"] == "cost"
                    and state.harness != "none" and not (state.study and
                                                         state.study.baseline_params)]
    # stated in the cost question's answer, in the step's own words, settles it
    open_cost = [r for r in harness_cost if not _baseline_settled(state, r)]
    if open_cost:
        ids = ", ".join(f"`{str(r['id']).rsplit('-', 1)[-1]}`" for r in open_cost[:4])
        qn = (_cost_questions(state) or ["<n>"])[0]
        out.append(Step("baseline", f"{len(open_cost)} cost record(s) have no baseline "
                        "the tools can produce",
                        f"The {state.harness} harness's baseline is a package unit; asp "
                        "synth costs only the study's own top, so there is no same-tier cost "
                        "baseline. Say so in verdict.md, in the cost question's answer: "
                        f"`## Answer: Q{qn}` with the record and these words, for example "
                        f"\"No same-tier cost baseline: the cost is the unit's own ({ids}).\" "
                        "That settles this step (another answer naming a baseline does not). "
                        "Or declare [baseline] params if a point of your unit is a fair "
                        "reference. Never copy the package's RTL into the study."))
    state_unpaired = [r for r in state.unpaired if r not in harness_cost]
    if state_unpaired:
        if state.baseline_declared:
            top = max((r["tier"] for r in state_unpaired), key=rank)
            priced = [r for r in state_unpaired if r["tier"] == "model" and str(
                (r.get("tools") or {}).get("estimator", "")).startswith("hbm_pricing")]
            if state.harness == "replay":
                cmds = [command_for("cost", top, state) + "   (runs the baseline cell too)"]
            elif top == "model" and priced:
                # estimates of a stated request list: the baseline is the same job's list
                cmds = ["asp project request_pricing --requests BASELINE.json --role baseline "
                        "--param NAME=V ...   (the baseline's request list for the same job, "
                        "recorded at the candidate's params)"]
            elif (state.harness in SIM_HARNESSES and top != "fpga"
                  and any(r["link"] == "behaviour" for r in state_unpaired)):
                sim = command_for("behaviour", "sim_rtl", state).split("   (")[0]
                cmds = [f"{sim}   (runs the baseline beside the unit; in a points "
                        "file, \"with_baseline\": true)"]
            elif top == "route_fpga":
                cmds = ["asp synth --impl --role baseline"]
            elif top in ("synth_asic", "route_asic"):
                # asp asic --role baseline builds the [baseline] point and records it
                # with the candidate's parameters, as every command does (2026-11-29: the
                # hint said it only labelled, which was no longer so)
                cmds = ["asp asic --role baseline" + (" --route" if top == "route_asic"
                                                      else "")
                        + "   (builds the [baseline] point, recorded with this point's "
                        "parameters)"]
            else:
                through = {"est_hls": "hls"}.get(top, top) if state.flavor != "hls" else \
                    {"est_fpga": "synth_fpga", "est_hls": "hls"}.get(top, top)
                cmds = [f"asp regress --role baseline --through {through}   (base point)",
                        "asp sweep --grid NAME=V1,V2 ...   (a sweep runs the declared "
                        "baseline beside each point)"]
            why = ("Candidates " + _ids(state_unpaired) + " have no baseline record at the "
                   "same params and tier, so vs-baseline cannot pair them.")
        else:
            cmds = []
            why = ("No baseline is declared (study.toml [baseline] params, or a harness "
                   "baseline). A cost or behaviour number with nothing beside it is a "
                   "number in a void. Declare one, or say in the contract why there is none.")
        out.append(Step("baseline", f"Pair {len(state_unpaired)} candidate record(s) with "
                        "a baseline", why, cmds, skill="evidence-ladder"))
    if state.state_problems:
        out.append(Step("cost", "Fix the contract's state inventory",
                        "; ".join(state.state_problems[:3]) + ". The \"Boundary and state\" "
                        "section is optional; its formulas use the names of "
                        "`model/config.py` (contracts/brief.md).", skill="study-contract"))
    if state.state_questions:
        out.append(Step("cost", "Explain the gap between the state inventory and the "
                        "measured flip-flops",
                        "; ".join(state.state_questions[:2])
                        + (f" ({len(state.state_questions) - 2} more in the audit)"
                           if len(state.state_questions) > 2 else "")
                        + " A question, not a failure: revise the inventory in "
                        "`contract.md` with a dated `decisions.md` entry, or say in "
                        "`decisions.md` where the difference comes from (flop-mapped arrays "
                        "that belong in `asp_ram_sdp` / `asp_fifo` are a common cause).",
                        skill="study-contract"))
    out += _framework_steps(state, late=True)
    return out


def _table_command(questions: list[Question]) -> str:
    """``asp results table`` with the id column and the metrics the questions' evidence
    plan names (the default table has no id column, so it cannot be cited from)."""
    metrics = list(dict.fromkeys(m for q in questions for m in q.plan_metrics))
    cols = ",".join(["id", "role", "tier", *(metrics or ["<metric>"])])
    return f"asp results table --columns {cols}"


def _closing(state: State) -> list[Step]:
    out: list[Step] = []
    unanswered = [q for q in state.questions if not q.answered and q.evidence_tiers and (
        q.planned_tier is None
        or any(rank(t) >= rank(q.planned_tier) for t in q.evidence_tiers))]
    if unanswered:
        out.append(Step("dossier", "Write the answer to "
                        + ", ".join(f"Q{q.n}" for q in unanswered) + " in verdict.md",
                        "A '## Answer: Q<n>' section per question, every number cited by "
                        "its record id (the default table has no id column: name the "
                        "columns). The dossier quotes it beside the answer it derives from "
                        "the records.",
                        [_table_command(unanswered)]))
    uncited = [q for q in state.questions if q.answered and not q.answer_cites]
    if uncited:
        out.append(Step("dossier", "Cite records in the answer to "
                        + ", ".join(f"Q{q.n}" for q in uncited),
                        "An answer that cites no record id is shown with a warning: a "
                        "number without a record is not evidence."))
    if state.dossier != "current":
        if state.dossier == "missing":
            title = "Generate the dossier"
        elif state.dossier_changed:
            title = ("Regenerate the dossier (differs from its fingerprint: "
                     + ", ".join(state.dossier_changed) + ")")
        else:
            title = "Regenerate the dossier (records or documents changed)"
        why = ("The dossier is the report the researcher reviews; it is generated, never "
               "written by hand.")
        if state.dossier == "stale" and not state.dossier_exact:
            why += (" This dossier holds no readable fingerprint of its inputs (an "
                    "earlier asp dossier wrote it, or its last line was changed), so file "
                    "times were compared, and a fresh clone or checkout scrambles those: "
                    "regenerate it once and this check compares the inputs it lists "
                    "exactly (records, verdict.md, brief.md, contract.md, decisions.md, "
                    "study.toml; not model/config.py or the module headers).")
        out.append(Step("dossier", title, why, ["asp dossier"]))
    if state.modules and not (state.root / "tour.toml").is_file():
        out.append(Step("dossier", "Write a guided tour of the design (tour.toml)",
                        "Optional, once hardware and records are stable: 4 to 8 steps "
                        "through the decisive mechanisms, in causal order, each claim "
                        "checked by asp doc --check (docs/hwdoc.md, 'Guided tour'). "
                        "design.html opens on it and the dossier links it. Editing it "
                        "stales no record.", ["asp doc --check", "asp doc"]))
    out.append(Step("review", "Review the study sceptically, then hand it over",
                    "Trace every claim in verdict.md to a record, check baseline pairing, "
                    "stale records and doc references. Then the last human gate: the "
                    "researcher reviews the dossier"
                    + (" and the contract you approved for them" if
                       state.contract_state == "approved-by-agent" else "") + ".",
                    ["asp dossier"], skill="study-review", gate="researcher"))
    return out


def steps(state: State) -> list[Step]:
    """Ordered steps; the first is the next one. Blocking steps end the list. Every
    command is kept within the brief's stop tier as printed (:func:`bounds.bound`): no
    hint followed as written starts a vendor tool above the stop."""
    from . import bounds

    out = _steps(state)
    for s in out:
        s.commands = [bounds.bound(c, state.stop_tier, state.flavor,
                                   no_vivado=state.no_vivado, cosim=declares_cosim(state),
                                   stall=declares_stall(state))
                      for c in s.commands]
    return out


def _steps(state: State) -> list[Step]:
    first = _before_hardware(state)
    if first:
        return first
    out = _hardware(state)
    present = plan_present(state)
    unfinished = bool(state.worked_example) or state.lint_ok is False or (
        not state.no_hardware and any(m not in present for m in state.planned_modules))
    evidence = _evidence(state)
    if unfinished:
        # Records of a half-built unit (or of the worked example) answer nothing yet:
        # only the commit advice applies until the modules are in place.
        # a soft system check is about a run already recorded (a stand-in kernel's too)
        # so are the kernel's units: other studies' state, whatever this study's own
        return out + [s for s in evidence if s.phase in ("commit", "system", "units")]
    return out + evidence + _closing(state)


def _brief_line(state: State) -> str:
    written = sum(1 for s in state.brief.values() if s == "written")
    unknown = [f for f, s in state.brief.items() if s == "unknown"]
    text = f"{written}/{len(state.brief)} fields written"
    if unknown:
        text += " (" + ", ".join(unknown) + ": unknown)"
    if state.stop_tier and state.phase:
        text += (f"; phase '{state.phase}' stops at {state.stop_tier}; study stop tier "
                 f"{state.final_tier or 'not named'}")
    elif state.stop_tier:
        text += f"; stop tier {state.stop_tier} (read from '{state.stop_text}')"
    else:
        text += "; no stop tier in Limits"
    return text


def render(state: State, found: list[Step], *, limit: int = 6) -> str:
    """The human summary: one state block, the next step, then the following ones."""
    lines: list[str] = []
    st = state.study
    if st is None:
        lines.append(f"asp next: {state.error}")
    else:
        git = (f"commit {state.head}" if state.is_repo and state.head else "not a git repo")
        if state.changed:
            git += f", {len(state.changed)} uncommitted path(s)"
        lines.append(f"study {st.name} ({st.flavor}, harness {state.harness}), {git}")
        lines.append(f"  brief      {_brief_line(state)}")
        if state.contract_exists:
            done = len(CONTRACT_SECTIONS) - len(state.contract_missing)
            agent_gate = (
                "approved-by-agent: blocked in interactive mode (needs researcher approval)"
                if state.authorization == "interactive"
                else "approved-by-agent: the researcher's review is pending"
            )
            gate = {"approved": "approved by the researcher",
                    "approved-by-agent": agent_gate,
                    "draft": "draft: not approved, no hardware yet"}.get(
                        state.contract_state, f"status {state.contract_state}")
            lines.append(f"  contract   {done}/{len(CONTRACT_SECTIONS)} sections; {gate}")
        else:
            lines.append("  contract   missing")
        if state.lint_ok is not None:
            lint = "lint clean" if state.lint_ok else f"lint: {state.lint_violations} violation(s)"
            plan = ""
            if state.planned_modules:
                n = sum(1 for m in state.planned_modules if m in plan_present(state))
                lib = sum(1 for m in state.planned_modules if m in library_cells()
                          and m not in state.modules)
                ext = sum(1 for m in state.planned_modules if m in other_units(state)
                          and m not in state.modules and m not in library_cells())
                unver = [m for m in state.planned_modules if m in unverified_units(state)
                         and m not in plan_present(state)]
                notes = [f"{lib} of them library cells" if lib else "",
                         f"{ext} of them provided by other studies' units verified at their "
                         "pins" if ext else ""]
                plan = (f"; module plan {n}/{len(state.planned_modules)} present"
                        + (f" ({'; '.join(x for x in notes if x)})" if lib or ext else "")
                        + (f"; {len(unver)} of another study's unit, not verified at its "
                           f"pin: {', '.join(unver)}" if unver else ""))
            lines.append(f"  hardware   {len(state.modules)} module(s), {lint}{plan}"
                         + ("; worked example still present" if state.worked_example else ""))
        for i, r in enumerate(state.kernel_units):  # a kernel study's units at their pins
            lines.append(f"  {'units' if i == 0 else '':<10} {r.line()}")
        tiers = "; ".join(f"{k} {', '.join(v)}" for k, v in state.base_tiers.items()) or "none"
        if state.no_hardware:
            why = ("every planned tier is model or eval" if all(
                t in NO_HARDWARE_TIERS for q in state.questions for _, t in q.pairs if t)
                else f"this phase stops at {state.stop_tier}")
            lines.append(f"  phase      no hardware: {why} (the harness starter and the "
                         "module plan wait)")
        left = [f"{state.n_superseded} superseded by a later design revision"] \
            if state.n_superseded else []
        if state.n_foreign:
            left.append(f"{state.n_foreign} card run(s) of other designs, harness foreign")
        old = f" ({'; '.join(left)}, left out)" if left else ""
        lines.append(f"  evidence   {state.n_records} record(s){old}; base point: {tiers}")
        # the counts of the dossier's record health (failed runs, stale, unknown)
        neg = f" ({len(state.negative)} cited as negative results)" if state.negative else ""
        sup = len({r["id"] for r, _, _ in state.cites_superseded})
        split = [f"{len(state.stale_checker)} only because a checker file changed"
                 if state.stale_checker else "", f"{sup} citing superseded records"
                 if sup else ""]
        split_text = f" ({'; '.join(x for x in split if x)})" if any(split) else ""
        lines.append(f"             {len(state.failed_runs)} failed run(s){neg}, "
                     f"{state.n_stale} stale{split_text}, {len(state.unknown)} whose commit "
                     f"cannot be checked, {len(state.unpaired)} without a baseline pair")
        for v in state.controls:  # declared negative controls: caught, NOT CAUGHT, not run
            lines.append(f"             {v.line()}")
        if not state.framework_known:
            from ..flow import framework

            lines.append(f"  framework  {framework.UNKNOWN}; whether it changed since the "
                         "last passing regression, and which framework commit records ran "
                         "on, cannot be said")
        for q in state.questions:
            ev = ("evidence " + ", ".join(q.evidence_tiers)) if q.evidence_tiers \
                else "no evidence"
            pairs = q.pairs or [(q.link or "?", q.planned_tier)]
            plan = ("plan entry unreadable" if q.n in state.plan_unreadable
                    else "no plan entry yet" if q.link_inferred else "planned " + "; ".join(
                        f"{lk} at {t or '?'}" for lk, t in pairs))
            ans = "answered" if q.answered else "no written answer"
            if q.needs_stall:
                ans += " (no stall check has run for its deadlock_free)"
            lines.append(f"  Q{q.n:<9} {plan}; {ev}; {ans}")
    if not found:
        return "\n".join(lines)
    lines.append("")
    for i, s in enumerate(found[:limit]):
        head = "NEXT" if i == 0 else f"{i + 1}."
        lines.append(f"{head:<5} [{s.phase}] {s.title}")
        lines.append(f"      why: {s.why}")
        for c in s.commands:
            lines.append(f"      $ {c}")
        if s.skill:
            lines.append(f"      skill: asp skill show {s.skill}")
        if s.gate:
            lines.append(f"      gate: needs the {s.gate}")
        if i == 0 and s.blocking:
            lines.append("      (blocking: later phases wait for this)")
    if len(found) > limit:
        lines.append(f"... {len(found) - limit} more (asp next --all)")
    return "\n".join(lines)
