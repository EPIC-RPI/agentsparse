"""``asp next``: the phases in order, the gates, the stop tier read from Limits, and the
evidence steps (missing tiers, stale, failed, unpaired, unanswered) on small studies."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from agentsparse import cli, guide, results
from agentsparse.guide.state import planned_modules, stop_tier

STUDY_TOML = """[study]
name = "tiny"
visibility = "open"
flavor = "rtl"
top = "tiny_top"
package = "0.2"

[target]
clk_mhz = 300
part = "site"
asic = "none"

[harness]
name = "none"
baseline = "none"
"""

CONFIG = """PARAMS = {"W": 8, "N": 4}
"""

BRIEF = """# tiny

## Unit
Add two W-bit numbers.

## Landing spot
unknown

## Workload
Uniform random operands.

## Baseline
unknown

## Questions
1. LUTs and WNS at 300 MHz.
2. Cycles per element.

## Limits
Stop at `synth_fpga`. No bitstream, no card. Open.
"""

CONTRACT = """# Interface contract: tiny

Status: **{status}**

## 1. Restatement
3 + 4 = 7.

## 2. Interface
a, b in; y out.

## 3. Data formats
Unsigned W bits.

## 4. Parameters
W, N.

## 5. Assumptions invented
- Operands are unsigned (*provisional*).

## 6. Correctness definition
y equals a + b modulo 2^(W+1).

## 7. Module plan
- `tiny_top`: the adder; golden `model/tiny.py::add`

## 8. Evidence plan
- Q1: cost at `synth_fpga`, metrics `lut`, `wns_ns`.
- Q2: function at `sim_rtl`, metrics `cycles_per_elem`.
"""

SV = """// Module:     tiny_top
// Function:   Adds two numbers.
// Golden:     model/tiny.py::add
// Latency:    combinational
// Interfaces: a, b; y
// Parameters: W

`include "params.svh"

module tiny_top (
    input  logic [`W-1:0] a,
    input  logic [`W-1:0] b,
    output logic [`W:0]   y
);
  assign y = a + b;
endmodule
"""


@pytest.fixture(autouse=True)
def _cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def make_study(tmp_path: Path, *, brief: str = BRIEF, status: str | None = "approved",
               hardware: bool = True, git: bool = True) -> Path:
    root = tmp_path / "tiny"
    (root / "model").mkdir(parents=True)
    (root / "study.toml").write_text(STUDY_TOML)
    (root / "model" / "config.py").write_text(CONFIG)
    (root / "brief.md").write_text(brief)
    if status is not None:
        (root / "contract.md").write_text(CONTRACT.format(status=status))
    if hardware:
        (root / "hw" / "rtl").mkdir(parents=True)
        (root / "hw" / "rtl" / "tiny_top.sv").write_text(SV)
    if git:
        _git(root, "init", "-q", "-b", "main")
        _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
        _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "start")
    return root


def add(root: Path, link: str, tier: str, metrics: dict, *, role: str = "candidate",
        ok: bool = True, params: dict | None = None, tools: dict | None = None) -> dict:
    rec = results.record(root, link=link, tier=tier, metrics=metrics, tools=tools or {"t": "1"},
                         params=params or {"W": 8, "N": 4}, role=role, ok=ok,
                         estimated=tier in ("model", "est_fpga"), unit="tiny_top")
    results.append(root, rec)
    return rec


SIM_OK = {"bit_exact": (True, "bool"), "cycles_per_elem": (1.0, "cycles/elem")}


def first(root: Path) -> guide.Step:
    return guide.steps(guide.read(root, lint=False))[0]


def phases(root: Path) -> list[str]:
    return [s.phase for s in guide.steps(guide.read(root, lint=False))]


def test_outside_a_study(tmp_path):
    state = guide.read(tmp_path, lint=False)
    assert state.study is None
    assert "asp new" in first(tmp_path).commands[0]
    assert cli.main(["-C", str(tmp_path), "next"]) == 2


def test_template_brief_asks_for_the_brief(tmp_path):
    root = make_study(tmp_path, brief="# tiny\n\n## Unit\nWhat it computes: ...\n",
                      status=None)
    step = first(root)
    assert step.phase == "brief" and step.blocking and step.skill == "study-brief"
    assert "unit" in step.title and "questions" in step.title
    assert len(guide.steps(guide.read(root, lint=False))) == 1  # blocking ends the list


def test_unknown_fields_are_acceptable_but_limits_needs_a_tier(tmp_path):
    root = make_study(tmp_path, brief=BRIEF.replace("Stop at `synth_fpga`. No bitstream, "
                                                    "no card. Open.", "Open; be quick."))
    state = guide.read(root, lint=False)
    assert state.brief["landing spot"] == "unknown" and state.brief_complete
    step = first(root)
    assert step.phase == "brief" and "tier" in step.title


@pytest.mark.parametrize("text,flavor,tier", [
    ("Stop at `synth_fpga`. No card.", "rtl", "synth_fpga"),
    ("Stop at simulation plus FPGA synthesis (no bitstream, no card, no GPU).", "rtl",
     "synth_fpga"),
    ("Simulation only; not synthesis.", "rtl", "sim_rtl"),
    ("Simulation only.", "hls", "sim_rtl"),  # co-simulation is named for itself
    ("Stop at co-simulation.", "hls", "cosim"),
    ("Up to place and route; the card is granted.", "rtl", "fpga"),
    ("Everything except the card; ASAP7 too.", "rtl", "synth_asic"),
    ("Whatever you think.", "rtl", None),
])
def test_stop_tier(text, flavor, tier):
    assert stop_tier(text, flavor)[0] == tier


def test_contract_missing_then_draft_gate(tmp_path):
    root = make_study(tmp_path, status=None)
    assert first(root).phase == "contract"
    (root / "contract.md").write_text(CONTRACT.format(status="draft"))
    step = first(root)
    assert step.phase == "gate" and step.gate == "researcher" and step.blocking


def test_unclear_status_is_reported(tmp_path):
    root = make_study(tmp_path, status="approved by the agent")
    assert first(root).title == "Fix the contract's Status line"


def test_evidence_plan_entry_per_question(tmp_path):
    root = make_study(tmp_path, status="draft")
    text = (root / "contract.md").read_text().replace(
        "- Q2: function at `sim_rtl`, metrics `cycles_per_elem`.\n", "")
    (root / "contract.md").write_text(text)
    step = first(root)
    assert step.phase == "contract" and "Q2" in step.why


def test_module_plan_names():
    from agentsparse.dossier import docs

    path = Path("c.md")
    path.write_text("# c\n\nStatus: draft\n\n## 7. Module plan\n"
                    "- `abs_mag`: magnitude\n- `keep_filter`: one stage\n"
                    "| Module | Golden |\n|---|---|\n")
    assert planned_modules(docs.read(path)) == ["abs_mag", "keep_filter"]
    # once a bullet names its module in backticks, one without them names none (a note,
    # a removed module): tests/test_guide_repairs.py
    path.write_text("# c\n\nStatus: draft\n\n## 7. Module plan\n"
                    "- `abs_mag`: magnitude\n- keep_filter: one stage\n")
    assert planned_modules(docs.read(path)) == ["abs_mag"]
    path.write_text("# c\n\n## Module plan\n| Module | Golden |\n|---|---|\n"
                    "| `a_unit` | x |\n| `b_unit` | y |\n")
    assert planned_modules(docs.read(path)) == ["a_unit", "b_unit"]


def test_missing_planned_module_holds_back_evidence(tmp_path):
    root = make_study(tmp_path, hardware=False)
    found = guide.steps(guide.read(root, lint=False))
    assert found[0].phase == "modules" and "tiny_top" in found[0].title
    assert not any(s.phase in ("function", "cost", "dossier") for s in found)


def _no_git_framework(monkeypatch) -> None:
    """The framework as a downloaded archive: its version carries no commit."""
    from agentsparse.flow import framework
    from agentsparse.results import records as rec_mod

    def plain() -> str:
        return "0.2.0.dev0"

    plain.__wrapped__ = plain  # type: ignore[attr-defined]
    monkeypatch.setattr(rec_mod, "package_version", plain)
    monkeypatch.setattr(framework, "installed", plain)


def test_a_framework_outside_git_is_said_unknown_never_moved(tmp_path, monkeypatch):
    """asp next on an archive of the framework said "The framework moved since the last
    passing regression" and "records name no framework commit"; neither can be said."""
    from agentsparse.flow import check, framework

    _no_git_framework(monkeypatch)
    root = make_study(tmp_path)
    add(root, "function", "sim_rtl", SIM_OK)  # the last passing regression stands in
    state = guide.read(root, lint=False)
    assert state.framework_drift and state.framework_drift["unknown"]
    found = guide.steps(state)
    assert not any("framework" in s.title.lower() for s in found), [s.title for s in found]
    text = guide.render(state, found)
    assert "its commit cannot be determined: this agentsparse is not a git checkout" in text
    assert "moved" not in text.lower()
    report = {"installed": "0.2.0.dev0", "pin": "",
              "drift": framework.drift(root, results.load(root))}
    lines = check.render({**check.run(), "framework": report})
    assert "cannot be determined" in lines and "MOVED" not in lines


def test_ladder_from_golden_to_planned_tiers(tmp_path):
    root = make_study(tmp_path)
    titles = [s.title for s in guide.steps(guide.read(root, lint=False))]
    assert any("model" in t for t in titles) and any("sim_rtl" in t for t in titles)
    assert any("synth_fpga" in t for t in titles)
    step = first(root)
    assert step.commands == ["asp regress --through golden"]


def test_answered_ladder_moves_to_verdict_and_dossier(tmp_path):
    root = make_study(tmp_path)
    add(root, "function", "model", {"tests": (3, "count"), "passed": (3, "count")})
    add(root, "function", "sim_rtl", SIM_OK)
    add(root, "cost", "synth_fpga", {"lut": (9, "count"), "wns_ns": (1.0, "ns")})
    found = guide.steps(guide.read(root, lint=False))
    names = [s.phase for s in found]
    # results/records.jsonl is not "your work": no commit step for it alone
    assert "commit" not in names
    # no baseline declared: the cost record stands alone, which is said first
    assert found[0].phase == "baseline" and not found[0].commands
    assert "No baseline is declared" in found[0].why
    answer = found[1]
    assert answer.phase == "dossier" and "Q1" in answer.title and "Q2" in answer.title
    assert names[-1] == "review" and found[-1].gate == "researcher"
    (root / "verdict.md").write_text("# Verdict\n\n## Answer: Q1\n9 LUT.\n\n"
                                     "## Answer: Q2\n1.0 cycles per element.\n")
    found = guide.steps(guide.read(root, lint=False))
    # an uncommitted verdict.md is prose: it cannot make the next record dirty, so no
    # commit step for it (results.md, "Dirty", 2026-11-23)
    assert "commit" not in [s.phase for s in found]
    assert any(s.title.startswith("Cite records") for s in found)


def test_failed_and_dirty_and_unpaired(tmp_path):
    root = make_study(tmp_path)
    (root / "study.toml").write_text(STUDY_TOML + '\n[baseline]\nparams = {N = 1}\n')
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "baseline")
    add(root, "function", "sim_rtl", {"bit_exact": (False, "bool")}, ok=False)
    add(root, "cost", "synth_fpga", {"lut": (9, "count")})
    state = guide.read(root, lint=False)
    assert len(state.failed) == 1 and len(state.unpaired) == 1
    found = guide.steps(state)
    failed = next(s for s in found if "failed" in s.title)
    assert "retract" in " ".join(failed.commands)
    pair = next(s for s in found if s.phase == "baseline")
    assert "--role baseline" in pair.commands[0]
    add(root, "cost", "synth_fpga", {"lut": (7, "count")}, role="baseline")
    assert not guide.read(root, lint=False).unpaired


def test_uncommitted_work_comes_before_evidence(tmp_path):
    root = make_study(tmp_path)
    (root / "hw" / "rtl" / "tiny_top.sv").write_text(SV.replace("a + b", "b + a"))
    found = guide.steps(guide.read(root, lint=False))
    assert found[0].phase == "commit" and "hw/rtl/tiny_top.sv" in found[0].why


def test_stale_record_is_found(tmp_path):
    root = make_study(tmp_path)
    add(root, "function", "sim_rtl", SIM_OK)
    (root / "hw" / "rtl" / "tiny_top.sv").write_text(SV.replace("a + b", "a - b"))
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "change")
    state = guide.read(root, lint=False)
    assert len(state.stale) == 1
    step = next(s for s in guide.steps(state) if "stale" in s.title)
    assert step.commands == ["asp regress --through sim_rtl"]


def test_cli_text_and_json(tmp_path, capsys):
    root = make_study(tmp_path)
    assert cli.main(["-C", str(root), "next", "--no-lint"]) == 0
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("study tiny (rtl, harness none)")
    assert "NEXT" in out and "stop tier synth_fpga" in out
    assert cli.main(["-C", str(root), "next", "--no-lint", "--json"]) == 0
    import json

    data = json.loads(capsys.readouterr().out)
    assert data["state"]["contract"]["state"] == "approved"
    assert data["steps"][0]["commands"]


def test_brief_baseline_without_declaration(tmp_path):
    brief = BRIEF.replace("## Baseline\nunknown", "## Baseline\nThe same adder with N = 1.")
    root = make_study(tmp_path, brief=brief)
    titles = [s.title for s in guide.steps(guide.read(root, lint=False))]
    assert "Declare the brief's baseline in study.toml" in titles


def test_plan_naming_the_baseline_point_is_flagged(tmp_path):
    root = make_study(tmp_path)
    (root / "study.toml").write_text(STUDY_TOML + '\n[baseline]\nparams = {N = 1}\n')
    plan = (root / "contract.md").read_text()
    # the baseline clause describes the baseline: not read as the question's point
    (root / "contract.md").write_text(plan.replace(
        "metrics `lut`, `wns_ns`.", "metrics `lut`, `wns_ns`; baseline: N = 1."))
    found = guide.steps(guide.read(root, lint=False))
    assert not any("names the baseline point" in s.title for s in found)
    # the baseline's value as the entry's own point is flagged
    (root / "contract.md").write_text(plan.replace(
        "metrics `lut`, `wns_ns`.", "metrics `lut`, `wns_ns` at N = 1."))
    found = guide.steps(guide.read(root, lint=False))
    flag = next(s for s in found if "names the baseline point" in s.title)
    assert "N = 1" in flag.title and flag.phase == "contract"


def test_plan_metrics_are_the_names_after_metrics():
    from agentsparse.guide.state import plan_metrics

    text = ("behaviour at `sim_rtl`, metrics `bytes_read`, `requests`, at rows = 64; "
            "baseline: `mp_passthrough` (custom `baseline_job`)")
    assert plan_metrics(text) == ["bytes_read", "requests"]


def test_plan_metric_no_record_carries_is_flagged(tmp_path):
    root = make_study(tmp_path)
    (root / "contract.md").write_text((root / "contract.md").read_text().replace(
        "metrics `cycles_per_elem`", "metrics `cycles_per_element`"))
    add(root, "function", "sim_rtl", SIM_OK)
    found = guide.steps(guide.read(root, lint=False))
    flag = next(s for s in found if "no record carries" in s.title)
    assert "cycles_per_element" in flag.title


def test_a_metric_of_a_tier_not_yet_run_is_not_a_plan_to_fix(tmp_path):
    """The no-licence path: Q1 asks `lut` and `wns_ns` at synth_fpga, the yosys estimate gives
    `lut` only, Vivado is absent. asp next said "fix the plan and note it in decisions.md",
    and an agent that obeys edits an approved contract; what is missing is the tier."""
    root = make_study(tmp_path)
    add(root, "cost", "est_fpga", {"lut": (19, "count")})
    found = guide.steps(guide.read(root, lint=False))
    assert not any("no record carries" in s.title for s in found)
    step = next(s for s in found if "wns_ns" in s.title)
    assert "synth_fpga has not run" in step.title and step.phase == "cost"
    assert "fix the plan" not in step.why and "needs no change" in step.why
    # once the planned tier has run and still lacks the name, the plan is what to fix
    add(root, "cost", "synth_fpga", {"lut": (19, "count")})
    found = guide.steps(guide.read(root, lint=False))
    flag = next(s for s in found if "no record carries" in s.title)
    assert "wns_ns" in flag.title and flag.phase == "contract" and "fix the plan" in flag.why


def test_a_planned_tier_that_ran_and_failed_is_said_so(tmp_path):
    """A synth_fpga run that missed timing was "has not run"."""
    root = make_study(tmp_path)
    add(root, "cost", "est_fpga", {"lut": (19, "count")})
    add(root, "cost", "synth_fpga", {"lut": (19, "count"), "wns_ns": (-0.4, "ns")}, ok=False)
    step = next(s for s in guide.steps(guide.read(root, lint=False)) if "wns_ns" in s.title)
    assert "synth_fpga ran and failed" in step.title and "has not run" not in step.title
    assert "no passing record" in step.why and "needs no change" in step.why


def test_harness_job_records_count_as_evidence(tmp_path):
    """A harness record carries the job's knobs, not the study's parameters: it still
    answers its question (asp next must not ask for it again)."""
    root = make_study(tmp_path)
    (root / "contract.md").write_text((root / "contract.md").read_text().replace(
        "- Q2: function at `sim_rtl`, metrics `cycles_per_elem`.",
        "- Q2: behaviour at `sim_rtl`, metrics `port_efficiency`."))
    add(root, "behaviour", "sim_rtl", {"port_efficiency": (0.9, "fraction")},
        params={"rows": 64, "zero_frac": 0.5})
    titles = [s.title for s in guide.steps(guide.read(root, lint=False))]
    assert not any("behaviour evidence" in t for t in titles), titles


def test_a_later_record_hiding_metrics_is_flagged(tmp_path):
    root = make_study(tmp_path)
    add(root, "cost", "synth_fpga", {"lut": (9, "count"), "wns_ns": (1.0, "ns")})
    add(root, "cost", "synth_fpga", {"fmax_mhz": (450, "MHz")},
        tools={"clock_search": "binary"})  # a clock search
    # results.md: a clock search is its own kind of record and hides nothing
    assert not guide.read(root, lint=False).shadowed
    add(root, "cost", "synth_fpga", {"ff": (3, "count")})  # a re-run recording less
    state = guide.read(root, lint=False)
    assert state.shadowed and state.shadowed[0][1] == ["lut", "wns_ns"]  # Q1 asks for both
    assert not any(q.unknown_metrics for q in state.questions)
    step = next(s for s in guide.steps(state) if "hide metrics" in s.title)
    assert step.commands == ["asp regress --through synth_fpga"]


def test_accuracy_below_eval_is_questioned(tmp_path):
    root = make_study(tmp_path)
    (root / "contract.md").write_text((root / "contract.md").read_text().replace(
        "- Q2: function at `sim_rtl`", "- Q2: accuracy at `sim_rtl`"))
    titles = [s.title for s in guide.steps(guide.read(root, lint=False))]
    assert "Q2 is planned as accuracy at sim_rtl" in titles


def test_failed_run_cited_in_decisions_is_a_negative_result(tmp_path):
    root = make_study(tmp_path)
    add(root, "function", "sim_rtl", SIM_OK)
    rec = add(root, "cost", "synth_fpga", {"lut": (9, "count"), "wns_ns": (-0.4, "ns")},
              ok=False)
    state = guide.read(root, lint=False)
    assert len(state.failed) == 1
    titles = [s.title for s in guide.steps(state)]
    assert not any("Get cost evidence at synth_fpga" in t for t in titles)  # no re-ask
    short = rec["id"].rsplit("-", 1)[1]
    (root / "decisions.md").write_text(f"# Decisions\n\n## 2026-11-20: Timing missed\n"
                                       f"WNS -0.4 ns (`{short}`): too slow at 300 MHz.\n")
    state = guide.read(root, lint=False)
    assert not state.failed and [r["id"] for r in state.negative] == [rec["id"]]


# --- harness studies (every harness `asp harness sim` dispatches) --------------------------

BEHAVIOUR_PLAN = "- Q2: behaviour at `sim_rtl`, metrics `cycles`."


def harness_study(tmp_path: Path, name: str, *, unit: str | None = "tiny_top") -> Path:
    root = make_study(tmp_path)
    toml = STUDY_TOML.replace('name = "none"', f'name = "{name}"')
    if unit:
        toml = toml.replace('baseline = "none"', f'baseline = "none"\nunit = "{unit}"')
    (root / "study.toml").write_text(toml)
    (root / "contract.md").write_text((root / "contract.md").read_text().replace(
        "- Q2: function at `sim_rtl`, metrics `cycles_per_elem`.", BEHAVIOUR_PLAN))
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", name)
    return root


def every_command(root: Path) -> list[str]:
    return [c for s in guide.steps(guide.read(root, lint=False)) for c in s.commands]


@pytest.mark.parametrize("name", ["memory-path", "stream", "mem-ctrl", "operator"])
def test_behaviour_in_a_harness_is_asp_harness_sim(tmp_path, name):
    root = harness_study(tmp_path, name)
    cmds = every_command(root)
    assert not any("no harness yet" in c for c in cmds), cmds
    if name != "operator":
        assert "asp harness sim" in cmds
        return
    # an operator unit without a runtime descriptor measures its traffic at unit level
    assert any(c.startswith("asp harness sim --level unit") for c in cmds), cmds
    (root / "model" / "tiny_top.py").write_text("SIGNATURE = {}\n")
    assert "asp harness sim" in every_command(root)


def test_behaviour_command_per_harness():
    from agentsparse.guide.advice import command_for
    from agentsparse.guide.state import State

    def cmd(h: str, tier: str = "sim_rtl") -> str:
        return command_for("behaviour", tier, State(root=Path("."), study=None, harness=h))

    for h in ("memory-path", "stream", "mem-ctrl", "operator"):
        assert cmd(h) == "asp harness sim"
    assert "no harness yet" in cmd("none")
    assert "replay" in cmd("replay") and "no harness yet" not in cmd("replay")
    assert "no card path" in cmd("mem-ctrl", "fpga")
    assert "not inside flock" in cmd("operator", "fpga")
    assert cmd("memory-path", "fpga") == "asp deploy build && asp deploy run"


@pytest.mark.parametrize("name", ["stream", "mem-ctrl", "operator", "memory-path"])
def test_a_harness_study_without_its_unit_gets_the_starter_first(tmp_path, name):
    root = harness_study(tmp_path, name, unit=None)
    state = guide.read(root, lint=False)
    assert not state.harness_ready
    step = first(root)
    assert step.phase == "harness" and step.commands == ["asp harness init"]


def test_kernel_slot_without_a_seam_is_not_sent_to_harness_init(tmp_path):
    root = harness_study(tmp_path, "kernel-slot", unit=None)
    step = first(root)
    assert step.phase == "harness" and "[seam]" in step.why and not step.commands


def test_choosing_a_harness_names_all_five(tmp_path):
    root = make_study(tmp_path)
    (root / "contract.md").write_text((root / "contract.md").read_text().replace(
        "- Q2: function at `sim_rtl`, metrics `cycles_per_elem`.", BEHAVIOUR_PLAN))
    step = next(s for s in guide.steps(guide.read(root, lint=False))
                if s.title.startswith("Choose a harness"))
    for h in ("memory-path", "stream", "operator", "mem-ctrl", "replay"):
        assert h in step.commands[0], step.commands


def test_unpaired_stream_record_is_paired_by_harness_sim(tmp_path):
    root = harness_study(tmp_path, "stream")
    (root / "study.toml").write_text((root / "study.toml").read_text().replace(
        'baseline = "none"', 'baseline = "st_passthrough"'))
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "baseline")
    add(root, "behaviour", "sim_rtl", {"cycles": (100, "cycles")},
        params={"W": 8, "N": 4, "memory": "hbm_u280_banks2"})
    pair = next(s for s in guide.steps(guide.read(root, lint=False))
                if s.title.startswith("Pair "))
    assert pair.commands[0].startswith("asp harness sim")


def test_answer_step_names_the_id_column_and_the_planned_metrics(tmp_path):
    root = make_study(tmp_path)
    add(root, "function", "model", {"tests": (3, "count"), "passed": (3, "count")})
    add(root, "function", "sim_rtl", SIM_OK)
    add(root, "cost", "synth_fpga", {"lut": (9, "count"), "wns_ns": (1.0, "ns")})
    step = next(s for s in guide.steps(guide.read(root, lint=False))
                if s.title.startswith("Write the answer"))
    assert step.commands == ["asp results table --columns id,role,tier,lut,wns_ns,"
                             "cycles_per_elem"]


def test_worked_example_step_gives_the_git_rm_command(tmp_path, monkeypatch):
    # no template copy to compare with (no asp-new root commit, no site template): the
    # files count as unmodified (tests/test_guide_worked_example.py has the comparisons)
    monkeypatch.setattr("agentsparse.guide.state._example_reference", lambda root, rel: None)
    root = make_study(tmp_path)
    for rel in ("model/sparsify.py", "hw/rtl/keep_filter.sv", "tb/keep_filter/test_kf.py"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("# worked example\n")
    step = next(s for s in guide.steps(guide.read(root, lint=False))
                if s.title == "Replace the template's worked example")
    assert step.commands == ["git rm -r model/sparsify.py hw/rtl/keep_filter.sv "
                             "tb/keep_filter"]


@pytest.mark.parametrize("name", ["memory-path", "stream", "mem-ctrl", "operator", "replay"])
def test_fresh_harness_study_after_init_never_says_no_harness(tmp_path, capsys, name,
                                                              request):
    """`asp harness init` on a fresh study of each harness, then `asp next`: the harness
    is ready and no step says there is none."""
    if name == "replay":  # the replay harness imports the injector's spec parser
        request.getfixturevalue("needs_injector")
    root = harness_study(tmp_path, name, unit=None)
    assert cli.main(["-C", str(root), "harness", "init", "--harness", name]) == 0
    _git(root, "add", "-A")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    state = guide.read(root, lint=False)
    assert state.harness == name and state.harness_ready
    capsys.readouterr()
    assert cli.main(["-C", str(root), "next", "--no-lint", "--all"]) == 0
    assert "no harness yet" not in capsys.readouterr().out
