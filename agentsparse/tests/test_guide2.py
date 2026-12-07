"""``asp next`` for a study that starts with accuracy: several ``link at tier`` pairs per
plan entry, a link that does not fit its tier, no guessed link before the plan, the
brief's ``Phase:`` line, a phase without hardware, skipped golden tests, contract keys no
longer read (brief.md 1.1, amended)."""

from __future__ import annotations

import json

from test_guide import BRIEF, CONTRACT, _git, add, make_study

from agentsparse import guide
from agentsparse.dossier import docs
from agentsparse.guide.advice import render
from agentsparse.guide.state import phase_line, phase_tiers
from agentsparse.project.tiers import TIER_ORDER


def _plan(text: str) -> dict[int, docs.PlanEntry]:
    path_doc = docs.Document(path=None, exists=True,  # type: ignore[arg-type]
                             sections={"evidence plan": text})
    return docs.evidence_plan(path_doc, TIER_ORDER)


def test_plan_entry_with_several_pairs():
    plan = _plan("- Q1: function at `model`; accuracy at `eval`, metrics `ppl`.\n"
                 "- Q2: cost at `route_asic` and `route_fpga` (`lut`).\n"
                 "- Q3: accuracy at `eval` (`ppl`) set against cost at `route_asic`.\n"
                 "- Q4: behaviour at `fpga`, set against `sim_rtl` and the `model`.\n")
    assert plan[1].pairs == [("function", "model"), ("accuracy", "eval")]
    assert (plan[1].link, plan[1].tier) == ("function", "model")
    assert plan[2].pairs == [("cost", "route_asic"), ("cost", "route_fpga")]
    assert plan[3].pairs == [("accuracy", "eval"), ("cost", "route_asic")]
    assert plan[4].pairs == [("behaviour", "fpga")]  # "set against" is not a pair


def test_plan_entry_without_a_pair_reads_as_before():
    # the critique's C15 wording: the first link word has no "at": it is not paired
    plan = _plan("- Q2: `function` (exhaustive golden tests) and `accuracy` at `eval`, "
                 "metrics `ppl`.\n- Q3: cost, `synth_fpga`, metric `lut`.\n")
    assert plan[2].pairs == [("accuracy", "eval")] and plan[2].link == "accuracy"
    assert plan[3].pairs == [("cost", "synth_fpga")]  # old reading: first link, first tier


def test_each_pair_is_a_rung_and_a_misfit_is_flagged(tmp_path):
    contract = CONTRACT.replace("- Q2: function at `sim_rtl`, metrics `cycles_per_elem`.",
                                "- Q2: function at `eval`; cost at `est_fpga`, metric `lut`.")
    root = make_study(tmp_path)
    (root / "contract.md").write_text(contract.format(status="approved"))
    state = guide.read(root, lint=False)
    q2 = state.questions[1]
    assert q2.pairs == [("function", "eval"), ("cost", "est_fpga")]
    assert q2.misfits == [("function", "eval")]
    found = guide.steps(state)
    titles = [s.title for s in found]
    assert "Q2's plan pairs function with eval" in titles
    assert any("cost evidence at est_fpga" in t for t in titles)
    assert not any("function evidence at eval" in t for t in titles)
    assert "planned function at eval; cost at est_fpga" in render(state, found)


def test_no_guessed_link_before_the_plan(tmp_path):
    root = make_study(tmp_path, status=None)
    state = guide.read(root, lint=False)
    assert all(q.link is None for q in state.questions)
    text = render(state, guide.steps(state))
    assert "guessed" not in text and "no plan entry yet" in text


def test_phase_line_is_read():
    limits = ("Phase: 1 (golden and accuracy), stop at `eval`.\nThe study stops at "
              "`route_fpga`; no card.")
    assert phase_line(limits)[0] == "1 (golden and accuracy), stop at `eval`"
    tier, _, phase, final = phase_tiers(limits, "rtl")
    assert (tier, final) == ("eval", "route_fpga") and phase.startswith("1 (golden")
    # no Phase: line: Limits as before (a "Phase 1 stops at" sentence is not one)
    assert phase_tiers("Phase 1 stops at `eval`. No card.", "rtl") == ("eval", "`eval`", "",
                                                                      "eval")
    assert phase_tiers("- **Phase:** RTL, stop at `sim_rtl`\n\nStop at `fpga`.",
                       "rtl")[0::3] == ("sim_rtl", "fpga")


ACC_BRIEF = BRIEF.replace("1. LUTs and WNS at 300 MHz.\n2. Cycles per element.",
                          "1. Perplexity at matched bytes.\n2. Bytes per token.")
ACC_PLAN = ("- Q1: accuracy at `eval`, metrics `ppl`.\n"
            "- Q2: function at `model`, metrics `bytes_read`.\n")


def _accuracy_study(tmp_path, limits: str = "Stop at `eval`. No card."):
    root = make_study(tmp_path, brief=ACC_BRIEF.replace(
        "Stop at `synth_fpga`. No bitstream, no card. Open.", limits), hardware=False)
    contract = CONTRACT.split("## 8. Evidence plan")[0] + "## 8. Evidence plan\n" + ACC_PLAN
    (root / "contract.md").write_text(contract.format(status="approved")
                                      .replace("- `tiny_top`", "- `tiny_top`\n- `tiny_sub`"))
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "plan")
    return root


def test_a_phase_without_hardware_asks_for_eval_points(tmp_path):
    root = _accuracy_study(tmp_path)
    state = guide.read(root, lint=False)
    assert state.no_hardware
    found = guide.steps(state)
    phases = [s.phase for s in found]
    assert "modules" not in phases and "harness" not in phases
    assert found[0].title.startswith("Get function evidence at model")
    ev = next(s for s in found if s.phase == "accuracy")
    assert ev.title == "Run the eval points of Q1, then asp results import"
    assert "asp results import DIR" in ev.commands[0] and ev.gate == ""  # Limits stop at eval
    assert "no hardware" in render(state, found)


def test_a_hardware_plan_still_asks_for_modules(tmp_path):
    root = _accuracy_study(tmp_path)
    (root / "contract.md").write_text((root / "contract.md").read_text().replace(
        "function at `model`", "function at `sim_rtl`"))
    state = guide.read(root, lint=False)
    assert not state.no_hardware
    assert any(s.phase == "modules" for s in guide.steps(state))


def test_phase_line_stop_at_eval_defers_hardware_questions(tmp_path):
    root = _accuracy_study(tmp_path, limits="Phase: accuracy first, stop at `eval`.\n\n"
                           "Stop at `route_fpga`; no card.")
    (root / "contract.md").write_text((root / "contract.md").read_text().replace(
        "function at `model`", "cost at `route_fpga`"))
    state = guide.read(root, lint=False)
    assert (state.stop_tier, state.final_tier, state.no_hardware) == ("eval", "route_fpga",
                                                                      True)
    found = guide.steps(state)
    assert not any("above the brief's stop tier" in s.title for s in found)
    assert not any(s.phase in ("modules", "harness") for s in found)
    assert "phase 'accuracy first, stop at `eval`' stops at eval" in render(state, found)


def test_skipped_agreement_test_is_open(tmp_path):
    root = make_study(tmp_path)
    skipped = json.dumps([{"test": "model/test_x.py::test_agrees_with_the_policy",
                           "reason": "could not import 'torch_model_injector'"}])
    add(root, "function", "model", {"tests": (5, "count"), "passed": (4, "count"),
                                    "skipped": (1, "count")},
        tools={"python": "3.12", "skipped_tests": skipped})
    state = guide.read(root, lint=False)
    assert state.golden_skips == [("model/test_x.py::test_agrees_with_the_policy",
                                   "could not import 'torch_model_injector'")]
    step = next(s for s in guide.steps(state) if s.phase == "function")
    assert step.title == "The agreement check with the policy did not run"
    assert "injector_python" in step.why


def test_contract_key_no_longer_read_gets_one_notice(tmp_path):
    root = make_study(tmp_path)
    (root / "contract.md").write_text(CONTRACT.format(status="approved")
                                      + "\n## 9. Boundary and state\n- `max_modules`: 4\n")
    found = guide.steps(guide.read(root, lint=False))
    notes = [s for s in found if "no tool reads it" in s.title]
    assert len(notes) == 1 and "`max_modules`" in notes[0].title
