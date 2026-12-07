"""``asp next`` lists a system check whose latest record is a soft pass (exit 3).

Since 2026-11-27 the soft verdicts of ``asp bridge system check`` (SENSITIVITY NOT SHOWN,
PASS ON A SUBSET, DECLARATIONS LOOSE, FORCED TOKENS, TOLERANCES SELF-CALIBRATED, ROUNDING
RULE NOT EXERCISED, ROUNDING RULE BY DECLARED EVIDENCE) keep stamping the record ok with a
note, and ``asp next`` lists each as a step naming the verdict and what would lift it.
Before, ``asp next`` left every system check out, so a soft pass read like a plain one
there."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from test_guide import SIM_OK, make_study

from agentsparse import guide, results
from agentsparse.bridge.system import record as sysrec
from agentsparse.bridge.system import verdicts as V
from agentsparse.guide import advice


def _doc(verdict: str, *, ok: bool = True, workload: str = "toy-a", **metrics: Any) -> dict:
    m = {"steps_checked": 8, "steps_total": 8, "subset": False, "blocks_exact": 8,
         "blocks_clean": 0, "blocks_tie": 0, "blocks_failed": 0, "ties": 0,
         "controls": 3, "controls_caught": 3, "forced_steps": 0,
         "rule_unexercised_exact": 0, "rule_declared_evidence": 0, "declarations_loose": 0}
    m.update(metrics)
    return {"rung": "1", "verdict": verdict, "ok": ok, "metrics": m,
            "inputs": {"run": {"executor": "csim", "path": f"runs/{workload}",
                               "run_json_sha256": "ab" * 32, "workload": workload},
                       "manifest": {"sha256": "cd" * 32}}}


def _study(tmp_path: Path, *docs: dict) -> Path:
    root = make_study(tmp_path)
    results.append(root, results.record(root, link="function", tier="sim_rtl",
                                        metrics=SIM_OK, params={"W": 8, "N": 4},
                                        unit="tiny_top", tools={"t": "1"}))
    for i, doc in enumerate(docs):
        rec = sysrec.build(root, doc, name="tinysys")
        rec["ts"] = f"2026-11-27T10:00:{i:02d}-0500"  # in order, whatever the clock says
        results.append(root, rec)
    return root


def test_the_soft_verdicts_are_read_from_the_record():
    rec = sysrec.build(None, _doc("PASS ON A SUBSET (steps 0-3 of 8); SENSITIVITY NOT SHOWN "
                                  "for: scale_lsb; DECLARATIONS LOOSE at: q_attn, q_mlp; "
                                  "ROUNDING RULE NOT EXERCISED at: q_out",
                                  steps_checked=4, subset=True, controls_caught=2,
                                  declarations_loose=2, rule_unexercised_exact=1),
                       name="tinysys")
    assert rec["ok"] is True
    got = sysrec.soft_verdicts(rec)
    assert [v for v, _, _ in got] == ["PASS ON A SUBSET", "SENSITIVITY NOT SHOWN",
                                      "DECLARATIONS LOOSE", "ROUNDING RULE NOT EXERCISED"]
    details = {v: d for v, d, _ in got}
    assert details["PASS ON A SUBSET"] == "4 of 8 steps checked"
    assert details["SENSITIVITY NOT SHOWN"] == "2 of 3 controls caught; not caught: scale_lsb"
    assert details["DECLARATIONS LOOSE"] == "q_attn, q_mlp"
    assert details["ROUNDING RULE NOT EXERCISED"] == "q_out"
    assert all(lift for _, _, lift in got)
    assert rec["metrics"]["steps_total"] == {"value": 8, "unit": "count"}  # stored form
    for verdict, extra in (("PASS, FORCED TOKENS (8 of 8 steps)", {"forced_steps": 8}),
                           ("PASS, TOLERANCES SELF-CALIBRATED", {}),
                           ("PASS, ROUNDING RULE BY DECLARED EVIDENCE at: q1", {
                               "rule_declared_evidence": 1})):
        one = sysrec.soft_verdicts(sysrec.build(None, _doc(verdict, **extra), name="s"))
        assert len(one) == 1 and one[0][0] in verdict, (verdict, one)
    # a plain pass, a failure and no verdict carry none
    assert sysrec.soft_verdicts(sysrec.build(None, _doc("PASS"), name="s")) == []
    assert sysrec.soft_verdicts(sysrec.build(None, _doc("FAIL", ok=False), name="s")) == []


def test_asp_next_lists_a_soft_system_check_as_a_step_that_blocks_nothing(tmp_path):
    root = _study(tmp_path, _doc("PASS, SENSITIVITY NOT SHOWN for: no control was run",
                                 controls=0, controls_caught=0))
    state = guide.read(root, lint=False)
    found = guide.steps(state)
    soft = [s for s in found if s.phase == "system"]
    assert len(soft) == 1 and not soft[0].blocking
    assert soft[0].title == "System check of toy-a passed softly: SENSITIVITY NOT SHOWN"
    assert "(no control was run). To lift it: run the manifest's default controls" in \
        soft[0].why
    assert found.index(soft[0]) < len(found) - 1  # later steps still listed
    text = advice.render(state, found, limit=50)
    assert "[system] System check of toy-a passed softly" in text
    # the record stays ok
    assert [r["ok"] for r in results.load(root) if sysrec.is_system_check(r)] == [True]
    assert state.to_dict()["evidence"]["system_soft"][0]["verdicts"] == [
        "SENSITIVITY NOT SHOWN"]


def test_a_later_plain_pass_of_the_same_run_lifts_the_step(tmp_path):
    root = _study(tmp_path, _doc("PASS ON A SUBSET (steps 0-3 of 8)", steps_checked=4,
                                 subset=True),
                  _doc("PASS"),
                  _doc("PASS, FORCED TOKENS (8 of 8 steps)", workload="toy-b", forced_steps=8))
    state = guide.read(root, lint=False)
    soft = [s for s in guide.steps(state) if s.phase == "system"]
    assert [s.title for s in soft] == ["System check of toy-b passed softly: FORCED TOKENS"]
    assert "8 of 8 steps forced" in soft[0].why and "free-running run" in soft[0].why


def test_a_later_gap_pass_of_the_same_run_replaces_the_earlier_and_is_listed(tmp_path):
    """Found 2026-11-27: PASS WITH GAPS is exit 3 too, and was not listed, so a
    self-calibrated check followed by a gap pass of the same run gave no step at all."""
    gaps_doc = _doc("PASS WITH GAPS")
    gaps_doc["gaps"] = ["no probe o_in_codes: ties found by search"]
    root = _study(tmp_path, _doc("PASS, TOLERANCES SELF-CALIBRATED"), gaps_doc)
    soft = [s for s in guide.steps(guide.read(root, lint=False)) if s.phase == "system"]
    assert [s.title for s in soft] == ["System check of toy-a passed softly: PASS WITH GAPS"]
    assert "(no probe o_in_codes: ties found by search). To lift it: close each gap" in \
        soft[0].why


def test_a_qualified_pass_with_gaps_lists_both():
    """A verdict that leads with a qualifier does not name its gaps; the note lists them,
    so asp next names both."""
    doc = _doc("PASS, SENSITIVITY NOT SHOWN for: no control was run", controls=0,
               controls_caught=0)
    doc["gaps"] = ["control round_rule not applied: nothing to plant"]
    rec = sysrec.build(None, doc, name="tinysys")
    assert rec["note"].endswith("; gaps: control round_rule not applied: nothing to plant")
    assert [v for v, _, _ in sysrec.soft_verdicts(rec)] == [V.SENSITIVITY, V.GAPS]


# ── found 2026-11-27: names that hold verdict words ───────────────────────────────────


TRICKY = [
    ("PASS, DECLARATIONS LOOSE at: PASSTHRU_q", {"declarations_loose": 1},
     [V.LOOSE], "PASSTHRU_q"),
    ("PASS, SENSITIVITY NOT SHOWN for: drop_append:layer=PASS1", {"controls_caught": 2},
     [V.SENSITIVITY], "drop_append:layer=PASS1"),
    ("PASS, ROUNDING RULE NOT EXERCISED at: FAIL_q, PASS WITH GAPS_q",
     {"rule_unexercised_exact": 2}, [V.RULE_NOT_EXERCISED], "FAIL_q, PASS WITH GAPS_q"),
    ("PASS ON A SUBSET (steps 0-3 of 8); SENSITIVITY NOT SHOWN for: "
     "PASS ON A SUBSET:op=x, FORCED TOKENS_ctl", {"steps_checked": 4, "subset": True,
                                                   "controls_caught": 1},
     [V.SUBSET, V.SENSITIVITY], "PASS ON A SUBSET:op=x, FORCED TOKENS_ctl"),
]


def test_names_holding_verdict_words_do_not_hide_or_invent_a_verdict():
    """A quantiser or control whose name holds PASS, FAIL or another verdict's words: the
    record carries its verdict (tools.system_verdict), and a record written before that
    field is read from its note strictly (PASS only where a verdict can start)."""
    for verdict, metrics, names, listed in TRICKY:
        rec = sysrec.build(None, _doc(verdict, **metrics), name="tinysys")
        assert rec["tools"][V.VERDICT_TOOL] == verdict
        old = {**rec, "tools": {k: v for k, v in rec["tools"].items()
                                if k != V.VERDICT_TOOL}}  # as records before the field
        for r in (rec, old):
            got = sysrec.soft_verdicts(r)
            assert [v for v, _, _ in got] == names, (verdict, got)
            assert listed in got[-1][1], (verdict, got)
        assert V.of_note(old["note"]) == verdict
    # a plain pass whose leads are empty and a note that holds no verdict
    assert V.of_note("PASS: teacher-forced check of 8 steps: ...") == "PASS"
    assert V.of_note("NOTHING JUDGED: NO VERDICT: teacher-forced check of 0 steps") == ""
