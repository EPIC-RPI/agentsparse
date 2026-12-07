"""How the dossier reads the contract's evidence plan against the records (a cold-start
user's study showed "no evidence yet" for two questions with eighteen passing records).

Both directions: an entry in the grammar the study-contract skill teaches is matched to the
records that answer it, whatever else its parenthesis names in backticks (module names,
harness units, files are not metric names); and an entry the parser cannot read is shown
as unreadable, with the reason, never as "no evidence yet"."""

from __future__ import annotations

import re

import pytest

from agentsparse import dossier, results
from agentsparse.dossier import docs
from agentsparse.project.tiers import TIER_ORDER


@pytest.fixture(autouse=True)
def _restore_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


BRIEF = """# s

## Unit
A packing unit.

## Landing spot
unknown

## Questions
1. Does the unit match its golden model?
2. Is the throughput under backpressure that of the passthrough?
"""


def make(tmp_path, plan: str):
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "pack_top"\n'
                                     '[target]\nclk_mhz = 300\n')
    (root / "brief.md").write_text(BRIEF)
    (root / "contract.md").write_text("# Contract\n\nStatus: **approved** (2026-11-25, by "
                                      "the researcher).\n\n## 8. Evidence plan\n" + plan)
    return root


def add(root, **kw):
    kw.setdefault("tools", {"verilator": "5.0"})
    rec = results.record(root, **kw)
    results.append(root, rec)
    return rec


def passing(root):
    """Passing records of both questions' links at `sim_rtl` (what the study had)."""
    f = add(root, link="function", tier="sim_rtl", metrics={"bit_exact": True, "vectors": 64})
    b = add(root, link="behaviour", tier="sim_rtl",
            metrics={"latency_cycles": 2, "cycles": (4098, "count")})
    return f, b


def page_one_status(text: str, n: int) -> str:
    row = next(ln for ln in text.splitlines() if ln.startswith(f"| Q{n} |"))
    return row.split("|")[3].strip()


# The study's own section 8, verbatim but for its module names.
STUDY_PLAN = (
    "- Q1: function at `sim_rtl` (cocotb unit tests for `pack_thresh`, `pack_ctrl`, and "
    "`pack_top` against Python golden models).\n"
    "- Q2: behaviour at `sim_rtl` (`asp harness sim` comparing `pack_top` vs "
    "`st_passthrough` on `n = 4096` full/sink); cost at `est_fpga` (Yosys LUT/FF estimate "
    "for `pack_top`).\n")


def test_backticked_module_names_are_not_metric_names(tmp_path):
    root = make(tmp_path, STUDY_PLAN)
    f, b = passing(root)
    d = dossier.build(root, lint=False)
    text = dossier.markdown(d.brief)
    assert page_one_status(text, 1).startswith("answered at `sim_rtl`"), text
    assert page_one_status(text, 2).startswith("answered at `sim_rtl`"), text
    answers = dossier.plan_answers(root)
    assert [r["id"] for r in answers[1].records] == [f["id"]]
    assert [r["id"] for r in answers[2].records] == [b["id"]]


def test_the_skill_grammar_is_matched(tmp_path):
    # the two example lines of the study-contract skill, section 8
    root = make(tmp_path,
                "- Q1: function at `sim_rtl`, metrics `bit_exact`, `vectors`; baseline: "
                "the golden model; expected: every vector equal.\n"
                "- Q2: behaviour at `sim_rtl`, metrics `latency_cycles`, at N = 16; "
                "baseline: `st_passthrough`; expected: 2 cycles.\n")
    f, b = passing(root)
    plan = docs.evidence_plan(docs.read(root / "contract.md"), TIER_ORDER)
    assert plan[1].metrics == ["bit_exact", "vectors"]
    assert plan[2].metrics == ["latency_cycles"]
    text = dossier.markdown(dossier.build(root, lint=False).brief)
    assert page_one_status(text, 1).startswith("answered at `sim_rtl`")


def test_the_parenthesis_form_still_names_metrics(tmp_path):
    # the form older contracts use: metric names in a parenthesis, no word "metrics"
    root = make(tmp_path, "- Q1: function at `sim_rtl` (`vectors`)\n"
                          "- Q2: behaviour at `sim_rtl` (`latency_cycles`)\n")
    passing(root)
    b = dossier.report.Builder(root, lint=False)
    b.build()
    assert b.plan_answers[1].metrics == ["vectors"]
    assert b.plan_answers[2].metrics == ["latency_cycles"]


def test_asp_next_and_the_dossier_read_one_metrics_rule():
    from agentsparse.guide import state

    text = ("function at `sim_rtl`, metrics `bit_exact`, `cycles_per_elem`; baseline: "
            "`st_passthrough`; expected: 1.0 cycles/elem.")
    assert state.plan_metrics(text) == docs.plan_metrics(text) == ["bit_exact",
                                                                   "cycles_per_elem"]


@pytest.mark.parametrize("line, why", [
    # a heading-like Q line the entry grammar does not read
    ("- Q1 (amendment 2026-11-24): function at `sim_rtl`.\n", r"does not read as `Q1:"),
    # an entry with no link word and no tier
    ("- Q1: the testbench compares every vector with the golden model.\n",
     r"names no `<link> at `<tier>`` pair"),
    # a metrics clause naming a metric no record carries
    ("- Q1: function at `sim_rtl`, metrics `bitexact`; baseline: none.\n",
     r"no record carries .*`bitexact`"),
])
def test_an_unreadable_entry_is_reported_as_unreadable(tmp_path, line, why):
    root = make(tmp_path, line + "- Q2: behaviour at `sim_rtl`, metrics `latency_cycles`.\n")
    # Q1's question words name no link, so a guess cannot stand in for the plan entry
    (root / "brief.md").write_text(BRIEF.replace("Does the unit match its golden model?",
                                                 "Is the packing right?"))
    passing(root)
    d = dossier.build(root, lint=False)
    page = dossier.markdown(d.brief)
    audit = dossier.markdown(d.audit)
    status = page_one_status(page, 1)
    assert "no evidence" not in status.lower() and "unreadable" in status, status
    q1 = audit.split("\n### Q1. ", 1)[1].split("\n### Q2. ", 1)[0]
    assert re.search(why, q1), q1
    assert "No evidence yet: Q1" not in page
    assert page_one_status(page, 2).startswith("answered at `sim_rtl`")


def test_a_stated_metric_with_nothing_at_its_tier_yet_is_no_evidence(tmp_path):
    # the other direction: records of the link at another tier (the golden model's) are not
    # a mismatch with a plan at sim_rtl that has not run yet
    root = make(tmp_path, "- Q1: function at `sim_rtl`, metrics `bit_exact`.\n"
                          "- Q2: behaviour at `sim_rtl`, metrics `latency_cycles`.\n")
    add(root, link="function", tier="model", metrics={"tests": (7, "count"),
                                                      "passed": (7, "count")})
    page = dossier.markdown(dossier.build(root, lint=False).brief)
    assert page_one_status(page, 1) == "no evidence yet"
    assert page_one_status(page, 2) == "no evidence yet"


def test_asp_next_calls_an_unreadable_entry_what_the_dossier_calls_it(tmp_path):
    """A ``- Q1 (amendment ...):`` line read in asp next as
    "evidence plan has no entry for Q1" / "no plan entry yet" while the dossier said
    "plan entry unreadable". One wording, with the dossier's reason."""
    from agentsparse.guide import advice, state

    full = BRIEF + ("\n## Workload\nunknown\n\n## Baseline\nunknown\n\n## Limits\n"
                    "Stop at `sim_rtl`.\n")
    root = make(tmp_path, "- Q1 (amendment 2026-11-24): function at `sim_rtl`.\n"
                          "- Q2: behaviour at `sim_rtl`, metrics `latency_cycles`.\n")
    (root / "brief.md").write_text(full)
    s = state.read(root, lint=False)
    found = advice.steps(s)
    text = advice.render(s, found)
    why = docs.plan_unreadable(docs.read(root / "contract.md"), TIER_ORDER)[1]
    assert "no entry for Q1" not in text and "no plan entry yet" not in text, text
    assert "plan entry unreadable" in text and why in text, text
    assert s.plan_missing == [1] and s.plan_unreadable == {1: why}
    # a question with no line at all still reads as missing
    (tmp_path / "b").mkdir()
    root2 = make(tmp_path / "b", "- Q2: behaviour at `sim_rtl`, metrics `latency_cycles`.\n")
    (root2 / "brief.md").write_text(full)
    s2 = state.read(root2, lint=False)
    assert "evidence plan has no entry for Q1" in advice.render(s2, advice.steps(s2))


def test_asp_next_calls_an_entry_without_a_pair_unreadable_too(tmp_path):
    from agentsparse.guide import advice, state

    root = make(tmp_path, "- Q1: the testbench compares every vector with the golden.\n"
                          "- Q2: behaviour at `sim_rtl`, metrics `latency_cycles`.\n")
    s = state.read(root, lint=False)
    assert s.plan_unreadable == {1: docs.NO_PAIR}
    q1 = next(ln for ln in advice.render(s, advice.steps(s)).splitlines()
              if ln.strip().startswith("Q1 "))
    assert "plan entry unreadable" in q1, q1
