"""Points, kinds and clocks (results.md), and the dossier fixes found by cold-start user
agents: a clock search or a mutation run never hides the measurement at its point, records
at different clocks never pair, "unknown" in the brief is a stated answer, a cited failed
run is shown as a negative result, a mutation justification in a decision heading counts,
and one function says which records answer a plan entry (``dossier.evidence.answer``)."""

from __future__ import annotations

import re

import pytest

from agentsparse import dossier, results
from agentsparse.dossier import docs
from agentsparse.dossier.evidence import answer


def _q(text: str, n: int) -> str:
    """Question ``n``'s section of the audit (status, evidence bullets, author's statement)
    on one line, bullets joined by "; "."""
    sec = text.split(f"\n### Q{n}. ", 1)[1]
    sec = re.split(r"\n#{2,3} ", sec, maxsplit=1)[0]
    return "; ".join(ln[2:] if ln.startswith("- ") else ln
                     for ln in sec.splitlines() if ln.strip())



@pytest.fixture(autouse=True)
def _restore_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


BRIEF = """# s

## Unit
A cell.

## Landing spot
unknown

## Questions
1. Area and timing of the cell on the FPGA.
2. Is the testbench strong enough?
"""

CONTRACT = """# Contract

Status: **approved** (2026-11-20, by the researcher).

## 8. Evidence plan
- Q1: cost at `synth_fpga` (`lut`, `wns_ns`)
- Q2: function at `sim_rtl` (`mutation_score`)
"""


def make(tmp_path):
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "mul"\n'
                                     '[target]\nclk_mhz = 300\n')
    (root / "brief.md").write_text(BRIEF)
    (root / "contract.md").write_text(CONTRACT)
    return root


def add(root, **kw):
    kw.setdefault("link", "cost")
    kw.setdefault("tier", "synth_fpga")
    kw.setdefault("tools", {"vivado": "2023.2"})
    rec = results.record(root, **kw)
    results.append(root, rec)
    return rec


# ── kinds and clocks ────────────────────────────────────────────────────────────────────


def test_kind_and_clock_of_records():
    flow = {"link": "cost", "tier": "synth_fpga", "params": {"K": 4, "clk_mhz": 300.0},
            "metrics": {"lut": {"value": 9, "unit": "count"}},
            "note": "out-of-context at 300.0 MHz on xcu280"}
    note_only = {**flow, "params": {"K": 4}}
    search = {**note_only, "metrics": {"fmax_mhz": {"value": 450, "unit": "MHz"}},
              "tools": {"clock_search": "binary"},
              "note": "clock search: bracket [400, 500] MHz, converged"}
    mut = {**note_only, "link": "function", "tier": "sim_rtl",
           "metrics": {"mutants_total": {"value": 20, "unit": "count"}}}
    assert results.kind_of(flow) == "measurement" and results.clock_of(flow) == 300.0
    assert results.clock_of(note_only) is None  # note prose is never parsed for a clock
    assert results.kind_of(search) == "clock_search" and results.clock_of(search) is None
    assert results.kind_of({**search, "tools": {}}) == "measurement"  # no heuristic on metrics
    assert results.kind_of(mut) == "mutation"
    assert results.clock_of({**note_only, "params": {"CLK_MHZ": 250}}) == 250.0  # harness clock
    assert results.clock_of({**note_only, "params": {"clk_mhz": 200}, "note": ""}) == 200.0
    assert results.kind_of({**note_only, "tools": {"clock_search": "vivado"}}) == "clock_search"
    assert len({results.point_key(r) for r in (flow, search, mut)}) == 3


def test_a_clock_search_never_hides_the_cost_at_its_point(tmp_path):
    root = make(tmp_path)
    run = add(root, metrics={"lut": 9, "wns_ns": (0.8, "ns")}, params={"clk_mhz": 300.0},
              note="out-of-context at 300.0 MHz on xcu280")
    add(root, metrics={"fmax_mhz": (450.0, "MHz")},
        tools={"vivado": "2023.2", "clock_search": "binary"},
        note="clock search: bracket [400, 500] MHz, bracketed=True, converged=True")
    doc = dossier.build(root, lint=False).audit
    text = dossier.markdown(doc)
    q1 = _q(text, 1)
    assert "lut 9" in q1 and run["id"][-6:] in q1  # the measurement still answers Q1
    assert "| kind |" in text  # the clock search is its own row, named as such


def test_a_mutation_run_never_hides_the_function_record(tmp_path):
    root = make(tmp_path)
    add(root, link="function", tier="sim_rtl", metrics={"bit_exact": True, "vectors": 64})
    add(root, link="function", tier="sim_rtl",
        metrics={"mutants_total": 10, "mutants_killed": 9, "mutants_survived": (1, "count"),
                 "mutation_score": (0.9, "fraction")})
    rows = results.load(root)
    keys = {results.point_key(r) for r in rows}
    assert len(keys) == 2


def test_vs_baseline_never_pairs_different_clocks(tmp_path):
    root = make(tmp_path)
    add(root, metrics={"lut": 9}, params={"clk_mhz": 300.0})
    add(root, metrics={"lut": 5}, role="baseline", params={"clk_mhz": 250.0})
    pairs = results.vs_baseline(results.load(root), "lut", tier="synth_fpga")
    assert pairs[0]["baseline_id"] == ""
    add(root, metrics={"lut": 6}, role="baseline", params={"clk_mhz": 300.0})
    pairs = results.vs_baseline(results.load(root), "lut", tier="synth_fpga")
    assert pairs[0]["ratio"] == pytest.approx(1.5)
    # a clock search pairs only with a clock search
    add(root, metrics={"fmax_mhz": (400.0, "MHz")},
        tools={"vivado": "2023.2", "clock_search": "binary"})
    assert [p["baseline_id"] for p in results.vs_baseline(results.load(root), "fmax_mhz")] \
        == [""]


# ── brief, failed runs, mutation justification ──────────────────────────────────────────


def test_unknown_in_the_brief_is_shown_as_stated(tmp_path):
    assert not docs.is_template("unknown") and docs.is_template("TBD")
    root = make(tmp_path)
    text = dossier.markdown(dossier.build(root, lint=False).audit)
    glance = text.split("## Study at a glance")[1].split("##")[0]
    assert "| Landing spot | unknown |" in glance


def test_a_cited_failed_candidate_is_shown_as_a_negative_result(tmp_path):
    root = make(tmp_path)
    bad = add(root, metrics={"lut": 90, "wns_ns": (-0.4, "ns")}, ok=False,
              params={"clk_mhz": 300.0})
    add(root, metrics={"lut": 60, "wns_ns": (0.9, "ns")}, role="baseline",
        params={"clk_mhz": 300.0})
    text = dossier.markdown(dossier.build(root, lint=False).audit)
    q1 = _q(text, 1)
    assert "no candidate record at this tier is ok" in q1 and bad["id"][-6:] in q1
    (root / "verdict.md").write_text(f"# Verdict\n\n## Answer: Q1\nToo slow: WNS -0.4 ns "
                                     f"(`{bad['id'][-6:]}`).\n")
    text = dossier.markdown(dossier.build(root, lint=False).audit)
    q1 = _q(text, 1)
    assert "lut 90" in q1 and "negative result" in q1
    assert "**FAILED**" in text
    assert "run(s) failed (`ok: false`)" not in text  # not listed as an open failure


def test_a_justification_in_the_decision_heading_is_discussion_not_a_state(tmp_path):
    root = make(tmp_path)
    mut = add(root, link="function", tier="sim_rtl",
              metrics={"mutants_total": 10, "mutants_killed": 9,
                       "mutants_survived": (1, "count"), "mutation_score": (0.9, "fraction")})
    (root / "decisions.md").write_text(
        f"# Decisions\n\n## 2026-11-20: survivor of `{mut['id'][-6:]}` justified\n"
        "The surviving mutant removes a reset of a register the output never reads.\n")
    text = dossier.markdown(dossier.build(root, lint=False).audit)
    # since 2026-11-27 a heading's "justified" is no survivor's state: discussed only
    assert "1 survivor(s): 1 state not recorded; discussed in decisions.md (2026-11-20" in text
    assert "survivors justified" not in text


# ── one function for "which record answers this plan entry" ─────────────────────────────


def test_answer_is_what_the_verdict_uses(tmp_path):
    root = make(tmp_path)
    run = add(root, metrics={"lut": 9, "wns_ns": (0.8, "ns")}, params={"clk_mhz": 300.0})
    b = dossier.report.Builder(root, lint=False)
    b.build()
    ans = b.plan_answers[1]
    assert ans.status == "answered" and ans.chosen.tier == "synth_fpga"
    assert [r["id"] for r in ans.records] == [run["id"]]
    direct = answer(b.evidence, "cost", ["lut", "wns_ns"], None, "synth_fpga")
    assert [r["id"] for r in direct.records] == [run["id"]]
    none = answer(b.evidence, "cost", ["area_um2"], None, "route_asic")
    assert none.status == "none" and not none.records
    assert dossier.plan_answers(root)[1].records[0]["id"] == run["id"]
