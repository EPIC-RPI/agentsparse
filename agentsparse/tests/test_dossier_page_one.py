"""Page one of the dossier tells the truth: the brief's Unit paragraph whole, power never
read as energy, one row one design point, ratios inside the flow's spread marked, stale
counts explained, a question's records under another link named. Every number in these
synthetic studies is made up."""

from __future__ import annotations

import pytest

from agentsparse import dossier, results
from agentsparse.dossier import brief as brief_mod
from agentsparse.dossier import present, staleness


@pytest.fixture(autouse=True)
def _restore_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def add(root, **kw):
    kw.setdefault("tools", {"t": "1"})
    rec = results.record(root, **kw)
    results.append(root, rec)
    return rec


def make_study(tmp_path, brief: str, contract: str, name: str = "s"):
    root = tmp_path / name
    root.mkdir()
    (root / "study.toml").write_text(f'[study]\nname = "{name}"\ntop = "unit"\n'
                                     '[target]\nclk_mhz = 300\n')
    (root / "brief.md").write_text(brief)
    (root / "contract.md").write_text(contract)
    return root


BRIEF = """# s

## Unit
{unit}

## Landing spot
Inside a MAC array.

## Workload
A small model.

## Baseline
The exact unit.

## Questions
1. Power and cycles against K.
2. Bytes read against K, against the baseline.
"""

CONTRACT = """# Contract

Status: **approved** (2026-11-20).

## 8. Evidence plan
- Q1: cost at `route_asic` (`power_dyn_w`, `area_um2`) at K = 2, 4.
- Q2: behaviour at `sim_rtl` (`bytes_read`) at K = 2, 4.
"""


def page(root) -> str:
    return dossier.markdown(dossier.build(root, lint=False).brief)


# --- 1. the Unit line --------------------------------------------------------------------


def test_unit_paragraph_is_shown_whole_without_its_quote_marker():
    body = ("> Two units for the slot. `a`: reads keys and scores them.\n"
            "> `b`: reads values and sums them.\n\nA second paragraph.")
    para = brief_mod.unquoted_paragraph(body)
    assert para == ("Two units for the slot. `a`: reads keys and scores them. `b`: reads "
                    "values and sums them.")
    assert brief_mod.bounded_paragraph(para) == para  # whole: both units named


def test_a_long_unit_paragraph_is_cut_at_a_sentence_end_and_says_so():
    para = " ".join(f"Sentence number {i} says something about the unit." for i in range(30))
    out = brief_mod.bounded_paragraph(para, limit=200)
    cut, _, tail = out.partition(" … ")
    assert cut.endswith("the unit.") and len(cut) <= 200
    assert tail == "(the rest of the paragraph is in brief.md)"


def test_unit_line_on_page_one(tmp_path):
    root = make_study(tmp_path, BRIEF.format(unit="> One unit. It does a thing.\n> Then "
                                             "another."), CONTRACT)
    add(root, link="cost", tier="route_asic", metrics={"area_um2": 10.0},
        params={"K": 2, "clk_mhz": 300})
    text = page(root)
    assert "- **Unit.** One unit. It does a thing. Then another.\n" in text


# --- 2. power is not energy -----------------------------------------------------------------


def _power_study(tmp_path, *, cycles: bool):
    root = make_study(tmp_path, BRIEF.format(unit="A unit."), CONTRACT)
    for k, p in ((2, 0.002), (4, 0.003)):
        add(root, link="cost", tier="route_asic", metrics={"power_dyn_w": p,
                                                           "area_um2": 40.0 + k},
            params={"K": k, "clk_mhz": 300}, workload="default-activity")
        if cycles and k == 2:
            add(root, link="function", tier="sim_rtl", metrics={"cycles_per_elem": 2.0},
                params={"K": k})
    return root


def test_power_column_names_the_time_column_beside_it(tmp_path):
    text = page(_power_study(tmp_path, cycles=True))
    line = next(ln for ln in text.splitlines() if "alone is not energy" in ln)
    assert "Cycles / elem column (`sim_rtl`, in cycles: divide by the clock)" in line
    assert "not measured at K = 4" in line
    assert "no record states energy" in line


def test_power_without_time_says_power_alone_is_not_energy(tmp_path):
    text = page(_power_study(tmp_path, cycles=False))
    assert ("Dyn. power (mW) alone is not energy: energy per vector also needs the time "
            "per vector, which this table does not show") in text


# --- 3. one row, one design point -----------------------------------------------------------


def test_an_unnamed_parameter_follows_the_cells_already_shown(tmp_path):
    """Cost records exist at SINK = 1 only; behaviour records at SINK = 1 and, newer, at
    SINK = 0. The behaviour column shows SINK = 1, so the row is one design point."""
    root = make_study(tmp_path, BRIEF.format(unit="A unit."), CONTRACT)
    for k in (2, 4):
        add(root, link="cost", tier="route_asic", metrics={"area_um2": 50.0 + k},
            params={"K": k, "SINK": 1, "clk_mhz": 300})
        add(root, link="cost", tier="route_asic", metrics={"area_um2": 40.0},
            params={"K": k, "SINK": 1, "clk_mhz": 300}, role="baseline")
    for sink in (1, 0):  # the SINK = 0 records are the newest
        for k in (2, 4):
            add(root, link="behaviour", tier="sim_rtl", metrics={"bytes_read": 100 * k + sink},
                params={"K": k, "SINK": sink})
    d = dossier.build(root, lint=False)
    text = dossier.markdown(d.brief)
    assert "| K = 2 | 52 (×1.30) | 201 |" in text  # SINK = 1, not the newer 200
    assert "SINK = 1 (also recorded: SINK = 0)" in text
    assert "One row is not one measurement" not in text


# --- 5. within the flow's spread ------------------------------------------------------------


def test_within_flow_spread_only_where_a_spread_is_stated():
    assert present.within_spread("area_um2", "route_asic", 1.0113)
    assert present.within_spread("area_um2", "route_asic", 0.988)
    assert not present.within_spread("area_um2", "route_asic", 1.04)
    assert not present.within_spread("area_um2", "synth_asic", 1.001)  # none stated there
    assert not present.within_spread("lut", "route_fpga", 1.001)


def test_spread_mark_on_a_table_cell(tmp_path):
    root = make_study(tmp_path, BRIEF.format(unit="A unit."), CONTRACT)
    for k, area in ((2, 101.0), (4, 120.0)):
        add(root, link="cost", tier="route_asic", metrics={"area_um2": area},
            params={"K": k, "clk_mhz": 300})
        add(root, link="cost", tier="route_asic", metrics={"area_um2": 100.0},
            params={"K": k, "clk_mhz": 300}, role="baseline")
    text = page(root)
    assert "| K = 2 | 101 (×1.01)≈ |" in text
    assert "| K = 4 | 120 (×1.20) |" in text
    assert "≈ within flow spread" in text


# --- 6. what stale means -----------------------------------------------------------------------


def test_stale_cause_split():
    f = staleness.Finding
    assert staleness.cause(f()) is None
    assert staleness.cause(f(real=[("hw/rtl/a.sv", "code changed"),
                                   ("model/config.py", "x")])) == staleness.CAUSE_SOURCE
    assert staleness.cause(f(real=[("study.toml", "[target] clk_mhz 300 -> 250")])) == \
        staleness.CAUSE_SETTINGS
    assert staleness.cause(f(real=[("record x", "retracted")])) == staleness.CAUSE_RECORD


def test_stale_line_explains_and_splits_the_count():
    class B:
        stale_causes = {"a": "source", "b": "source", "c": "settings"}
        older_fresh = 7

    bb = brief_mod.BriefBuilder.__new__(brief_mod.BriefBuilder)
    bb.b = B()
    assert bb._stale_split() == (
        "**May be stale**: something the record consumed changed after the commit it was "
        "recorded at; here 2 after a change to a source file of their design, 1 after a "
        "change to their parameters or settings. The other 7 record(s) from earlier "
        "commits are not counted: nothing they consumed changed.")


# --- 4. records under another link --------------------------------------------------------


def test_no_evidence_names_the_records_under_another_link(tmp_path):
    root = make_study(tmp_path, BRIEF.format(unit="A unit."), CONTRACT)
    add(root, link="cost", tier="route_asic", metrics={"area_um2": 50.0},
        params={"K": 2, "clk_mhz": 300})
    for k in (2, 4, 8):  # Q2 plans `behaviour`; the simulation filed them under `function`
        add(root, link="function", tier="sim_rtl", metrics={"bytes_read": 100 * k},
            params={"K": k})
    d = dossier.build(root, lint=False)
    text = dossier.markdown(d.brief)
    want = ("no record under link `behaviour` at `sim_rtl`; 3 record(s) under link "
            "`function` (`sim_rtl`, 2 of them at the plan's points) carry its metrics")
    q2 = next(ln for ln in text.splitlines() if ln.startswith("| Q2 "))
    assert want in q2 and "| no evidence yet |" in q2
    assert want in dossier.markdown(d.audit)


# --- 8. what `ok` means --------------------------------------------------------------------


def test_ok_means_timing_met_for_old_and_new_cost_records(tmp_path):
    """An older producer wrote ok: true for a finished flow with negative setup slack; a
    current one writes ok: false. The dossier reads both as failed."""
    from agentsparse.dossier import tradeoff
    from agentsparse.dossier.report import Builder

    root = make_study(tmp_path, BRIEF.format(unit="A unit."), CONTRACT)
    old = add(root, link="cost", tier="route_asic", ok=True,
              metrics={"area_um2": 50.0, "wns_ps": (-12.5, "ps"), "whs_ps": (3.0, "ps")},
              params={"K": 2, "clk_mhz": 300})
    new = add(root, link="cost", tier="route_asic", ok=False,
              metrics={"area_um2": 51.0, "wns_ps": (-12.0, "ps"), "whs_ps": (3.0, "ps")},
              params={"K": 4, "clk_mhz": 300})
    met = add(root, link="cost", tier="synth_fpga", ok=True,
              metrics={"lut": 10, "wns_ns": 0.1}, params={"K": 2, "clk_mhz": 300})
    assert tradeoff.cost_violation(old) == "wns_ps = -12.5"
    assert tradeoff.cost_violation(met) is None
    b = Builder(root, lint=False)
    audit = dossier.markdown(b.build())
    ok_ids = {r["id"] for r in b.ok}
    assert old["id"] not in ok_ids and new["id"] not in ok_ids and met["id"] in ok_ids
    assert "violated setup or hold timing or DRC" in audit


# --- 10, 11. an accuracy-and-traffic study ---------------------------------------------------

ACC_BRIEF = """# s

## Unit
A paged attention unit.

## Questions
1. Page size: perplexity and bytes at T = 16 and 32.
2. Storage layout: perplexity of the variants.
3. Softmax form: perplexity by softmax.
"""

ACC_CONTRACT = """# Contract

Status: **approved** (2026-11-21).

## 8. Evidence plan
- Q1: accuracy at `eval`, metrics `ppl`, `bytes_per_token_kv_head`, at T = 16, 32.
- Q2: accuracy at `eval`, metrics `ppl`, `logit_err`.
- Q3: accuracy at `eval`, metrics `ppl`, `ref_slack`.
"""


def _acc_study(tmp_path):
    root = make_study(tmp_path, ACC_BRIEF, ACC_CONTRACT)
    for t in (16, 32):  # the pricing model states T; it carries no question metric
        add(root, link="behaviour", tier="model", estimated=True,
            metrics={"port_efficiency": 1.0}, params={"T": t})
    for pad in (0.0, 0.5, 1.0):  # an adjustment-value sweep
        add(root, link="accuracy", tier="eval", metrics={"ppl": 10.0 + 100 * pad},
            params={"pad": pad, "tiers": "2:64"})
    for tiers, ppl in (("8:16", 10.3), ("4:32", 10.2)):  # the main sweep
        add(root, link="accuracy", tier="eval", metrics={"ppl": ppl, "logit_err": (0.01, "1")},
            params={"pad": 0.5, "tiers": tiers, "block": 16})
    for sm, ppl in (("online", 10.28), ("two_pass", 10.32)):
        add(root, link="accuracy", tier="eval", metrics={"ppl": ppl, "ref_slack": (1.0, "1")},
            params={"pad": 0.5, "tiers": "8:16", "softmax": sm})
    add(root, link="accuracy", tier="eval", metrics={"ppl": 10.17}, role="baseline",
        params={"tiers": "dense"})
    return root


def test_plan_points_only_records_without_the_question_metrics_state_are_not_rows(tmp_path):
    text = page(_acc_study(tmp_path))
    assert "| T = 16 |" not in text
    assert ("Not rows: the evidence plan names T = 16, 32, which no record carrying its "
            "question's metrics states") in text


def test_question_cells_print_no_range_over_points_the_plan_does_not_name(tmp_path):
    text = page(_acc_study(tmp_path))
    q = {ln.split(" | ")[0][2:]: ln for ln in text.splitlines() if ln.startswith("| Q")}
    assert ("no record carrying Perplexity at the plan's points (T = 16, 32)") in q["Q1"]
    assert "10–110" not in text and "over 8 points" not in text
    assert "not summarised as one range" in q["Q2"]
    assert "softmax = online: 10.28, softmax = two_pass: 10.32" in q["Q3"]
    assert "softmax = :" not in text


# --- 12, 13. pairing at a matched metric; seeds ----------------------------------------------


def _matched_study(tmp_path, baseline: str):
    root = make_study(tmp_path, ACC_BRIEF, ACC_CONTRACT)
    toml = (root / "study.toml").read_text() + baseline
    (root / "study.toml").write_text(toml)
    for seed, ppl in enumerate((10.30, 10.40, 10.35)):  # uniform 8 bits, three seeds
        add(root, link="accuracy", tier="eval",
            metrics={"ppl": ppl, "bytes_per_token_kv_head": (1000.0, "B")},
            params={"tiers": "8:16", "seed": seed})
    for seed, ppl in enumerate((10.20, 10.26)):  # the same bytes in more 4-bit pages
        add(root, link="accuracy", tier="eval",
            metrics={"ppl": ppl, "bytes_per_token_kv_head": (995.0, "B")},
            params={"tiers": "4:32", "seed": seed})
    add(root, link="accuracy", tier="eval",  # twice the bytes: no baseline near it
        metrics={"ppl": 10.1, "bytes_per_token_kv_head": (2000.0, "B")},
        params={"tiers": "8:32", "seed": 0})
    return root


MATCH = ('\n[baseline]\nparams = {tiers = "8:16"}\nmatch = "bytes_per_token_kv_head"\n'
         'tolerance = 0.01\n')


def test_matched_metric_pairs_with_the_nearest_baseline_within_tolerance(tmp_path):
    from agentsparse.dossier import match

    root = _matched_study(tmp_path, MATCH)
    rows = results.load(root)
    s = match.spec({"params": {"tiers": "8:16"}, "match": "bytes_per_token_kv_head",
                    "tolerance": 0.01})
    found = match.pairs(rows, "ppl", s)
    assert len(found) == 1  # 8:32 is 100 % away
    p = found[0]
    assert p.cand.params == {"tiers": "4:32"} and p.cand.n == 2 and p.base.n == 3
    assert p.gap == pytest.approx(-0.005)
    assert p.ratio == pytest.approx(10.23 / 10.35)
    text = page(root)
    assert "| Baseline: tiers = 8:16 | 10.35 n=3 | 1,000 n=3 |" in text
    assert "| tiers = 4:32 | 10.23 n=2 (-1.2 %) | 995 n=2 (-0.5 %) |" in text
    assert "within 1 % (`[baseline] match`)" in text


def test_a_study_without_match_is_unchanged_and_seeds_print_n(tmp_path):
    root = _matched_study(tmp_path, "")
    text = page(root)
    assert "`[baseline] match`" not in text
    assert "| tiers = 8:16 | 10.35 n=3 |" in text  # several seeds: their mean and n
    assert "| tiers = 8:32 | 10.1 |" in text


def test_baseline_match_keys_are_validated(tmp_path):
    from agentsparse import study

    root = make_study(tmp_path, ACC_BRIEF, ACC_CONTRACT)
    base = (root / "study.toml").read_text()
    (root / "study.toml").write_text(base + MATCH)
    assert study.load(root).baseline["match"] == "bytes_per_token_kv_head"
    (root / "study.toml").write_text(base + '\n[baseline]\nparams = {}\ntolerance = "x"\n')
    with pytest.raises(study.StudyError, match="tolerance must be a number"):
        study.load(root)
    (root / "study.toml").write_text(base + '\n[baseline]\nparams = {}\nnear = 1\n')
    with pytest.raises(study.StudyError, match="takes match, params, tolerance, variant"):
        study.load(root)


# --- change requests from a guide review ----------------------------------------------------


def test_a_point_limited_expectation_shows_only_beside_its_points(tmp_path):
    contract = CONTRACT + ("\n## Boundary and state\n- Expectation: about 1.3 times the "
                           "baseline in `area_um2` at K = 2, because one more adder\n")
    root = make_study(tmp_path, BRIEF.format(unit="A unit."), contract)
    for k, area in ((2, 52.0), (4, 60.0)):
        add(root, link="cost", tier="route_asic", metrics={"area_um2": area},
            params={"K": k, "clk_mhz": 300})
        add(root, link="cost", tier="route_asic", metrics={"area_um2": 40.0},
            params={"K": k, "clk_mhz": 300}, role="baseline")
    d = dossier.build(root, lint=False)
    line = next(ln for ln in dossier.markdown(d.brief).splitlines()
                if "expected (contract)" in ln)
    assert "×1.30 at K = 2" in line and "K = 4" not in line
    audit = next(ln for ln in dossier.markdown(d.audit).splitlines()
                 if ln.startswith("**Expected (contract):**"))
    assert "×1.30" in audit and "×1.50" not in audit


def test_every_link_at_tier_pair_of_an_entry_is_tried(tmp_path):
    contract = CONTRACT.replace(
        "- Q2: behaviour at `sim_rtl` (`bytes_read`) at K = 2, 4.",
        "- Q2: behaviour at `sim_rtl`; function at `sim_rtl` (`bytes_read`) at K = 2, 4.")
    root = make_study(tmp_path, BRIEF.format(unit="A unit."), contract)
    add(root, link="cost", tier="route_asic", metrics={"area_um2": 50.0},
        params={"K": 2, "clk_mhz": 300})
    for k in (2, 4):
        add(root, link="function", tier="sim_rtl", metrics={"bytes_read": 100 * k},
            params={"K": k})
    from agentsparse.dossier.report import Builder

    b = Builder(root, lint=False)
    b.build()
    q2 = b.qrows[1]
    assert q2["link"] == "function" and q2["state"] == "answered"
    assert "under link" not in q2["status"]
