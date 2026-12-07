"""The dossier's brief: presentation rules (``dossier.present``), the trade-off table of
the canonical design points (``dossier.tradeoff``), the plot, and the two files written
(brief and audit). Every number in the synthetic study is made up."""

from __future__ import annotations

import re

import pytest

from agentsparse import dossier, results
from agentsparse.dossier import present, tradeoff


@pytest.fixture(autouse=True)
def _restore_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


# --- presentation rules ----------------------------------------------------------------


def test_presentation_rules():
    assert present.value_text("lut", 2249) == "2,249"
    assert present.value_text("ppl", 26.283625) == "26.28"
    assert present.value_text("ppl", 7.72) == "7.72"
    assert present.value_text("port_efficiency", 0.8712) == "87.1"  # a fraction in %
    assert present.value_text("power_dyn_w", 0.005192) == "5.19"  # W in mW
    assert present.value_text("wns_ns", -0.369) == "-0.369"
    assert present.value_text("speedup", 7.109) == "7.11×"
    assert present.ratio_text("lut", 2249, 1511) == "×1.49"
    assert present.ratio_text("bytes_read", 11264, 90112) == "×0.125"
    assert present.ratio_text("ppl", 26.28, 14.83) == "+77.2 %"
    assert present.ratio_text("accuracy", 0.70, 0.712) == "-1.2 pp"
    assert present.ratio_text("wns_ns", 0.4, 0.6) == ""  # a slack has no ratio
    assert present.ratio_text("ppl", 5.761e7, 14.83).startswith("×3.9e6")  # a collapse
    assert present.metric("lut").header() == "LUT ↓"
    assert present.metric("area_um2").header() == "Area (µm²) ↓"
    assert present.metric("not_a_listed_metric").label == "not a listed metric"
    assert len(present.rules_table()) == len(present.METRICS)


# --- a small study ------------------------------------------------------------------------

BRIEF = """# s

## Unit
An approximate unit. More text here.

## Landing spot
Inside a MAC array.

## Workload
A small model.

## Baseline
The exact unit.

## Questions
1. Perplexity against K.
2. LUT against K, at 300 MHz.
3. Cycles per element against K.
"""

CONTRACT = """# Contract

Status: **approved** (2026-11-20).

## 8. Evidence plan
- Q1: accuracy at `eval` (`ppl`) at K = 2, 4, 6 and N = 64.
- Q2: cost at `route_fpga` (`lut`) at K = 2, 4, 6.
- Q3: function at `sim_rtl` (`cycles_per_elem`).
"""

SIDECAR = """name = "unit_k4"
op = "mul"
twin = "model/x.py:unit_k4"
[params]
K = 4
"""


def add(root, **kw):
    kw.setdefault("tools", {"t": "1"})
    rec = results.record(root, **kw)
    results.append(root, rec)
    return rec


@pytest.fixture
def study(tmp_path):
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "s"\ntop = "unit"\n'
                                     '[target]\nclk_mhz = 300\n')
    (root / "brief.md").write_text(BRIEF)
    (root / "contract.md").write_text(CONTRACT)
    (root / "cells").mkdir()
    (root / "cells" / "unit_k4.toml").write_text(SIDECAR)
    ids = {}
    for k, ppl in ((2, 10.1), (4, 10.4), (6, 12.0)):
        ids[("ppl", k)] = add(root, link="accuracy", tier="eval", metrics={"ppl": ppl},
                              params={"K": k, "N": 64}, variant="approx")["id"]
        add(root, link="accuracy", tier="eval", metrics={"ppl": 10.0}, role="baseline",
            params={"K": k, "N": 64}, variant="exact")
    # a test point at another N is not a row
    add(root, link="accuracy", tier="eval", metrics={"ppl": 99.0}, params={"K": 2, "N": 8},
        variant="approx")
    for k, lut in ((2, 120), (6, 90)):
        ids[("lut", k)] = add(root, link="cost", tier="route_fpga", metrics={"lut": lut},
                              params={"K": k, "clk_mhz": 300}, variant="approx")["id"]
        add(root, link="cost", tier="route_fpga", metrics={"lut": 100}, role="baseline",
            params={"K": k, "clk_mhz": 300}, variant="exact")
    # a per-variant cell: its K is in its sidecar, not in the record
    ids[("lut", 4)] = add(root, link="cost", tier="route_fpga", unit="unit_k4",
                          variant="unit_k4", metrics={"lut": 95},
                          params={"clk_mhz": 300})["id"]
    # the same design at another clock (a clock search bracket) is not the table's number
    add(root, link="cost", tier="route_fpga", metrics={"lut": 500},
        params={"K": 2, "clk_mhz": 450}, variant="approx")
    # a simulation that does not state K is not spread over the rows
    add(root, link="function", tier="sim_rtl", metrics={"cycles_per_elem": 1.0,
                                                        "bit_exact": True}, params={})
    return root, ids


def test_tradeoff_rows_columns_and_cells(study):
    root, ids = study
    d = dossier.build(root, lint=False)
    from agentsparse.dossier.report import Builder

    b = Builder(root, lint=False)
    b.build()
    t = b.tradeoff
    assert t is not None and t.row_params == ["K"] and t.fixed == {"N": 64}
    assert [r.label for r in t.rows] == ["Baseline: exact", "K = 2", "K = 4", "K = 6"]
    assert [c.metric for c in t.columns] == ["ppl", "lut"]
    ppl, lut = 0, 1
    assert t.cell(1, ppl).text == "10.1" and t.cell(1, ppl).ratio == "+1.0 %"
    assert t.cell(1, ppl).ids[0] == ids[("ppl", 2)]
    assert t.cell(0, ppl).text == "10" and t.cell(0, lut).text == "100"
    assert t.cell(1, lut).text == "120" and t.cell(1, lut).ratio == "×1.20"  # not 500
    assert t.cell(2, lut).text == "95" and t.cell(2, lut).ids[0] == ids[("lut", 4)]
    assert t.cell(2, lut).ratio == "×0.950"  # against the baseline row (no paired record)
    assert t.cell(3, lut).ratio == "×0.900"
    assert not any(c.metric == "cycles_per_elem" for c in t.columns)
    brief = dossier.markdown(d.brief)
    assert "| K = 4 | 10.4 (+4.0 %) | 95 (×0.950) |" in brief
    assert "Rows: the baseline, then K at the points the contract's evidence plan names, " \
        "at N = 64 (the evidence plan)." in brief


def test_a_cell_without_a_record_says_not_measured(study):
    root, _ = study
    (root / "contract.md").write_text(CONTRACT.replace("K = 2, 4, 6 and", "K = 2, 4, 6, 8 and"))
    brief = dossier.markdown(dossier.build(root, lint=False).brief)
    assert "| K = 8 | *not measured* | *not measured* |" in brief


def test_plot_and_files_written(study):
    root, _ = study
    d = dossier.build(root, lint=False)
    assert d.figure and d.figure.startswith("<svg") and "K = 6" in d.figure
    assert "LUT ÷ baseline" in d.figure and "Perplexity" in d.figure
    written = dossier.write(root, root / "dossier.md", html=True, lint=False)
    names = sorted(p.name for p in written)
    assert names == ["audit.html", "audit.md", "dossier-tradeoff.svg", "dossier.html",
                     "dossier.md"]
    md = (root / "dossier.md").read_text()
    assert "![Perplexity against lut ÷ baseline over K](dossier-tradeoff.svg)" in md
    assert "<svg" in (root / "dossier.html").read_text()
    # another name for the brief keeps its companions beside it
    other = dossier.write(root, root / "out" / "r.md", lint=False)
    assert sorted(p.name for p in other) == ["r-audit.md", "r-tradeoff.svg", "r.md"]
    assert "(r-audit.md#" in (root / "out" / "r.md").read_text()


def test_questions_answered_in_one_sentence_beside_the_author(study):
    root, ids = study
    (root / "verdict.md").write_text(f"# V\n\n## Answer: Q1\n\nK = 4 costs 4 % perplexity "
                                     f"(`{ids[('ppl', 4)][-6:]}`). More detail follows.\n")
    brief = dossier.markdown(dossier.build(root, lint=False).brief)
    q1 = next(ln for ln in brief.splitlines() if ln.startswith("| Q1 |"))
    assert "Perplexity K = 2: 10.1, K = 4: 10.4, K = 6: 12 against 10 for the baseline" in q1
    assert "K = 4 costs 4 % perplexity" in q1 and "More detail" not in q1
    # The N = 8 test point (ppl 99) is not quoted. Record ids are random hex and may
    # contain "99", so look at the text outside code spans and links only.
    prose = re.sub(r"`[^`]*`|\([^)]*\)", "", q1)
    assert "(audit.md#q1)" in q1 and "99" not in prose


def test_column_choice_is_named_under_the_table(study):
    root, _ = study
    for k, ppl in ((2, 11.0), (4, 11.5), (6, 13.0)):  # the same points on fewer layers
        add(root, link="accuracy", tier="eval", metrics={"ppl": ppl},
            params={"K": k, "N": 64, "LAYERS": "one"}, variant="approx")
    for k, ppl in ((2, 10.1), (4, 10.4), (6, 12.0)):
        add(root, link="accuracy", tier="eval", metrics={"ppl": ppl},
            params={"K": k, "N": 64, "LAYERS": "all"}, variant="approx")
    brief = dossier.markdown(dossier.build(root, lint=False).brief)
    assert "Perplexity: LAYERS = all (also recorded: LAYERS = one)." in brief


def test_markers_for_estimated_failed_and_dirty(study):
    root, _ = study
    rec = results.record(root, link="cost", tier="route_fpga", metrics={"lut": 130},
                         params={"K": 2, "clk_mhz": 300}, variant="approx", ok=False,
                         tools={"t": "1"})
    rec["source"]["dirty"] = True
    results.append(root, rec)
    (root / "decisions.md").write_text(f"# D\n\n## 2026-11-20: timing missed\n\n"
                                       f"{rec['id']} failed timing.\n")
    brief = dossier.markdown(dossier.build(root, lint=False).brief)
    row = next(ln for ln in brief.splitlines() if ln.startswith("| K = 2 |"))
    assert "130 (×1.30)✗°" in row, row
    assert "✗ failed run (ok: false) the author cites as a negative result" in brief
    assert "° recorded from a modified working tree" in brief


def test_design_module_and_top_level():
    rec = {"unit": "replay_core", "variant": "unit_k4", "role": "candidate"}
    assert tradeoff.design_module(rec) == "unit_k4"
    assert tradeoff.is_top_level(rec, "unit", {"unit", "sub"})
    assert not tradeoff.is_top_level({"unit": "sub", "role": "candidate"}, "unit",
                                     {"unit", "sub"})
    # a baseline from a library (not a study module) belongs to the table
    assert tradeoff.is_top_level({"unit": "mul_exact", "role": "baseline"}, "unit",
                                 {"unit", "sub"})
    assert not tradeoff.is_top_level({"unit": "sub", "role": "baseline"}, "unit",
                                     {"unit", "sub"})


def test_two_baseline_variants_are_never_one_cell(study):
    """2026-11-29 (a fresh-user study): a second baseline variant at the same point made
    the baseline cell a range of the two ("3-66") and divided one baseline by the other.
    One variant is shown, the others named under the table and in the answer."""
    root, _ = study
    toml = root / "study.toml"
    toml.write_text(toml.read_text() + '[baseline]\nvariant = "exact"\n')
    for k in (2, 6):
        add(root, link="cost", tier="route_fpga", metrics={"lut": 3}, role="baseline",
            params={"K": k, "clk_mhz": 300}, variant="exact_dsp")
    from agentsparse.dossier.report import Builder

    b = Builder(root, lint=False)
    b.build()
    t = b.tradeoff
    lut = [c.metric for c in t.columns].index("lut")
    base = t.cell(0, lut)
    assert base.text == "100" and "–" not in base.text  # the declared variant
    assert len(base.ids) == 1
    assert t.columns[lut].chosen["baseline variant"] == "exact"
    assert t.columns[lut].others["baseline variant"] == ["exact_dsp"]
    brief = dossier.markdown(dossier.build(root, lint=False).brief)
    assert "baseline variant = exact (also recorded: baseline variant = exact_dsp)" in brief
    assert tradeoff.one_variant([{"variant": "a", "ts": "2026-01-01T00:00:00+00:00"},
                                 {"variant": "b", "ts": "2026-01-02T00:00:00+00:00"}],
                                "b") == ("b", ["a"])


def _bare(tmp_path):
    root = tmp_path / "b"
    root.mkdir()
    (root / "study.toml").write_text('[study]\nname = "b"\ntop = "unit"\n'
                                     '[target]\nclk_mhz = 300\n')
    return root


def test_an_inert_parameter_is_no_sweep_row(tmp_path):
    """2026-11-29 (a fresh-user study): a parameter the records vary that changes nothing
    measured (a FIFO depth inert at this point) became two sweep rows with equal numbers.
    One row, and the parameter named under the table."""
    root = _bare(tmp_path)
    for depth in (2, 1024):
        add(root, link="cost", tier="route_fpga", metrics={"lut": 1466, "ff": 582},
            params={"DEPTH": depth, "clk_mhz": 300})
    t = dossier.report.Builder(root, lint=False)
    t.build()
    cands = [r for r in t.tradeoff.rows if r.role == "candidate"]
    assert t.tradeoff.row_params == [] and len(cands) == 1
    assert any("DEPTH = 2, 1024" in x for x in t.tradeoff.left_out), t.tradeoff.left_out


def test_a_stale_record_makes_no_sweep_row(tmp_path, monkeypatch):
    """A record made before a parameter took its present value (stale) is no design point
    of its own: the swept parameter is read from the current records."""
    from agentsparse.dossier import report

    root = _bare(tmp_path)
    old = add(root, link="cost", tier="route_fpga", metrics={"lut": 900},
              params={"DEPTH": 2, "clk_mhz": 300})
    add(root, link="cost", tier="route_fpga", metrics={"lut": 1466},
        params={"DEPTH": 1024, "clk_mhz": 300})

    class Check:
        def __init__(self, stale):
            self.stale, self.unknown = stale, False
    monkeypatch.setattr(report, "_is_repo_root", lambda root: True)
    monkeypatch.setattr(report.Builder, "_checker", lambda self: type(
        "C", (), {"check": lambda _s, r: Check(r["id"] == old["id"])})())
    b = report.Builder(root, lint=False)
    t = b.tradeoff_table()
    cands = [r for r in t.rows if r.role == "candidate"]
    assert t.row_params == [] and len(cands) == 1, [r.label for r in t.rows]
