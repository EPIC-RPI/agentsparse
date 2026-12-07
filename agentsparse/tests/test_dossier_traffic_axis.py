"""The dossier's trade-off table of a stream study: the harness's traffic knobs (source and
consumer modes) are the workload a design point is measured under, not design points. A
cold-start user's histogram study got a table with one row per consumer mode (check, sink,
throttled), each the same 2,451-LUT estimate, which read as if cost changed with the
consumer. Records copied from that study (results/records.jsonl); the rows must not be the
consumer modes, and an evidence plan that names consumer points still chooses them."""

from __future__ import annotations

import pytest

from agentsparse import dossier, results


@pytest.fixture
def study(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text(
        '[study]\nname = "s"\ntop = "bit_hist"\n[target]\nclk_mhz = 300\n'
        '[harness]\nname = "stream"\nbaseline = "st_passthrough"\nunit = "bit_hist"\n')
    (root / "brief.md").write_text(
        "# s\n\n## Unit\nA histogram.\n\n## Questions\n1. Its cost?\n2. Its throughput under "
        "back-pressure, against the pass-through?\n")
    (root / "contract.md").write_text(
        "# C\n\nStatus: **approved** (2026-11-26, by the researcher).\n\n## 8. Evidence plan\n"
        "- Q1: cost at `est_fpga`, metrics `lut`, `ff`.\n"
        "- Q2: behaviour at `sim_rtl`, metrics `in_beats_per_cycle`.\n")
    def rec(**kw):
        results.append(root, results.record(root, ok=True, tools={"verilator": "5"}, **kw))

    for consumer, src, n in (("sink", "full", 4096), ("check", "random", 1000),
                             ("throttled", "full", 4096)):
        p = {"n": n, "source": src, "consumer": consumer, "IN_W": 512, "OUT_W": 64,
             "memory": "none"}
        for unit, role, ipc in (("bit_hist", "candidate", 0.99), ("st_passthrough",
                                                                   "baseline", 0.12)):
            rec(link="behaviour", tier="sim_rtl", unit=unit, role=role, params=p,
                metrics={"in_beats_per_cycle": (ipc, "beats/cycle"), "cycles": 4097})
    rec(link="cost", tier="est_fpga", unit="bit_hist", role="candidate", estimated=True,
        params={"IN_W": 512, "OUT_W": 64, "clk_mhz": 300}, metrics={"lut": 2451, "ff": 42})
    return root


def _table(text: str) -> list[str]:
    sec = text.split("## Trade-off", 1)[1].split("\n## ", 1)[0] if "## Trade-off" in text \
        else ""
    return [ln for ln in sec.splitlines() if ln.startswith("| ")]


def test_traffic_modes_are_not_design_rows(study):
    page = dossier.markdown(dossier.build(study, lint=False).brief)
    rows = _table(page)
    assert not any("consumer =" in r for r in rows), rows
    assert sum("2,451" in r for r in rows) <= 1, rows


def test_a_plan_that_names_consumer_points_still_chooses_them(study):
    c = study / "contract.md"
    c.write_text(c.read_text().replace("metrics `in_beats_per_cycle`.",
                                       "metrics `in_beats_per_cycle`, at consumer = sink."))
    b = dossier.report.Builder(study, lint=False)
    b.build()
    assert b.tradeoff is None or "consumer" not in b.tradeoff.row_params  # one value: held


def test_a_swept_knob_the_columns_do_not_state_is_no_axis(study):
    # only `n` varies once the traffic modes are held: the cost estimate states no `n`,
    # so a row per frame length would repeat one record
    page = dossier.markdown(dossier.build(study, lint=False).brief)
    rows = _table(page)
    assert not any(r.startswith("| n = ") for r in rows), rows


def test_the_traffic_rule_alone_keeps_consumer_modes_out_of_the_rows(tmp_path, monkeypatch):
    """Rows per consumer mode that cite different behaviour records (the general
    guard would keep them as an axis); only the traffic rule keeps them out."""
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "t"
    root.mkdir()
    (root / "study.toml").write_text(
        '[study]\nname = "t"\ntop = "bit_hist"\n[target]\nclk_mhz = 300\n'
        '[harness]\nname = "stream"\nbaseline = "st_passthrough"\nunit = "bit_hist"\n')
    (root / "brief.md").write_text("# t\n\n## Unit\nA unit.\n\n## Questions\n1. Its cycles "
                                   "under back-pressure, against the pass-through?\n")
    (root / "contract.md").write_text(
        "# C\n\nStatus: **approved** (2026-11-26, by the researcher).\n\n## 8. Evidence plan\n"
        "- Q1: behaviour at `sim_rtl`, metrics `cycles`.\n")
    for consumer, cyc in (("sink", 4097), ("throttled", 8192), ("check", 6000)):
        p = {"n": 4096, "source": "full", "consumer": consumer, "memory": "none"}
        for unit, role, k in (("bit_hist", "candidate", 1), ("st_passthrough", "baseline", 2)):
            results.append(root, results.record(
                root, link="behaviour", tier="sim_rtl", unit=unit, role=role, ok=True,
                params=p, tools={"verilator": "5"}, metrics={"cycles": cyc * k}))
    b = dossier.report.Builder(root, lint=False)
    b.build()
    t = b.tradeoff
    assert t is not None and "consumer" not in t.row_params, t
    assert t.fixed.get("consumer") == "sink"  # the full-rate default stands for the point
