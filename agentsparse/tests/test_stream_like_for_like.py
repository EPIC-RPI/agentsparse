"""Stream harness: a unit and its baseline that do not move the same volume are not
compared like for like, and the harness report and the dossier say so with the figures per
input beat. A cold-start user's histogram unit (512-bit beats in, one 64-bit beat out per
input beat, OUT_W padded from 40 so that it divides IN_W) was set against st_passthrough,
which re-cuts each 512-bit beat into eight 64-bit words: its input rate is set by its own
output port (1/8), and the dossier printed "x8" with no warning."""

from __future__ import annotations

import re

import pytest

from agentsparse import dossier, results
from agentsparse.harness.stream import records as st_records

# the trial's records (bit_hist and st_passthrough, source full, consumer sink, n = 4096)
UNIT = {"in_beats": 4096, "out_beats": 4096, "cycles": 4097}
PASS = {"in_beats": 4096, "out_beats": 32768, "cycles": 32769}


def test_the_rule_names_the_volume_per_input_beat():
    text = st_records.volume_caveat([UNIT], [PASS], "bit_hist", "st_passthrough")
    assert text.startswith("not like for like")
    assert "1 output beat(s)" in text and "8 output beat(s)" in text
    assert "1.00 cycles" in text and "8.00 cycles" in text
    # the same volume: nothing to say (a warning only when it applies)
    same = {"in_beats": 4096, "out_beats": 32768, "cycles": 40000}
    assert st_records.volume_caveat([same], [PASS], "u", "st_passthrough") == ""
    # different input frames are not like for like either
    half = {"in_beats": 2048, "out_beats": 16384, "cycles": 16385}
    assert "input beats" in st_records.volume_caveat([half], [PASS], "u", "st_passthrough")


def _run(unit, role, c, paired=False):
    return {"unit": unit, "role": role, "paired": paired, "traffic": {},
            "bit_exact": True, "protocol_violations": [], "point": {"n": 4096},
            "in_beats_per_cycle": c["in_beats"] / c["cycles"],
            "out_beats_per_cycle": c["out_beats"] / c["cycles"], "latency_cycles": 1,
            "counters": {"busy_cycles": c["cycles"], "in_beats": c["in_beats"],
                         "out_beats": c["out_beats"]}}


def test_harness_sim_summary_warns_only_when_it_applies():
    from agentsparse.harness.stream.cli import summary

    out = summary([_run("bit_hist", "candidate", UNIT),
                   _run("st_passthrough", "baseline", PASS, paired=True)])
    assert "not like for like" in out and "8.00 cycles" in out
    fair = summary([_run("u", "candidate", PASS),
                    _run("st_passthrough", "baseline", PASS, paired=True)])
    assert "like for like" not in fair


@pytest.fixture(autouse=True)
def _cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


def test_the_dossier_answer_says_the_comparison_is_not_like_for_like(tmp_path):
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text(
        '[study]\nname = "s"\ntop = "bit_hist"\n[target]\nclk_mhz = 300\n'
        '[harness]\nname = "stream"\nbaseline = "st_passthrough"\nunit = "bit_hist"\n')
    (root / "brief.md").write_text("# s\n\n## Unit\nA histogram.\n\n## Questions\n1. What "
                                   "throughput under back-pressure, against the "
                                   "pass-through?\n")
    (root / "contract.md").write_text(
        "# C\n\nStatus: **approved** (2026-11-26, by the researcher).\n\n## 8. Evidence plan\n"
        "- Q1: behaviour at `sim_rtl`, metrics `in_beats_per_cycle`.\n")

    def add(unit, role, c):
        m = {"in_beats": (c["in_beats"], "count"), "out_beats": (c["out_beats"], "count"),
             "cycles": c["cycles"],
             "in_beats_per_cycle": (c["in_beats"] / c["cycles"], "beats/cycle")}
        rec = results.record(root, link="behaviour", tier="sim_rtl", metrics=m, ok=True,
                             unit=unit, role=role, harness="stream",
                             params={"n": 4096, "source": "full", "consumer": "sink",
                                     "memory": "none"},
                             tools={"verilator": "5"})
        results.append(root, rec)

    add("bit_hist", "candidate", UNIT)
    add("st_passthrough", "baseline", PASS)
    d = dossier.build(root, lint=False)
    page = dossier.markdown(d.brief)
    row = next(ln for ln in page.splitlines() if ln.startswith("| Q1 |"))
    assert "not like for like" in row and re.search(r"8(\.00)? cycles", row), row
    assert "not like for like" in dossier.markdown(d.audit)


def test_harness_sim_summary_says_it_once_for_many_points():
    from agentsparse.harness.stream.cli import summary

    slow = {"in_beats": 4096, "out_beats": 4096, "cycles": 8192}
    slow_base = {"in_beats": 4096, "out_beats": 32768, "cycles": 65536}
    out = summary([_run("bit_hist", "candidate", UNIT),
                   _run("st_passthrough", "baseline", PASS, paired=True),
                   _run("bit_hist", "candidate", slow),
                   _run("st_passthrough", "baseline", slow_base, paired=True)])
    notes = [ln for ln in out.splitlines() if "like for like" in ln]
    assert len(notes) == 1, notes
    assert "1.00-2.00 cycles" in notes[0] and "8.00-16.00 cycles" in notes[0]


def _study(tmp_path):
    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text(
        '[study]\nname = "s"\ntop = "bit_hist"\n[target]\nclk_mhz = 300\n'
        '[harness]\nname = "stream"\nbaseline = "st_passthrough"\nunit = "bit_hist"\n')
    (root / "brief.md").write_text("# s\n\n## Unit\nA unit.\n\n## Questions\n1. What "
                                   "throughput, against the pass-through?\n")
    (root / "contract.md").write_text(
        "# C\n\nStatus: **approved** (2026-11-26, by the researcher).\n\n## 8. Evidence plan\n"
        "- Q1: behaviour at `sim_rtl`, metrics `in_beats_per_cycle`.\n")
    return root


def _add(root, unit, role, c, n):
    m = {"in_beats": (c["in_beats"], "count"), "out_beats": (c["out_beats"], "count"),
         "cycles": c["cycles"],
         "in_beats_per_cycle": (c["in_beats"] / c["cycles"], "beats/cycle")}
    results.append(root, results.record(
        root, link="behaviour", tier="sim_rtl", metrics=m, ok=True, unit=unit, role=role,
        harness="stream", params={"n": n, "source": "full", "consumer": "sink",
                                  "memory": "none"}, tools={"verilator": "5"}))


def _behaviour_section(audit: str) -> str:
    return audit.split("Behaviour against the baseline", 1)[1].split("\n## ", 1)[0]


def test_the_audit_behaviour_table_carries_the_caveat_when_it_applies(tmp_path):
    root = _study(tmp_path)
    _add(root, "bit_hist", "candidate", UNIT, 4096)
    _add(root, "st_passthrough", "baseline", PASS, 4096)
    audit = dossier.markdown(dossier.build(root, lint=False).audit)
    assert "not like for like" in _behaviour_section(audit)


def test_a_sweep_with_the_baseline_at_some_points_pairs_point_by_point(tmp_path):
    """Candidates at two frame lengths, the baseline at one; every pair that
    exists moves the same volume, so nothing is said."""
    root = _study(tmp_path)
    same = {"in_beats": 4096, "out_beats": 32768, "cycles": 32800}
    small = {"in_beats": 1000, "out_beats": 1000, "cycles": 1001}  # no baseline here
    _add(root, "bit_hist", "candidate", same, 4096)
    _add(root, "st_passthrough", "baseline", PASS, 4096)
    _add(root, "bit_hist", "candidate", small, 1000)
    d = dossier.build(root, lint=False)
    assert "like for like" not in dossier.markdown(d.brief)
    assert "like for like" not in dossier.markdown(d.audit)
