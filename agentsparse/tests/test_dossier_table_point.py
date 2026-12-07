"""A generated answer over parameters the table shows one value of (one row, the others
"also recorded" under it) reads the records at the table's values, as the table does
(2026-11-29, a review: after the sweep fix a study's cost answer read "not summarised"
beside a status "answered as planned"; before, it read the correct numbers)."""

from __future__ import annotations

from test_guide import _git, add, make_study

from agentsparse import dossier


def test_the_answer_reads_the_table_s_point(tmp_path):
    root = make_study(tmp_path)  # Q1: cost at synth_fpga, metrics lut, wns_ns
    for lut, d in ((1500, 2), (1480, 1024)):  # made before the RTL changed: stale
        add(root, "cost", "synth_fpga", {"lut": (lut, "count"), "wns_ns": (0.5, "ns")},
            params={"W": 8, "N": 4, "J": 1, "D": d, "clk_mhz": 300})
    sv = root / "hw" / "rtl" / "tiny_top.sv"
    sv.write_text(sv.read_text().replace("endmodule", "  wire unused_new;\nendmodule"))
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "rtl")
    add(root, "cost", "synth_fpga", {"lut": (1466, "count"), "wns_ns": (0.5, "ns")},
        params={"W": 8, "N": 4, "J": 0, "D": 1024, "clk_mhz": 300})
    text = dossier.markdown(dossier.build(root, lint=False).brief)
    row = next(ln for ln in text.splitlines() if ln.startswith("| Q1 "))
    assert "not summarised" not in row and "LUT 1,466" in row, row
    assert "J = 0" in row and "as planned" in row



def test_an_answer_not_summarised_is_not_answered_as_planned(tmp_path, monkeypatch):
    """A sentence that gives no number (records at points the plan does not name, not
    summarised) has a status that says so, never "as planned" beside it."""
    from agentsparse.dossier import brief

    root = make_study(tmp_path)
    add(root, "cost", "synth_fpga", {"lut": (1466, "count"), "wns_ns": (0.5, "ns")},
        params={"W": 8, "N": 4, "clk_mhz": 300})
    monkeypatch.setattr(brief.BriefBuilder, "answer_sentence", lambda self, row: (
        "3 record(s) at points the evidence plan does not name (they vary in D, J), "
        "not summarised as one range"))
    text = dossier.markdown(dossier.build(root, lint=False).brief)
    row = next(ln for ln in text.splitlines() if ln.startswith("| Q1 "))
    assert "as planned" not in row and "not summarised here" in row, row
