"""Readers of a study's records other than the dossier leave card runs of other designs
(``asp xclbin run``, ``harness = foreign``) out of the study's evidence.

Before: a foreign ``fpga`` record whose ``[record] unit`` named one of the study's modules
gave ``asp next`` an ``fpga`` rung at the base point and an ``fpga`` evidence tier for a
question, a failed one became an open failure to retract, and the design browser listed
it as the module's own ``fpga`` check.
"""

from __future__ import annotations

from test_guide import SIM_OK, add, make_study

from agentsparse import guide, results
from agentsparse.browser import evidence as bev
from agentsparse.flow import records as frec
from agentsparse.guide.advice import render


def _foreign(root, *, ok: bool = True, unit: str = "tiny_top", workload: str = "loopback",
             ) -> dict:
    """A foreign run's record as ``foreign.record.build`` writes it in a study, with a
    ``[record] unit`` that names a module of the study (the worst case)."""
    rec = results.record(
        root, link="function", tier="fpga", ok=ok, harness="foreign", unit=unit,
        metrics={"bit_exact": (ok, "bool"), "outputs_checked": (1, "count"),
                 "outputs_equal": (1 if ok else 0, "count"), "kernel_us": (12.0, "us")},
        tools={"foreign_run": "1", "backend": "card", "bitstream": "/x/op_krnl.xclbin",
               "identity_verified": "true"},
        params={"clk_mhz": 300.0}, estimated=False, workload=workload)
    results.append(root, rec)
    return rec


def test_asp_next_leaves_foreign_records_out(tmp_path):
    root = make_study(tmp_path)
    add(root, "function", "sim_rtl", SIM_OK)
    good, bad = _foreign(root), _foreign(root, ok=False, workload="other")
    state = guide.read(root, lint=False)
    assert state.base_tiers["function"] == ["sim_rtl"]  # no fpga rung
    assert all("fpga" not in q.evidence_tiers for q in state.questions)
    ids = {r["id"] for r in state.latest}
    assert good["id"] not in ids and bad["id"] not in ids
    assert not state.failed and not state.negative and not state.failed_tiers
    assert state.n_foreign == 2 and state.n_records == 3
    text = render(state, guide.steps(state))
    assert "3 record(s) (2 card run(s) of other designs, harness foreign, left out)" in text
    assert state.to_dict()["evidence"]["foreign"] == 2


def test_the_browser_leaves_foreign_records_out(tmp_path):
    root = make_study(tmp_path)
    add(root, "function", "sim_rtl", SIM_OK)
    rec = _foreign(root)
    out, info = bev.collect(root, {"W": 8, "N": 4}, {"tiny_top"}, check_stale=False)
    tiers = [i.tier for i in out["tiny_top"].function]
    assert tiers == ["sim_rtl"] and out["tiny_top"].records == 1
    assert rec["id"] not in {r["id"] for r in info["rows"]}
    assert info["records"] == 1
    assert any("1 card run(s) of other designs" in n for n in info["notes"])


def test_flow_repeat_check_never_matches_a_foreign_record(tmp_path):
    """``Recorder.add(unless_same=True)`` compares a new record with the study's active
    ones. Before, those included foreign runs; harmless only because a foreign record's
    harness never equals the flow's. Now they are not among them at all."""
    root = make_study(tmp_path)
    _foreign(root)
    assert frec._existing(root) == []


def test_asp_next_takes_no_rung_from_a_run_of_another_revision(tmp_path):
    """An engine run whose unit differs from the study's design (``unit_matches_study =
    false``, e.g. a card run of an earlier bitstream) gave ``asp next`` an ``fpga`` rung
    for the current design; it stays listed as stale, as before."""
    root = make_study(tmp_path)
    add(root, "function", "sim_rtl", SIM_OK)
    add(root, "function", "fpga", SIM_OK, tools={"engine_run": "1", "backend": "card",
                                                 "unit_matches_study": "false: hw/rtl/x.sv"})
    state = guide.read(root, lint=False)
    assert state.base_tiers["function"] == ["sim_rtl"]
    assert all("fpga" not in q.evidence_tiers for q in state.questions)
