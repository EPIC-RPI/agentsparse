"""A baseline that misses timing at a point is the baseline's answer there, a negative
result (2026-11-29, a fresh-user study: the exact multiplier missed 1500 MHz at ASAP7
synthesis and the approximate one met it, the study's decisive delay pair, which read
"unpaired" and kept asp next asking for a baseline). It pairs as evidence, named as a
miss, and never as a ratio's denominator: only ok records are measurements."""

from __future__ import annotations

from agentsparse.results import query


def _rec(rid, role, wns, ok=True):
    return {"id": rid, "study": "s", "unit": "u", "role": role, "link": "cost",
            "harness": "none", "workload": "", "tier": "synth_asic", "ok": ok,
            "params": {"clk_mhz": 1500}, "variant": "", "when": f"2026-11-29T00:00:0{rid[-1]}",
            "metrics": {"wns_ps": {"value": wns, "unit": "ps"},
                        "area_um2": {"value": 20.0, "unit": "um2"}}}


def test_a_missed_baseline_pairs_as_a_negative_result_with_no_ratio():
    rows = [_rec("c1", "candidate", 28.8), _rec("b2", "baseline", -39.4, ok=False)]
    (row,) = query.vs_baseline(rows, "wns_ps")
    assert row["baseline_id"] == "" and row["ratio"] is None and row["baseline"] is None
    assert row["baseline_missed"] == "b2"
    assert "missed timing" in row["unpaired"] and "wns_ps = -39.4" in row["unpaired"]
    # a failed run that measured nothing besides its timing, or failed DRC, is no answer
    broken = _rec("b4", "baseline", -900.0, ok=False)
    del broken["metrics"]["area_um2"]
    drc = _rec("b5", "baseline", 5.0, ok=False)
    drc["metrics"]["drc_violations"] = {"value": 3, "unit": "count"}
    both = _rec("b6", "baseline", -39.4, ok=False)  # missed timing and failed DRC
    both["metrics"]["drc_violations"] = {"value": 2, "unit": "count"}
    slacks = _rec("b7", "baseline", -39.4, ok=False)  # timing only, in group slacks
    del slacks["metrics"]["area_um2"]
    slacks["metrics"] |= {k: {"value": 10.0, "unit": "ps"} for k in (
        "slack_in2reg_ps", "slack_in2out_ps", "datapath_slack_ps")}
    slacks["metrics"]["fmax_datapath_mhz"] = {"value": 900.0, "unit": "MHz"}
    unrouted = _rec("b8", "baseline", -0.4, ok=False)  # the route did not finish
    unrouted["tier"] = "route_fpga"
    unrouted["metrics"] |= {"lut": {"value": 1200, "unit": "count"},
                            "route_ok": {"value": False, "unit": "bool"}}
    levels = _rec("b9", "baseline", -0.2, ok=False)  # a path property is timing too
    del levels["metrics"]["area_um2"]
    levels["metrics"]["logic_levels"] = {"value": 9, "unit": "count"}
    assert query.timing_miss(unrouted) is None and query.timing_miss(levels) is None
    for bad in (broken, drc, both, slacks, levels):
        (row,) = query.vs_baseline([_rec("c1", "candidate", 28.8), bad], "wns_ps")
        assert row["baseline_missed"] == "" and "missed timing" not in row["unpaired"]
    ok = [_rec("c1", "candidate", 28.8), _rec("b3", "baseline", 10.0)]
    (row,) = query.vs_baseline(ok, "wns_ps")
    assert row["baseline_id"] == "b3" and row["baseline_missed"] == ""


def test_the_asic_flows_bookkeeping_and_an_unrouted_0_are_no_measurement():
    """An ASIC route record whose metrics besides its slack are the flow's checks and
    counts (DRC 0, antenna nets, hold buffers, asynchronous flops, activity annotation) has
    measured nothing of the design: it does not pair as the baseline's negative result.
    Nor does a route stored as not finished with ``route_ok`` 0 instead of False."""
    counts = _rec("b1", "baseline", -39.4, ok=False)
    del counts["metrics"]["area_um2"]
    counts["tier"] = "route_asic"
    counts["metrics"] |= {k: {"value": v, "unit": "count"} for k, v in (
        ("drc_violations", 0), ("antenna_nets", 0), ("hold_buffers", 12),
        ("async_flops", 0), ("activity_matched", 40), ("activity_nets_total", 900))}
    unrouted = _rec("b2", "baseline", -0.4, ok=False)
    unrouted["tier"] = "route_fpga"
    unrouted["metrics"] |= {"lut": {"value": 1200, "unit": "count"},
                            "route_ok": {"value": 0, "unit": "bool"}}
    for bad in (counts, unrouted):
        assert query.timing_miss(bad) is None, bad["id"]
        cand = _rec("c1", "candidate", 28.8)
        cand["tier"] = bad["tier"]
        (row,) = query.vs_baseline([cand, bad], "wns_ps")
        assert row["baseline_missed"] == "" and "missed timing" not in row["unpaired"]
    # the same record with its area measured is the baseline's answer at the point
    counts["metrics"]["area_um2"] = {"value": 20.0, "unit": "um2"}
    assert query.timing_miss(counts) == "wns_ps = -39.4"

def test_asp_next_does_not_ask_again_for_a_baseline_that_missed_timing(tmp_path):
    from test_guide import BRIEF, CONTRACT, _git, make_study

    from agentsparse import guide, results

    root = make_study(tmp_path, brief=BRIEF)
    plan = "- Q1: cost at `synth_asic`, metrics `wns_ps`.\n"
    (root / "contract.md").write_text(
        CONTRACT.split("## 8. Evidence plan")[0].format(status="approved")
        + "## 8. Evidence plan\n" + plan)
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "plan")
    kw = dict(link="cost", tier="synth_asic", estimated=True, tools={"yosys": "1"},
              params={"clk_mhz": 1500})
    results.append(root, results.record(root, ok=True, metrics={"wns_ps": 28.8}, **kw))
    st = guide.read(root, lint=False)
    assert len(st.unpaired) == 1
    # a failed run that measured nothing but its slack (a broken run) does not pair
    results.append(root, results.record(root, role="baseline", ok=False,
                                        metrics={"wns_ps": -900.0}, **kw))
    assert len(guide.read(root, lint=False).unpaired) == 1
    results.append(root, results.record(root, role="baseline", ok=False,
                                        metrics={"wns_ps": -39.4, "area_um2": 21.3}, **kw))
    assert guide.read(root, lint=False).unpaired == []


def test_a_fabric_ratio_across_unlike_dsp_mappings_is_flagged():
    """2026-11-29 (a fresh-user study): the approximate multiplier in 66 LUTs against an
    exact one yosys mapped to a DSP and 3 LUTs read "22x the LUTs"."""
    c = _rec("c1", "candidate", 1.0)
    b = _rec("b2", "baseline", 1.0)
    c["metrics"] |= {"lut": {"value": 66, "unit": "count"}, "dsp": {"value": 0, "unit": "count"}}
    b["metrics"] |= {"lut": {"value": 3, "unit": "count"}, "dsp": {"value": 1, "unit": "count"}}
    for r in (c, b):
        r["tier"] = "est_fpga"
    (row,) = query.vs_baseline([c, b], "lut")
    assert row["ratio"] == 22 and "DSP 0 against 1" in row["dsp_differs"]
    (row,) = query.vs_baseline([c, b], "dsp")
    assert row["dsp_differs"] == ""
    b["metrics"]["dsp"]["value"] = 0
    assert query.vs_baseline([c, b], "lut")[0]["dsp_differs"] == ""
