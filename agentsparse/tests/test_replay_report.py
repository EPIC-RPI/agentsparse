"""The replay summary table shows the latest record per point, whatever its outcome: a
newer failing twin-against-RTL check must show FAIL, never the older
pass it follows."""

from agentsparse.harness.replay import report


def _rtl(ts, ok, rid, scope="cell", vectors=65536):
    return {"id": rid, "ts": ts, "study": "s", "harness": "replay", "workload": "w",
            "variant": "mul_lsb", "unit": "mul_lsb",
            "link": "function", "tier": "sim_rtl", "role": "candidate", "ok": ok,
            "params": {"SCOPE": scope, "OP": "mul", "W": 8, "T": 2},
            "metrics": {"bit_exact": {"value": ok, "unit": "bool"},
                        "vectors": {"value": vectors, "unit": "count"}}}


def _row(rows):
    (row,) = [r for r in report.summary(rows) if r["cell"] == "mul_lsb"]
    return row


def test_a_newer_failing_twin_check_shows_fail_not_the_older_pass():
    old = _rtl("2026-11-01T00:00:00+0000", True, "20261101T000000-aaaaaa")
    new = _rtl("2026-11-25T00:00:00+0000", False, "20261125T000000-bbbbbb")
    assert _row([old, new])["twin_rtl"] == "FAIL"
    assert _row([new])["twin_rtl"] == "FAIL"  # a failing record alone is shown, not hidden
    assert _row([old])["twin_rtl"] == "65536/65536"
    # and the newer pass after a failure is the one shown
    newer = _rtl("2026-11-26T00:00:00+0000", True, "20261126T000000-cccccc")
    assert _row([old, new, newer])["twin_rtl"] == "65536/65536"


def test_a_newer_failing_core_check_shows_fail():
    old = _rtl("2026-11-01T00:00:00+0000", True, "20261101T000000-aaaaaa", scope="core",
               vectors=512)
    new = _rtl("2026-11-25T00:00:00+0000", False, "20261125T000000-bbbbbb", scope="core",
               vectors=512)
    assert _row([old])["core_bit_exact"] == "512 dots"
    assert _row([old, new])["core_bit_exact"] == "FAIL"


def test_a_record_stamped_ok_but_failed_by_the_pass_rule_shows_fail():
    # ok true but bit_exact false: the table reads bit_exact as well as ok
    bad = _rtl("2026-11-25T00:00:00+0000", True, "20261125T000000-dddddd")
    bad["metrics"]["bit_exact"]["value"] = False
    assert _row([bad])["twin_rtl"] == "FAIL"


def test_a_cost_whose_latest_run_missed_timing_is_marked():
    def cost(ts, wns, rid):
        return {"id": rid, "ts": ts, "study": "s", "harness": "replay", "workload": "w",
            "variant": "mul_lsb", "unit": "mul_lsb",
                "link": "cost", "tier": "synth_fpga", "role": "candidate", "ok": wns >= 0,
                "params": {"SCOPE": "cell", "OP": "mul", "W": 8, "T": 2},
                "metrics": {"lut": {"value": 40, "unit": "count"},
                            "wns_ns": {"value": wns, "unit": "ns"}}}
    rows = [cost("2026-11-01T00:00:00+0000", 0.5, "20261101T000000-aaaaaa"),
            cost("2026-11-25T00:00:00+0000", -0.3, "20261125T000000-bbbbbb")]
    assert _row(rows)["lut_cell"] == "40 FAIL"
    assert _row(rows[:1])["lut_cell"] == 40


def test_a_cost_shown_fail_draws_no_ratio_from_an_older_pair():
    def cost(ts, wns, rid, variant, role, lut):
        return {"id": rid, "ts": ts, "study": "s", "harness": "replay", "workload": "w",
                "variant": variant, "unit": variant, "link": "cost", "tier": "synth_fpga",
                "role": role, "ok": wns >= 0,
                "params": {"SCOPE": "cell", "OP": "mul", "W": 8, "T": 2},
                "metrics": {"lut": {"value": lut, "unit": "count"},
                            "wns_ns": {"value": wns, "unit": "ns"}}}
    rows = [cost("2026-11-01T00:00:00+0000", 0.5, "20261101T000000-aaaaaa", "mul_lsb",
                 "candidate", 40),
            cost("2026-11-01T00:00:00+0000", 0.5, "20261101T000000-bbbbbb", "mul_exact",
                 "baseline", 80)]
    assert _row(rows)["lut_cell_ratio"] == 0.5  # the passing pair
    rows.append(cost("2026-11-25T00:00:00+0000", -0.3, "20261125T000000-cccccc", "mul_lsb",
                     "candidate", 41))
    assert _row(rows)["lut_cell"] == "41 FAIL" and _row(rows)["lut_cell_ratio"] is None
