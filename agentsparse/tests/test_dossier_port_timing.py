"""When a synthesis record's worst path runs to an output port (a ready/valid handshake),
its fmax and WNS time the port, not the datapath (2026-11-29, a fresh-user study: both the
unit and its baseline were limited by out_ready -> in_ready, and the dossier answered the
delay question "as planned" from them). The ASIC records carry the datapath's slack and
fmax beside the worst path's, the run warns, and the dossier says so."""

from __future__ import annotations

from agentsparse.dossier import brief


def test_the_dossier_reads_a_port_path_from_the_metric_or_an_older_note():
    note = ("pre-layout; worst paths: reg2reg 3095.6 ps v_reg -> y_reg (8 cells: 2 OR2); "
            "in2reg 2162.09 ps in_a[6] -> y_reg (20 cells: 3 OA211); "
            "in2out 1956.51 ps out_ready -> in_ready (2 cells: 1 OR2)")
    old = {"tier": "synth_asic", "metrics": {}, "note": note}
    assert brief.port_limited(old) == "in2out out_ready -> in_ready"
    new = {"tier": "synth_asic", "note": note,
           "metrics": {"worst_is_datapath": {"value": True, "unit": "bool"}}}
    assert brief.port_limited(new) is None
    fpga = {"tier": "synth_fpga", "metrics": {}, "note": note}
    assert brief.port_limited(fpga) is None


def test_an_answer_below_the_planned_tier_is_not_given_as_an_answer():
    """2026-11-29 (a fresh-user study): a question about a hang under back-pressure,
    planned at co-simulation, read "bit exact yes" from C simulation records. Records
    below the planned tier are said to be that, not the answer."""
    from pathlib import Path

    golden = (Path(__file__).parent / "fixtures" / "dossier" / "golden_brief.md").read_text()
    row = next(ln for ln in golden.splitlines() if ln.startswith("| Q6 "))
    assert "partly: only `route_fpga` (plan `route_asic`)" in row
    assert "not answered at the planned `route_asic`; only at `route_fpga`" in row
