"""When a synthesis record's worst path runs to an output port (a ready/valid handshake),
its fmax and WNS time the port, not the datapath (2026-11-29, a fresh-user study: both the
unit and its baseline were limited by out_ready -> in_ready, and the dossier answered the
delay question "as planned" from them). The ASIC records carry the datapath's slack and
fmax beside the worst path's, the run warns, and the dossier says so."""

from __future__ import annotations

from agentsparse.asic import reports

GROUPS = {"reg2reg": {"slack_ps": 3095.6, "startpoint": "v_reg", "endpoint": "y_reg"},
          "in2reg": {"slack_ps": 2162.09, "startpoint": "in_a[6]", "endpoint": "y_reg"},
          "reg2out": {"slack_ps": 2555.84, "startpoint": "v_reg", "endpoint": "in_ready"},
          "in2out": {"slack_ps": 1956.51, "startpoint": "out_ready", "endpoint": "in_ready"}}


def test_the_record_carries_the_datapath_and_warns_of_a_port_path():
    m, warn = reports.group_timing(GROUPS, 3333.3)
    assert m["worst_is_datapath"] is False
    assert m["slack_in2reg_ps"] == 2162.09 and m["datapath_slack_ps"] == 2162.09
    assert m["fmax_datapath_mhz"] > 700
    from agentsparse.asic import records

    assert all(records.UNITS.get(k) for k in m)  # each carries its unit in the record
    assert "in2out out_ready -> in_ready" in warn and "datapath's worst slack" in warn
    _, warn = reports.group_timing(GROUPS, 3333.3, 0.2)
    assert "input delay 0.2 of the period" in warn and "moves with the clock" in warn
    data = {g: p for g, p in GROUPS.items() if g in ("reg2reg", "in2reg")}
    m, warn = reports.group_timing(data, 3333.3)
    assert m["worst_is_datapath"] is True and warn == ""

