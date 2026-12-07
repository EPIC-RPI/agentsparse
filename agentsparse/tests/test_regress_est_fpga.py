"""``asp regress --through est_fpga``: the open-tool estimate as a rung of its own. A cold-
start user whose brief stopped at `est_fpga` had no clean command: `--through` did not
offer it, and the hint `asp next` printed (`--through synth_fpga` under
`ASP_SLOT_POLICY=forbid`) wrote the record and then exited 2 on a vendor-slot refusal, or
started Vivado without the variable. ``est_fpga`` is a ``--through`` rung the synthesis
step stops at, as ``route_fpga`` is one it continues to: the yosys estimate, its record id
printed, a pass, no vendor tool."""

from __future__ import annotations

import pytest
from test_flow import study  # noqa: F401  (the fixture)

from agentsparse import results
from agentsparse.flow import regress, rtl

UTIL = {"lut": 2451, "ff": 42, "dsp": 0, "carry": 10, "bram_tiles": 0, "lut_as_memory": 0}


def _yosys(*a):
    return {"ok": True, "utilization": dict(UTIL), "tools": {"yosys": "0.68"}}


def _no_vendor(*a, **k):
    raise AssertionError("a vendor tool was reached")


def test_through_est_fpga_runs_the_estimate_only(study, monkeypatch):  # noqa: F811
    monkeypatch.delenv("ASP_SLOT_POLICY", raising=False)
    monkeypatch.setattr(rtl, "yosys_estimate", _yosys)
    monkeypatch.setattr(rtl, "vivado_tools", lambda: True)  # a host with Vivado
    monkeypatch.setattr(rtl, "vivado_run", _no_vendor)
    assert regress.through_step("rtl", "est_fpga") == "est_fpga"
    lines: list[str] = []
    out = regress.Run(study, through="est_fpga", echo=lines.append,
                      only=["mirror", "synth_fpga"]).run()
    assert out["ok"] and out["gaps"] == [], out["steps"]  # exit 0, not "with gaps"
    rec = [r for r in results.load(study) if r["tier"] == "est_fpga"][-1]
    assert rec["metrics"]["lut"]["value"] == 2451
    text = "\n".join(lines)
    assert rec["id"].rsplit("-", 1)[-1] in text, text  # the record is named
    assert "Vivado not run" in text
    assert out["records"] == [rec["id"]]


def test_through_synth_fpga_still_runs_vivado_after_the_estimate(study, monkeypatch):  # noqa: F811
    seen: list[str] = []

    def fake_run(*a, **k):
        seen.append("vivado")
        return {"ok": False, "error": "stop here"}

    monkeypatch.setattr(rtl, "yosys_estimate", _yosys)
    monkeypatch.setattr(rtl, "vivado_tools", lambda: True)
    monkeypatch.setattr(rtl, "vivado_run", fake_run)
    regress.Run(study, echo=None, only=["mirror", "synth_fpga"]).run()
    assert seen == ["vivado"]


@pytest.mark.parametrize("y, status", [({"ok": False, "skipped": True}, "skip"),
                                       ({"ok": False, "error": "boom"}, "fail")])
def test_through_est_fpga_without_an_estimate_never_passes(study, monkeypatch, y,  # noqa: F811
                                                            status):
    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: dict(y))
    monkeypatch.setattr(rtl, "vivado_tools", lambda: True)
    monkeypatch.setattr(rtl, "vivado_run", _no_vendor)
    out = regress.Run(study, through="est_fpga", echo=None,
                      only=["mirror", "synth_fpga"]).run()
    assert out["steps"][-1]["status"] == status


def test_asp_next_names_the_rung_without_an_environment_variable(tmp_path):
    from agentsparse.guide import advice
    from agentsparse.guide.state import State

    cmd = advice.command_for("cost", "est_fpga", State(tmp_path, None))
    assert "ASP_SLOT_POLICY" not in cmd and "synth_fpga" not in cmd


def test_asp_synth_est_is_the_estimate_alone(study, monkeypatch, capsys):  # noqa: F811
    """`asp synth --est`: the synthesis rung alone (mirror and the estimate), as
    `asp synth --impl` is the route rung: no simulation, no prove step whose gap would make
    the exit 3, no vendor tool; exit 0 with the record named."""
    from agentsparse import cli

    monkeypatch.delenv("ASP_SLOT_POLICY", raising=False)
    monkeypatch.setattr(rtl, "yosys_estimate", _yosys)
    monkeypatch.setattr(rtl, "vivado_tools", lambda: True)
    monkeypatch.setattr(rtl, "vivado_run", _no_vendor)
    monkeypatch.setattr(rtl, "sim_tools", _no_vendor)  # nothing simulates
    monkeypatch.chdir(study)
    assert cli.main(["synth", "--est"]) == 0
    out = capsys.readouterr().out
    rec = [r for r in results.load(study) if r["tier"] == "est_fpga"][-1]
    assert rec["id"].rsplit("-", 1)[-1] in out and "Vivado not run" in out
    assert "sim_rtl" not in out and "prove" not in out


def test_asp_next_names_asp_synth_est(tmp_path):
    from agentsparse.guide import advice
    from agentsparse.guide.state import State

    assert advice.command_for("cost", "est_fpga", State(tmp_path, None)).startswith(
        "asp synth --est")


def test_a_failed_estimate_under_est_does_not_promise_vivado(study, monkeypatch):  # noqa: F811
    # a review found: "yosys estimate FAILED (advisory; Vivado runs regardless)" under --est
    monkeypatch.setattr(rtl, "yosys_estimate", lambda *a: {"ok": False, "error": "boom"})
    monkeypatch.setattr(rtl, "vivado_tools", lambda: True)
    monkeypatch.setattr(rtl, "vivado_run", _no_vendor)
    out = regress.Run(study, through="est_fpga", echo=None,
                      only=["mirror", "synth_fpga"]).run()
    detail = out["steps"][-1]["detail"]
    assert out["steps"][-1]["status"] == "fail" and "boom" in detail
    assert "Vivado" not in detail, detail
