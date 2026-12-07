"""The protocol monitor with the framework's own testbench timing (``flow.tb.Bench``,
falling-edge drivers), in simulation: attached as its docstring says it passes a correct
stage (it used to sample just after the rising edge and report a payload change while
stalled on a correct design); ``Bench`` watches every stream it drives by default, so a
payload gated by ready (a quiet bus) and a valid dropped while stalled fail the test with
no line of the testbench asking for it. Skipped cleanly when the simulator is absent."""

from pathlib import Path

import pytest

from agentsparse.harness.lib import cocotb_run

AVAILABLE, WHY = cocotb_run.available()
pytestmark = pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
FIX = Path(__file__).parent / "fixtures" / "bench_monitor"


def _run(tmp_path, bug: str, mode: str) -> dict:
    return cocotb_run.run(top="bench_stage", sources=[FIX / "bench_stage.sv"],
                          test_module="test_bench_stage", test_dir=FIX,
                          build_dir=tmp_path, env={"ASP_BUG": bug, "ASP_MODE": mode})


@pytest.mark.parametrize("mode", ["attach", "bench", "auto"])
def test_monitor_passes_a_correct_stage_under_bench_timing(mode, tmp_path):
    out = _run(tmp_path, "none", mode)
    assert out["ok"], out.get("log_tail") or out.get("error")


@pytest.mark.parametrize(("bug", "rule"), [("gate", "V2"), ("drop", "V1")])
@pytest.mark.parametrize("mode", ["bench", "auto"])
def test_bench_default_monitor_catches_a_planted_bug(bug, rule, mode, tmp_path):
    """``auto`` (found in use, 2026-11-24): on a Verilator top it used to pick up the internal
    push_valid/push_ready pair and raise for a payload it could not name."""
    out = _run(tmp_path, bug, mode)
    log = out.get("log_tail") or ""
    assert out["ok"] is False and "ProtocolError" in log, log
    assert f"{rule} cycle" in log and "bench_stage.out" in log, log
