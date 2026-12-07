"""Don't-care inputs carry random values in every Bench (``flow.tb``): in reset and in a
stream gap. The simulator's random start covers the design's registers only; a bench that
held its inputs at zero in reset and left the last payload on a stream in a gap let a
design that captures an input in reset (a mutation run's surviving mutant of asp_mac_lanes: a
stage's valid reset to 1) or uses a payload nobody offered pass. Both planted faults pass
with ``ASP_TB_SCRAMBLE=0`` and fail by default; the correct design passes on every seed."""

from pathlib import Path

import pytest

from agentsparse.flow import tb
from agentsparse.harness.lib import cocotb_run

AVAILABLE, WHY = cocotb_run.available()
FIX = Path(__file__).parent / "fixtures" / "bench_scramble"


def _run(tmp_path: Path, bug: int, env: dict[str, str]) -> dict:
    return cocotb_run.run(top="scr_sum", sources=[FIX / "scr_sum.sv"],
                          test_module="test_scr_sum", test_dir=FIX,
                          build_dir=tmp_path / f"b{bug}", parameters={"BUG": bug}, env=env)


@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
@pytest.mark.parametrize("bug", [1, 2], ids=["input-captured-in-reset", "payload-in-gap"])
def test_planted_fault_hidden_by_held_inputs_fails_with_scrambled_inputs(bug, tmp_path):
    held = _run(tmp_path, bug, {"ASP_TB_SCRAMBLE": "0"})
    assert held["ok"], held.get("log_tail") or held.get("error")  # what the old bench hid
    for seed in ("1", "2"):
        out = _run(tmp_path, bug, {"ASP_SEED": seed})
        assert out["ok"] is False, f"seed {seed}: the planted fault {bug} passed"


@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
def test_missing_reset_behind_a_clear_input_still_fails(tmp_path):
    """A clear input is no stream payload: it keeps its idle value in reset, so it cannot
    do the reset's work, and the random start shows the missing reset."""
    for seed in ("1", "2"):
        out = _run(tmp_path, 3, {"ASP_SEED": seed})
        assert out["ok"] is False, f"seed {seed}: the missing reset passed"


@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
def test_correct_design_passes_on_every_seed(tmp_path):
    for seed in ("1", "2", "3"):
        out = _run(tmp_path, 0, {"ASP_SEED": seed})
        assert out["ok"], out.get("log_tail") or out.get("error")


def test_only_stream_payload_is_driven_at_random_in_reset():
    names = ["in_valid", "in_a", "in_b", "in_first", "in_last", "out_ready", "clear",
             "start", "cfg_len", "s_axis_tvalid", "s_axis_tdata", "s_axis_tready", "rst_n"]
    assert tb.junk_inputs(names) == ["in_a", "in_b", "in_first", "in_last", "s_axis_tdata"]
    assert tb.junk_inputs(["clear", "mode", "data"]) == []  # no stream, nothing random


def test_handshakes_clocks_and_resets_keep_their_idle_values():
    for name in ("in_valid", "out_ready", "s_axis_tvalid", "m_tready", "rst_n", "rst_ni",
                 "aresetn", "clk", "clk_i", "soft_reset", "in_vld", "out_rdy"):
        assert not tb.scrambled(name), name
    for name in ("in_data", "in_a", "in_first", "in_last", "cfg_len", "q_base", "start",
                 "first", "mode"):
        assert tb.scrambled(name), name
