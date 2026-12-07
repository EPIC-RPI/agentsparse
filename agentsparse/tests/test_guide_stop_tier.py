"""``asp next``: an accuracy question planned at ``eval`` (or a projection) is not "above
the brief's stop tier" when that stop tier is a hardware tier: TIER_ORDER puts ``eval``
after the card, but a model evaluation is not a rung of the hardware ladder."""

from __future__ import annotations

from test_guide import BRIEF, CONTRACT, _git, make_study

from agentsparse import guide

PLAN = ("- Q1: cost at `synth_fpga`, metrics `lut`.\n"
        "- Q2: accuracy at `eval`, metrics `ppl`.\n"
        "- Q3: projection at `projection`, metrics `speedup`.\n"
        "- Q4: cost at `route_asic`, metrics `area_um2`.\n")


def test_eval_and_projection_are_off_the_hardware_ladder(tmp_path):
    brief = BRIEF.replace("2. Cycles per element.", "2. Perplexity.\n3. Speedup at the "
                          "landing spot.\n4. Area in ASAP7.")
    root = make_study(tmp_path, brief=brief)  # Limits: stop at synth_fpga
    contract = CONTRACT.split("## 8. Evidence plan")[0] + "## 8. Evidence plan\n" + PLAN
    (root / "contract.md").write_text(contract.format(status="approved"))
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "plan")
    state = guide.read(root, lint=False)
    assert state.stop_tier == "synth_fpga"
    above = [s.title for s in guide.steps(state) if "above the brief's stop tier" in s.title]
    assert above == ["Q4 is planned at route_asic, above the brief's stop tier synth_fpga"]


def _above(tmp_path, limits: str, plan: str, questions: int) -> tuple[str | None, list[str]]:
    brief = BRIEF.replace("Stop at `synth_fpga`. No bitstream, no card. Open.", limits)
    qs = "\n".join(f"{n}. Question {n}." for n in range(1, questions + 1))
    brief = brief.split("## Questions")[0] + "## Questions\n" + qs + "\n\n## Limits" + \
        brief.split("## Limits", 1)[1]
    root = make_study(tmp_path, brief=brief)
    contract = CONTRACT.split("## 8. Evidence plan")[0] + "## 8. Evidence plan\n" + plan
    (root / "contract.md").write_text(contract.format(status="approved"))
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "plan")
    state = guide.read(root, lint=False)
    return state.stop_tier, [s.title for s in guide.steps(state)
                             if "above the brief's stop tier" in s.title]


def test_a_cost_stop_at_the_estimate_leaves_the_simulation_below_it(tmp_path):
    # a cold-start user's brief: "Stop at `est_fpga`", function and behaviour at sim_rtl;
    # asp next said "Q1 is planned at sim_rtl, above the brief's stop tier est_fpga"
    tier, above = _above(tmp_path, "Stop at `est_fpga`. No Vivado, no bitstream, no card.",
                         "- Q1: function at `sim_rtl`, metrics `bit_exact`.\n"
                         "- Q2: behaviour at `sim_rtl`, metrics `latency_cycles`; cost at "
                         "`est_fpga`, metrics `lut`.\n", 2)
    assert tier == "est_fpga"
    assert above == []


def test_a_real_plan_above_an_estimate_stop_is_still_reported(tmp_path):
    tier, above = _above(tmp_path, "Stop at `est_fpga`. No Vivado, no bitstream, no card.",
                         "- Q1: cost at `synth_fpga`, metrics `lut`.\n"
                         "- Q2: function at `fpga`, metrics `bit_exact`.\n"
                         "- Q3: cost at `route_asic`, metrics `area_um2`.\n", 3)
    assert tier == "est_fpga"
    assert above == ["Q1 is planned at synth_fpga, above the brief's stop tier est_fpga",
                     "Q2 is planned at fpga, above the brief's stop tier est_fpga",
                     "Q3 is planned at route_asic, above the brief's stop tier est_fpga"]


def test_the_estimate_is_above_a_simulation_stop(tmp_path):
    # the other direction: the yosys estimate is the synthesis step's, after sim_rtl
    tier, above = _above(tmp_path, "Simulation only; not synthesis.",
                         "- Q1: function at `sim_rtl`, metrics `bit_exact`.\n"
                         "- Q2: cost at `est_fpga`, metrics `lut`.\n", 2)
    assert tier == "sim_rtl"
    assert above == ["Q2 is planned at est_fpga, above the brief's stop tier sim_rtl"]


def test_limits_naming_both_stop_at_the_later_rung():
    from agentsparse.guide.state import stop_tier

    assert stop_tier("Simulate at `sim_rtl`, then stop at `est_fpga`.", "rtl")[0] == "est_fpga"


def test_every_pair_of_an_entry_is_checked_against_the_stop_tier(tmp_path):
    # only an entry's first `link at tier` pair was checked, so a
    # cost pair above the stop tier after a function pair within it passed unnoticed
    tier, above = _above(tmp_path, "Stop at `sim_rtl`. No Vivado, no bitstream, no card.",
                         "- Q1: function at `sim_rtl`, metrics `bit_exact`; cost at "
                         "`route_fpga`, metrics `lut`.\n"
                         "- Q2: behaviour at `sim_rtl`, metrics `latency_cycles`.\n", 2)
    assert tier == "sim_rtl"
    assert above == ["Q1 is planned at route_fpga, above the brief's stop tier sim_rtl"]
