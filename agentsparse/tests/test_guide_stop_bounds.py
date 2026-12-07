"""No command `asp next` prints for a brief that stops below Vivado starts a vendor tool when
followed as printed (the `asp sweep --grid ...` hint once had no
`--through`, and `asp sweep` runs through synth_fpga by default).

The oracle here is this file's own reading of which commands reach Vivado, not the code's
(`guide.bounds`): `asp regress` and `asp sweep` unless `--through` names a rung below
synthesis, `asp synth` unless `--est` (or `explain`), `asp fit`, `asp gls`, `asp deploy
build|run`, `asp xclbin run`, `asp replay run` unless it stops below synthesis."""

from __future__ import annotations

import ast
import re
import shlex
from pathlib import Path

import pytest

from agentsparse.guide import advice, bounds
from agentsparse.guide.state import LINK_TIERS, State
from agentsparse.project.tiers import TIER_ORDER

# --through values whose regression stops before Vivado (in either flavor; hls runs its
# co-simulation before synthesis, the stall step Verilator on the RTL csynth made, and the
# seam check follows synthesis)
BELOW_SYNTH = {"mirror", "golden", "model", "lint", "sim", "sim_rtl", "sim_c", "prove",
               "harness", "est_fpga", "hls", "csynth", "csim", "cosim", "stall"}
REPLAY_BELOW = {"model", "sim", "asic", "asic-route"}


def launches_vendor(cmd: str) -> bool:
    text = cmd.split("   (", 1)[0].strip()
    if not text.startswith("asp "):
        return False  # prose: "(above the brief's stop tier ...)", "(no harness yet ...)"
    for part in text.split("&&"):
        toks = shlex.split(part)[1:]
        if not toks:
            continue
        sub, rest = toks[0], toks[1:]
        through = rest[rest.index("--through") + 1] if "--through" in rest else None
        if sub in ("regress", "sweep") and through not in BELOW_SYNTH:
            return True
        if sub == "synth" and "--est" not in rest and rest[:1] != ["explain"]:
            return True
        if sub in ("fit", "gls"):
            return True
        if sub in ("deploy", "xclbin") and rest[:1] in (["build"], ["run"]):
            return True
        if sub == "replay" and rest[:1] == ["run"] and through not in REPLAY_BELOW:
            return True
    return False


def test_the_oracle_sees_the_reviewers_route():
    assert launches_vendor("asp sweep --grid NAME=V1,V2 ...   (a sweep runs the declared "
                           "baseline beside each point)")
    assert not launches_vendor("asp synth --est   (the yosys estimate alone)")


def _templates() -> list[str]:
    """Every string in guide/advice.py that is an `asp ...` command, an f-string's fields
    filled with the worst case (a Vivado tier)."""
    tree = ast.parse(Path(advice.__file__).read_text())
    pieces = {id(v) for n in ast.walk(tree) if isinstance(n, ast.JoinedStr) for v in n.values}
    out: list[str] = []
    for node in ast.walk(tree):
        if id(node) in pieces:
            continue  # a literal part of an f-string: the f-string is the template
        if isinstance(node, ast.JoinedStr):
            text = "".join(v.value if isinstance(v, ast.Constant) else "synth_fpga"
                           for v in node.values)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
        else:
            continue
        if re.match(r"asp [a-z]", text):
            out.append(text)
    return sorted(set(out))


@pytest.mark.parametrize("flavor", ["rtl", "hls"])
def test_every_hint_template_stays_below_vivado_for_an_estimate_stop(flavor):
    templates = _templates()
    assert any(t.startswith("asp sweep") for t in templates)  # the walk sees them
    leaks = [(t, bounds.bound(t, "est_fpga", flavor)) for t in templates
             if launches_vendor(bounds.bound(t, "est_fpga", flavor))]
    assert leaks == []


@pytest.mark.parametrize("flavor", ["rtl", "hls"])
def test_every_command_for_a_rung_stays_below_vivado(tmp_path, flavor):
    from agentsparse import study as study_mod

    root = tmp_path / "s"
    root.mkdir()
    (root / "study.toml").write_text(f'[study]\nname = "s"\nflavor = "{flavor}"\n'
                                     'top = "u"\n[target]\nclk_mhz = 300\n')
    leaks = []
    for harness in ("none", *advice.HARNESSES, "kernel-slot"):
        state = State(root, study_mod.load(root))
        state.harness, state.stop_tier = harness, "est_fpga"
        for link in LINK_TIERS:
            for tier in TIER_ORDER:
                cmd = bounds.bound(advice.command_for(link, tier, state), "est_fpga", flavor)
                if launches_vendor(cmd):
                    leaks.append((harness, link, tier, cmd))
    assert leaks == []


def test_an_estimate_stop_keeps_a_vivado_free_rung_as_a_command():
    # the hint is kept runnable where the stop has a rung of its own
    assert bounds.bound("asp sweep --grid K=1,2 ...   (a sweep runs the declared baseline "
                        "beside each point)", "est_fpga", "rtl").startswith(
        "asp sweep --through est_fpga --grid K=1,2")
    assert bounds.bound("asp regress --through synth_fpga", "synth_fpga") == \
        "asp regress --through synth_fpga"  # within the stop: unchanged
    above = bounds.bound("asp synth --impl --role baseline", "est_fpga")
    assert above.startswith("(above the brief's stop tier est_fpga")
    hls = advice.command_for("cost", "est_fpga", _hls_state("est_fpga"))
    assert "no rung that stops at the yosys estimate" in hls and not launches_vendor(hls)


def _hls_state(stop):
    class S:
        harness = "none"
        flavor = "hls"
        study = None
        stop_tier = stop
    return S()


def test_the_trial_study_with_a_declared_baseline_gets_a_bounded_sweep(tmp_path):
    """The reviewer's case: [baseline] params declared, a candidate unpaired, the brief
    stopping at est_fpga."""
    from test_guide import BRIEF, CONTRACT, _git, make_study

    from agentsparse import guide, results

    brief = BRIEF.replace("Stop at `synth_fpga`. No bitstream, no card. Open.",
                          "Stop at `est_fpga`. No Vivado.")
    root = make_study(tmp_path, brief=brief)
    plan = ("- Q1: cost at `est_fpga`, metrics `lut`.\n"
            "- Q2: function at `sim_rtl`, metrics `bit_exact`.\n")
    (root / "contract.md").write_text(
        CONTRACT.split("## 8. Evidence plan")[0].format(status="approved")
        + "## 8. Evidence plan\n" + plan)
    toml = root / "study.toml"
    toml.write_text(toml.read_text() + "\n[baseline]\nparams = {N = 4}\n")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "plan")
    results.append(root, results.record(root, link="cost", tier="est_fpga", estimated=True,
                                        ok=True, metrics={"lut": 9}, tools={"yosys": "1"},
                                        params={"clk_mhz": 300}))
    state = guide.read(root, lint=False)
    cmds = [c for s in guide.steps(state) for c in s.commands]
    assert any(c.startswith("asp sweep --through est_fpga") for c in cmds), cmds
    assert [c for c in cmds if launches_vendor(c)] == [], cmds
