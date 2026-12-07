"""asp next after a second cold-start trial (stream unit bit_hist, 2026-11-26): no advice
that a step listed with it makes stale, and a [baseline] item the verdict has settled is
answered, not repeated."""

from __future__ import annotations

from agentsparse.flow import new
from agentsparse.guide import advice


def _template():
    from pathlib import Path

    import pytest

    tpl = Path(__file__).resolve().parents[2] / "agentsparse-hw-template"
    if (tpl / "template.toml").is_file():
        return tpl
    try:
        return new.template_dir(None)
    except new.NewError as exc:
        pytest.skip(f"no study template: {exc}")


def test_no_git_rm_of_the_example_while_harness_init_will_remove_it(tmp_path):
    from agentsparse import guide

    study = tmp_path / "vsc"
    new.create(study, flavor="rtl", harness="stream", template=_template(), git=True)
    state = guide.read(study, lint=False)
    assert state.worked_example and not state.harness_ready  # before harness init
    steps = advice._hardware(state)
    example = [s for s in steps if s.title == "Replace the template's worked example"]
    assert example, [s.title for s in steps]
    assert not any(c.startswith("git rm") for c in example[0].commands), example[0].commands
    assert "asp harness init" in example[0].why


def _harness_cost_steps(tmp_path, verdict: str | None):
    """A stream study whose Q1 asks for cost (test_guide's tiny study), one unpaired cost
    record, and ``verdict`` as verdict.md (``{id}``: the record's short id)."""
    from test_guide import make_study

    from agentsparse import guide, results

    root = make_study(tmp_path, git=False)  # Q1: cost at synth_fpga; Q2: function
    toml = root / "study.toml"
    toml.write_text(toml.read_text().replace('name = "none"', 'name = "stream"', 1)
                    if 'name = "none"' in toml.read_text()
                    else toml.read_text() + '\n[harness]\nname = "stream"\n')
    rec = results.record(root, link="cost", tier="est_fpga", estimated=True, ok=True,
                         metrics={"lut": 2451, "ff": 42}, tools={"yosys": "0.68"},
                         params={"clk_mhz": 300})
    results.append(root, rec)
    if verdict is not None:
        (root / "verdict.md").write_text(verdict.format(id=rec["id"].rsplit("-", 1)[-1]))
    state = guide.read(root, lint=False)
    assert state.harness == "stream" and [r["id"] for r in state.unpaired] == [rec["id"]]
    return [s for s in advice._evidence(state) if s.phase == "baseline"], rec


def _open(steps) -> bool:
    return any("no baseline the tools can produce" in s.title for s in steps)


def test_the_step_shows_exactly_what_settles_it(tmp_path):
    steps, rec = _harness_cost_steps(tmp_path, None)
    assert _open(steps)
    why = steps[0].why
    assert "## Answer: Q1" in why and "No same-tier cost baseline" in why
    assert rec["id"].rsplit("-", 1)[-1] in why


def test_the_cost_answer_in_the_stated_words_settles_it(tmp_path):
    steps, _ = _harness_cost_steps(
        tmp_path, "# Verdict\n\n## Answer: Q1\n2451 LUT (`{id}`). No same-tier cost "
        "baseline exists (the harness pass-through is not costed), so this is the unit's "
        "own cost.\n")
    assert not _open(steps)


def test_a_baseline_named_beside_the_record_elsewhere_settles_nothing(tmp_path):
    # a review found: "Its throughput beats the baseline by far at modest cost (`id`)" in Q2
    steps, _ = _harness_cost_steps(
        tmp_path, "# Verdict\n\n## Answer: Q2\nIts throughput beats the baseline by far "
        "at modest cost (`{id}`).\n")
    assert _open(steps)


def test_the_cost_answer_without_the_words_or_the_record_stays_open(tmp_path):
    steps, _ = _harness_cost_steps(
        tmp_path / "a", "# Verdict\n\n## Answer: Q1\nNo reference cost; the figure is "
        "the unit's own (`{id}`).\n")
    assert _open(steps)
    steps, _ = _harness_cost_steps(
        tmp_path / "b", "# Verdict\n\n## Answer: Q1\nNo same-tier cost baseline exists.\n")
    assert _open(steps)


def test_the_stream_starter_states_one_packing_latency():
    """The starter's header (a copy of st_passthrough's) said "3 when packing", its
    walkthrough "2". The golden model (model/passthrough.py::latency, which the baseline's
    bench asserts) gives K + 2 cycles from a packed word's first input word, so 3 from the
    word that completes it."""
    import re
    from pathlib import Path

    from agentsparse.harness.stream import starter
    from agentsparse.harness.stream.model import config, passthrough

    pkg = Path(starter.__file__).parent
    header = (pkg / "rtl" / "st_passthrough.sv").read_text()
    texts = {"header": header, "starter walkthrough": starter.WALK,
             "example walkthrough": (pkg / "example" / "walkthrough.md").read_text()}
    nums = {k: re.search(r"\((\d+) when packing", t).group(1) for k, t in texts.items()}
    assert len(set(nums.values())) == 1, nums
    p = config.params({"IN_W": 32, "OUT_W": 64})
    k = p["OUT_W"] // p["IN_W"]
    assert int(nums["header"]) == passthrough.latency(4096, p) - (k - 1)


def test_a_committed_dossier_regenerates_unchanged(tmp_path, monkeypatch):
    """dossier.md named the HEAD commit, so committing it changed what the next `asp
    dossier` wrote: a cold-start user committed twice and the tree was still dirty. It names
    the last commit that changed the study, generated reports aside."""
    import subprocess

    from agentsparse import dossier, results

    def git(*a):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=study,
                       check=True, capture_output=True)

    study = tmp_path / "vsc"
    new.create(study, flavor="rtl", harness="stream", template=_template(), git=True)
    monkeypatch.chdir(study)
    results.append(study, results.record(study, link="cost", tier="est_fpga",
                                         estimated=True, ok=True, metrics={"lut": 9},
                                         tools={"yosys": "0.68"}, params={"clk_mhz": 300}))
    git("add", "-A")
    git("commit", "-qm", "records")
    dossier.write(study, study / "dossier.md", lint=False)
    git("add", "-A")
    git("commit", "-qm", "dossier")
    first = (study / "dossier.md").read_text()
    dossier.write(study, study / "dossier.md", lint=False)
    assert (study / "dossier.md").read_text() == first
