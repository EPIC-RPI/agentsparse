"""Guide and style text after an engine study's findings: the
cohesion advisory and the new-module skill agree on functional wiring tops, the S3 text
shows the pipeline form lint accepts, the dossier names a same-unit baseline by its
parameters, asp next proposes prove budgets for unknown proofs, and S16's thresholds are
the study's to set."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from agentsparse.guide import advice
from agentsparse.guide.state import State
from agentsparse.lint import core, sv

PKG = Path(__file__).resolve().parents[1]


def test_the_skill_keeps_a_functional_blocks_wiring_top():
    text = (PKG / "agentsparse" / "guide" / "skilldata" / "new-module" / "SKILL.md").read_text()
    assert "Keep that parent" in text and "regroups unrelated children" in text
    assert "| `smax` (parent) | wire the three |" in text  # the queue sits with the key side


def test_the_s3_text_shows_the_enabled_pipeline_form():
    text = (PKG / "docs" / "contracts" / "hardware-style.md").read_text()
    # v1.3: a pipeline stage loads its input's name under a nested enable, no `_d` copy
    assert "else if (in_ready) s1_valid_q <= in_valid;" in text
    assert "if (in_valid) s1_prod_q <= prod;" in text
    assert "data: not reset, a chain of its own (e)" in text
    assert "no s1_prod_d needed" in text


def test_the_dossier_names_a_same_unit_baseline_by_its_parameters():
    from agentsparse.dossier.report import baseline_name

    st = SimpleNamespace(baseline={}, baseline_params={"DENSE": 1}, top="op_spa",
                         harness={"baseline": "op_passthrough"})
    assert baseline_name(st) == "op_spa, DENSE = 1"  # not the harness's op_passthrough
    st.baseline_params = {}
    assert baseline_name(st) == "op_passthrough"
    st.baseline = {"variant": "dense"}
    assert baseline_name(st) == "dense"


def _formal(unit: str, unknown: int, timeout: int = 900, depth: int = 40) -> dict:
    return {"id": f"r-{unit}", "link": "function", "tier": "formal", "unit": unit, "ok": True,
            "role": "candidate", "metrics": {"unknown": {"value": unknown},
                                             "timeout_s": {"value": timeout},
                                             "depth": {"value": depth}}}


def test_asp_next_proposes_budgets_for_unknown_proofs(tmp_path):
    state = State(root=tmp_path, study=None)
    state.latest = [_formal("spa_planes", 1), _formal("spa_rank", 0)]
    steps = advice._evidence(state)
    step = next(s for s in steps if "proof(s) ended unknown" in s.title)
    assert step.title.startswith("1 proof(s)") and "spa_planes (900 s, depth 40" in step.why
    assert "timeout = 3600, depth = 80" in step.why
    assert step.commands[0] == "asp prove spa_planes --timeout 3600 --depth 80"
    state.latest = [_formal("spa_planes", 0)]
    assert not any("ended unknown" in s.title for s in advice._evidence(state))


def test_s16_thresholds_are_the_studys():
    ctx = sv.Ctx()
    notes: list[str] = []
    core._s16_settings({"function_words": 120, "signs": 3, "lines": 5, "top_blocks": 0},
                       ctx, notes)
    assert ctx.responsibility["function_words"] == 120 and ctx.responsibility_signs == 3
    assert ctx.responsibility["top_blocks"] == 15  # 0 refused, the default kept
    assert any("unknown key(s) ['lines']" in n for n in notes)
    assert any("top_blocks = 0" in n for n in notes)
