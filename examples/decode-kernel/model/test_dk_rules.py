"""The rounding rule at exact halves (docs/system-check.md, "The rounding rule at exact
halves"; R1c). Every quantiser of toy-B has a tie limit of 0, so the rule decides the
codes and must be exercised:

- the stand-in's rule vectors, driven through its own quantiser datapath and declared
  ``datapath``, exercise it, and a clean run reads a plain PASS;
- a half-away rounding unit in the datapath then fails the check at the rule vector,
  although the run's own float values hold no exact half there;
- rule vectors computed from the declared rule (``model``) cannot see that defect: declared
  ``model`` the run reads ROUNDING RULE NOT EXERCISED; declared ``datapath`` (a kernel that
  misreports its vectors) the run reads a plain PASS. That is the check's limit: it trusts
  run.json's word for where the vectors came from.
"""

from __future__ import annotations

import dk_run as R
import dk_standin as S
from agentsparse.bridge.system import check

STEPS = 8
HALF_AWAY = S.Defects(round_mode=("down_in_quant", "half_away", 3, 1))


def _check(toyb, tmp_path, defects=None, made="datapath", said=None):
    m, emu, images, _ = toyb
    sf = R.write_state(tmp_path / "s.npz", emu.prefill(R.prompt_tokens(1, 512)))
    out = tmp_path / "r"
    S.write_run(images, emu.cfg, 8, m, sf, STEPS, out, defects=defects, rule_vectors=made,
                rule_source=said)
    return check.check_run(m, out, controls="none")


def test_datapath_vectors_exercise_every_rule(toyb, tmp_path):
    out = _check(toyb, tmp_path)
    assert out.ok and "ROUNDING RULE" not in out.verdict, out.lines
    line = next(x for x in out.lines if "rounding rule at exact halves" in x)
    assert line.count("produced by: datapath") == 9 and line.count("exercises it") == 9


def test_half_away_datapath_fails_at_the_rule_vector(toyb, tmp_path):
    out = _check(toyb, tmp_path, HALF_AWAY)
    assert not out.ok, out.lines
    assert any("rounding rule differs at an exact half at down_in_quant" in f
               for f in out.doc["failures"]), out.doc["failures"]
    assert out.doc["metrics"]["blocks_failed"] == 0      # the run's own data hold no half


def test_no_rule_vectors_is_a_soft_pass(toyb, tmp_path):
    out = _check(toyb, tmp_path, made=None)
    assert out.ok and "ROUNDING RULE NOT EXERCISED" in out.verdict, out.lines


def test_model_vectors_do_not_see_a_half_away_datapath(toyb, tmp_path):
    out = _check(toyb, tmp_path, HALF_AWAY, made="model")
    assert out.ok and "ROUNDING RULE NOT EXERCISED" in out.verdict, out.lines
    assert "down_in_quant" in out.verdict


def test_model_vectors_declared_datapath_are_what_the_check_cannot_see(toyb, tmp_path):
    out = _check(toyb, tmp_path, HALF_AWAY, made="model", said="datapath")
    assert out.ok and "ROUNDING RULE" not in out.verdict, out.lines
