"""The system check on tinyasym (docs/system-check.md, "The reference kernels"): asymmetric
per-token codes with a zero point per vector and declared clamp bounds, three histories,
forced tokens and the head's own probes, and the rounding rule at exact halves (a
difference there is the rule's, not a tie, where the upstream is exact; the kernel's rule
vectors close the blind spot where the run's data hold no half). Every path is exact, so
the clean run is bit-equal. NumPy only (the ci tier)."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from agentsparse import exits
from agentsparse.bridge.errors import BridgeError
from agentsparse.bridge.system import check, controls, record, rules, rundir, teacher, ties
from agentsparse.bridge.system import manifest as mf
from agentsparse.bridge.system import verdicts as V

FIX = Path(__file__).parent / "fixtures" / "system" / "tinyasym"
STEPS = 64


def _k1():
    name = "_tinyasym_k1_fixture"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, FIX / "kernel_k1.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


@pytest.fixture(scope="module")
def k1():
    return _k1()


@pytest.fixture(scope="module")
def m(k1):
    return k1.load_manifest()


@pytest.fixture(scope="module")
def state(k1, m):
    return k1.prompt_state(m)


def _run(k1, m, state, tmp_path, steps=STEPS, rule_vectors=False, head_probes=True,
         workload=None, **defects):
    out = tmp_path / "run"
    k1.kernel(m, defects=k1.Defects(**defects)).run(state, steps, out,
                                                     rule_vectors=rule_vectors,
                                                     head_probes=head_probes,
                                                     workload=workload)
    return out


def _fails(doc):
    return [b for b in doc["blocks"] if b["verdict"] == "fail"]


def _rr(doc, q):
    return next(x for x in doc["rounding_rule"] if x["quantiser"] == q)


# .. the clean run .............................................................................


def test_the_clean_run_passes_with_three_histories_and_its_rule_exercised(k1, m, state,
                                                                          tmp_path):
    o = check.check_run(m, _run(k1, m, state, tmp_path, rule_vectors=True))
    assert o.verdict == "PASS" and o.exit == exits.OK, o.lines
    mt = o.doc["metrics"]
    assert mt["blocks_exact"] == STEPS and mt["argmax_equal"] == STEPS
    assert [p.name for p in m.histories()] == ["k_new", "v_new", "sv_new"]
    assert all(r["status"] == "agrees" for r in o.doc["rule_selftest"])
    # the grid of 1/256 puts attn_in's values on exact halves; the codes there agree
    attn = _rr(o.doc, "attn_in_quant")
    assert attn["exercised"] and attn["observed"] > 10
    o_in = _rr(o.doc, "o_in_quant")
    assert o_in["exercised"] and o_in["seen"] == 0  # by the datapath's rule vector only
    assert ("kernel-reported rule vector (produced by: datapath, source declared in "
            "run.json; ") in o_in["how"]
    assert any(x.startswith("  rounding rule at exact halves: ") for x in o.lines)
    s = o.doc["separation"]                      # the block probe's own rule
    assert (s["class"], s["unit"], s["rule"], s["flag"]) == ("fp-basic", "ulp", 0.0, "")


# .. the rounding rule at exact halves .........................................................


def test_rounding_the_shifted_value_is_a_rule_difference_at_an_exact_half(k1, m, state,
                                                                        tmp_path):
    """``rne(v + z)`` against ``rne(v) + z``: equal except at an exact half with ``z``
    odd. With an exact upstream that is a defect named for what it is, not a tie."""
    o = check.check_run(m, _run(k1, m, state, tmp_path, shifted="attn_in_quant"),
                        controls="none")
    assert not o.ok and o.doc["metrics"]["ties"] == 0
    d = o.doc["defects"][0]
    assert d["probe"] == "attn_in_codes" and d["why"].startswith(ties.RULE_AT_HALF)
    assert d["margin"] == 0 and abs(d["card"] - d["emulator"]) == 1


def test_the_other_rounding_rule_is_caught_where_the_run_holds_halves(k1, m, state,
                                                                    tmp_path):
    o = check.check_run(m, _run(k1, m, state, tmp_path, round_rule="attn_in_quant"),
                        controls="none")
    assert not o.ok and _fails(o.doc)[0]["why"].startswith(ties.RULE_AT_HALF)


def test_where_the_data_hold_no_half_the_verdict_says_so_and_rule_vectors_decide(
        k1, m, state, tmp_path):
    run = _run(k1, m, state, tmp_path / "a", round_rule="o_in_quant")
    o = check.check_run(m, run, controls="none")
    assert o.ok and o.exit == exits.GAPS, o.lines    # the blind spot, a soft verdict
    rr = _rr(o.doc, "o_in_quant")
    assert not rr["exercised"] and rr["how"] == "not exercised by this run (0 halves seen)"
    assert "ROUNDING RULE NOT EXERCISED at: " in o.verdict and "o_in_quant" in o.verdict
    assert "attn_in_quant" not in o.verdict.split("NOT EXERCISED at:")[1]
    rec = record.build(None, o.doc, name="tinyasym")
    assert rec["note"].startswith("ROUNDING RULE NOT EXERCISED: ")
    assert o.doc["metrics"]["rule_unexercised"] >= 1
    soft = {v: d for v, d, _ in record.soft_verdicts(rec)}  # what asp next lists
    assert "o_in_quant" in soft[V.RULE_NOT_EXERCISED]
    run = _run(k1, m, state, tmp_path / "b", round_rule="o_in_quant", rule_vectors=True)
    o = check.check_run(m, run, controls="none")
    assert not o.ok
    assert f"{ties.RULE_AT_HALF} at o_in_quant: 128 of 254 codes of the kernel's rule vector " \
        "differ from the emulator's" in o.doc["failures"]
    assert "kernel-reported rule vector (produced by: datapath" in _rr(o.doc, "o_in_quant")["how"]
    clean = check.check_run(m, _run(k1, m, state, tmp_path / "c", rule_vectors=True),
                            controls="none")
    assert clean.ok and all(r["status"] == "equal" for r in clean.doc["rule_vectors"])


def test_rule_vectors_computed_from_the_rule_and_not_the_datapath_prove_nothing(
        k1, m, state, tmp_path):
    """Half-away rounding in the datapath, vectors made from the declared rule (the
    "model" way): they agree with the emulator but must not read as checked."""
    run = _run(k1, m, state, tmp_path, round_rule="o_in_quant", rule_vectors="model")
    o = check.check_run(m, run, controls="none")
    assert o.exit == exits.GAPS and "o_in_quant" in o.verdict.split("NOT EXERCISED at:")[1]
    rr = _rr(o.doc, "o_in_quant")
    assert not rr["exercised"]
    assert "(produced by: model, source declared in run.json;" in rr["how"]
    assert "does not exercise it" in rr["how"]


def test_a_rule_vector_without_halves_of_both_parities_does_not_count(k1, m, state,
                                                                     tmp_path):
    run = _run(k1, m, state, tmp_path, rule_vectors=True)
    doc = json.loads((run / "run.json").read_text())
    for q in ("o_in_quant", "k_quant"):
        f = run / doc["rule_vectors"][q]["file"]
        v = np.arange(-100, 100, dtype=np.float64) if q == "o_in_quant" else \
            np.arange(-100, 100, 2, dtype=np.float64) + 0.5     # no half, one parity
        np.savez(f, v=v, codes=rules.reference(v, "half_even", 0, -127, 127))
        doc["rule_vectors"][q]["sha256"] = rundir.sha256_file(f)
    (run / "run.json").write_text(json.dumps(doc))
    o = check.check_run(m, run, controls="none")
    st = {r["quantiser"]: r for r in o.doc["rule_vectors"]}
    assert st["o_in_quant"]["status"] == st["k_quant"]["status"] == "not exercised"
    assert not _rr(o.doc, "o_in_quant")["exercised"] and not _rr(o.doc, "k_quant")["exercised"]
    assert rules.parities(np.array([0.5, 1.5, 2.5, 3.0])) == (2, 1)


O_IN = 'name = "o_in_quant"\nrule = {rounding = "half_even", qmax = 127}'
EV_ID = "20261126T120000-abc123"


def _evidence(tmp_path, ev):
    return _variant(tmp_path, O_IN, O_IN + f'\nrule_evidence = "{ev}"')


def test_declared_rule_evidence_is_a_soft_verdict_unless_found(k1, tmp_path, state):
    """The review's case: half-away rounding at o_in_quant, which this run does not
    exercise, with a rule_evidence the check cannot look up: never a plain PASS."""
    vm = mf.load(_evidence(tmp_path, EV_ID))
    o = check.check_run(vm, _run(k1, vm, state, tmp_path, round_rule="o_in_quant"),
                        controls="none")
    rr = _rr(o.doc, "o_in_quant")
    assert rr["how"].startswith(f"covered by {EV_ID} (declared; no study around the manifest")
    assert rr["declared"] and not rr["evidence_resolved"] and not rr["soft"]
    assert "ROUNDING RULE BY DECLARED EVIDENCE at: o_in_quant" in o.verdict
    assert o.exit == exits.GAPS and "k_quant" in o.verdict.split("NOT EXERCISED at:")[1]
    rec = record.build(None, o.doc, name="tinyasym")
    note = rec["note"]
    assert note.startswith("ROUNDING RULE NOT EXERCISED: ") and (
        "ROUNDING RULE BY DECLARED EVIDENCE: o_in_quant; " in note)
    soft = {v: d for v, d, _ in record.soft_verdicts(rec)}
    assert soft[V.RULE_DECLARED] == "o_in_quant" and "k_quant" in soft[V.RULE_NOT_EXERCISED]


def _records(root, rows):
    (root / "study.toml").write_text('[study]\nname = "asymstudy"\ntop = "tinyasym"\n')
    (root / "results").mkdir()
    (root / "results" / "records.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))


@pytest.mark.parametrize("rec,why", [
    ({"id": EV_ID, "ok": True, "tier": "sim_rtl", "unit": "o_quantiser"}, ""),
    ({"id": EV_ID, "ok": False, "tier": "sim_rtl", "unit": "o_quantiser"},
     "the record is not ok"),
    ({"id": EV_ID, "ok": True, "tier": "model", "unit": "o_quantiser"},
     "the record's tier model is not a simulation or higher of a unit"),
    ({"id": "20261126T120000-ffffff", "ok": True, "tier": "sim_rtl", "unit": "o"},
     "not in the study's records"),
])
def test_rule_evidence_found_in_the_studys_records(k1, tmp_path, state, rec, why):
    p = _evidence(tmp_path, EV_ID)
    _records(p.parent, [rec])
    vm = mf.load(p)
    o = check.check_run(vm, _run(k1, vm, state, tmp_path), controls="none")
    rr = _rr(o.doc, "o_in_quant")
    if not why:
        assert rr["how"].startswith(f"covered by record {EV_ID} (ok, tier sim_rtl, unit "
                                    "o_quantiser; found in the study's records)")
        assert rr["evidence_resolved"] and "o_in_quant" not in o.verdict
    else:
        assert f"(declared; {why})" in rr["how"]
        assert "ROUNDING RULE BY DECLARED EVIDENCE at: o_in_quant" in o.verdict


@pytest.mark.parametrize("ev", ["anything", "20261126T120000-ABC123", "sha256:abc",
                                "abc123" * 10 + "abcd"])
def test_rule_evidence_of_another_form_is_a_manifest_error(tmp_path, ev):
    with pytest.raises(BridgeError, match="rule_evidence .* is neither a record id"):
        mf.load(_evidence(tmp_path, ev))
    assert mf.EVIDENCE.match("sha256:" + "0" * 64) and mf.EVIDENCE.match(EV_ID)


def test_a_file_digest_as_evidence_stays_declared(k1, tmp_path, state):
    vm = mf.load(_evidence(tmp_path, "sha256:" + "ab" * 32))
    o = check.check_run(vm, _run(k1, vm, state, tmp_path), controls="none")
    assert "(declared; a file digest, not resolved)" in _rr(o.doc, "o_in_quant")["how"]
    assert "ROUNDING RULE BY DECLARED EVIDENCE at: o_in_quant" in o.verdict


def test_the_dossier_row_shows_the_soft_qualifiers(k1, tmp_path, state, capsys,
                                                    monkeypatch):
    from agentsparse.cli import main
    from agentsparse.dossier import report
    from agentsparse.dossier.doc import markdown

    p = _evidence(tmp_path, EV_ID)
    _records(p.parent, [])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ASP_BUILD_DIR", str(tmp_path / "builds"))
    vm = mf.load(p)
    run = _run(k1, vm, state, tmp_path)
    code = main(["-C", str(p.parent), "bridge", "system", "check", str(run), "--controls",
                 "none"])
    out = capsys.readouterr().out
    assert code == exits.GAPS and "ROUNDING RULE BY DECLARED EVIDENCE" in out, out
    text = markdown(report.Builder(p.parent, lint=False).build())
    row = next(x for x in text.splitlines() if "rounding rule by declared evidence" in x)
    assert "rounding rule not exercised" in row


def test_the_rounding_control_is_caught_only_by_the_kernels_data(k1, m, state, tmp_path):
    spec = "round_rule:o_in_quant=half_away"
    for vec, status in ((False, "not caught"), (True, "caught")):
        run = _run(k1, m, state, tmp_path / str(vec), rule_vectors=vec)
        drv = teacher.Driver(m, k1.emulator(m), rundir.open_run(run))
        steps = list(range(8))
        c = controls.run(drv, steps, spec, drv.check(steps))
        assert c.status == status, c
    assert c.where["probe"] == "rule vector o_in_quant"


def test_the_rule_self_test_catches_an_emulator_off_its_declared_rule(k1, m, state,
                                                                   tmp_path):
    """An emulator whose codes() rounds exact halves up after the declared rounding."""
    from agentsparse.bridge.system.ties import margin

    class Off(type(k1.emulator(m))):
        def codes(self, quantiser, v, zero_point=None):
            c = super().codes(quantiser, v, zero_point)
            if quantiser == "k_quant":
                tap = self._taps[quantiser]
                up = (margin(tap.value, 127) == 0) & (c % 2 == 0)
                c = np.where(up.reshape(c.shape), c + 1, c)
                tap.codes = c.copy()
            return c

    run = _run(k1, m, state, tmp_path, steps=4)
    o = check.check_run(m, run, emulator=Off(m), controls="none")
    st = {r["quantiser"]: r for r in o.doc["rule_selftest"]}
    assert st["k_quant"]["status"] == "DIFFERS" and st["v_quant"]["status"] == "agrees"
    assert any("rounds k_quant against its declared rule" in f for f in o.doc["failures"])


def test_reference_rounding():
    v = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 2.4, -2.6])
    assert rules.reference(v, "half_even", 0, -9, 9).tolist() == [-2, -2, 0, 0, 2, 2, 2, -3]
    assert rules.reference(v, "half_away", 0, -9, 9).tolist() == [-3, -2, -1, 1, 2, 3, 2, -3]
    q = mf.Quantiser("q", "half_even", 255, 0.01, "exact", qmin=0)
    sv = rules.standard_vector(q)
    assert sv[0] == 0.5 and sv[-1] == 254.5 and sv.size == 255


# .. zero points and clamps ....................................................................


def test_a_zero_point_dumped_off_fails_its_block(k1, m, state, tmp_path):
    o = check.check_run(m, _run(k1, m, state, tmp_path, z_off=5), controls="none")
    b = _fails(o.doc)[0]
    assert (b["step"], b["layer"], b["failed"]) == (5, 0, "attn_in_z")
    assert "zero point of attn_in_quant differs" in b["why"]


def test_a_code_below_the_declared_clamp_is_a_defect(k1, m, state, tmp_path):
    o = check.check_run(m, _run(k1, m, state, tmp_path, sv_zero=7), controls="none")
    b = _fails(o.doc)[0]
    assert (b["step"], b["failed"]) == (7, "sv_new")
    assert b["why"] == "code 0 outside the declared clamp [1, 65535]"


def test_codes_take_the_zero_point_before_the_clamp():
    from agentsparse.bridge.system.emulator import round_codes

    v = np.array([[2.5, -3.0, 300.0], [0.5, 1.5, -9.0]])
    c = round_codes(v, "half_even", lo=0, hi=255, z=np.array([3, 4]))
    assert c.tolist() == [[5, 0, 255], [4, 6, 0]]
    assert round_codes(np.array([2.5]), "half_even", 127).tolist() == [2]


# .. forced tokens and the head's probes .......................................................


def _forced(k1, m):
    return [int(t) for t in np.random.default_rng(3).integers(0, k1.V, STEPS)]


def test_a_forced_token_run_is_judged_against_what_was_fed(k1, m, state, tmp_path):
    o = check.check_run(m, _run(k1, m, state, tmp_path, forced=_forced(k1, m),
                                rule_vectors=True))
    assert o.ok and o.exit == exits.GAPS, o.lines
    n = o.doc["metrics"]["forced_steps"]
    assert n > STEPS // 2 and o.verdict == f"PASS, FORCED TOKENS ({n} of {STEPS} steps)"
    assert o.doc["divergence"] is None
    assert any("not compared (a forced-token run" in x for x in o.lines)
    rec = record.build(None, o.doc, name="tinyasym")
    assert rec["note"].startswith(f"FORCED TOKENS: {n} of {STEPS} steps")
    soft = {v: d for v, d, _ in record.soft_verdicts(rec)}
    assert soft[V.FORCED] == f"{n} of {STEPS} steps forced"
    assert rec["metrics"]["forced_steps"]["value"] == n


def test_without_the_token_fed_probe_a_forced_run_fails_its_inputs(k1, m, state, tmp_path):
    run = _run(k1, m, state, tmp_path, forced=_forced(k1, m), head_probes=False)
    o = check.check_run(m, run, controls="none")
    assert not o.ok and any("step input(s) differ" in f for f in o.doc["failures"])


def test_a_head_code_off_by_one_fails_the_token(k1, m, state, tmp_path):
    o = check.check_run(m, _run(k1, m, state, tmp_path, head_off=9), controls="none")
    st = {x["step"]: x for x in o.doc["steps"]}
    assert st[9]["token"] == "fail" and st[9]["why"].startswith("head codes: ")
    assert all(x["token"] == "equal" for s, x in st.items() if s != 9)


def test_a_top2_logit_dumped_off_fails_the_token(k1, m, state, tmp_path):
    o = check.check_run(m, _run(k1, m, state, tmp_path, top2_off=11), controls="none")
    st = {x["step"]: x for x in o.doc["steps"]}
    assert st[11]["token"] == "fail" and "top-2 logits differ" in st[11]["why"]
    assert st[10]["top2"] == "equal"


# .. the workload ..............................................................................


def test_the_record_takes_its_workload_from_run_json(k1, m, state, tmp_path):
    o = check.check_run(m, _run(k1, m, state, tmp_path, steps=4, workload="prompt 7"),
                        controls="none")
    assert record.build(None, o.doc, name="tinyasym")["workload"] == "prompt 7"
    o = check.check_run(m, _run(k1, m, state, tmp_path / "x", steps=4), controls="none")
    assert record.build(None, o.doc, name="tinyasym")["workload"] == "run"


# .. the manifest's new declarations ...........................................................


def _variant(tmp_path, old, new):
    d = tmp_path / "v"
    shutil.copytree(FIX, d, ignore=shutil.ignore_patterns("__pycache__"))
    p = d / "system.toml"
    text = p.read_text()
    assert old in text, old
    p.write_text(text.replace(old, new, 1))
    return p


@pytest.mark.parametrize("old,new,why", [
    ('zero_point = "attn_in_z"', 'zero_point = "nope_z"', "zero_point names no probe"),
    ('qmin = 1, qmax = 65535', 'qmin = 70000, qmax = 65535', "qmin must be an integer below"),
    ('name = "sv_new"\nindex = ["step", "layer"]\ndtype = "uint16"\nshape = []\n'
     'class = "quantiser"\nquantiser = "sv_quant"',
     'name = "sv_new"\nindex = ["step", "layer"]\ndtype = "uint16"\nshape = []\n'
     'class = "quantiser"\nquantiser = "v_quant"', "two history probes name the same"),
    ('region = "k_port"\nrange', 'region = "dump"\nrange', "exactly one history probe"),
    ('role = "token_fed"', 'role = "token_given"', "role 'token_given'"),
    ('name = "head_z"\nindex = ["step"]\ndtype = "int16"\nshape = []\nclass = "exact"',
     'name = "head_z"\nindex = ["step"]\ndtype = "int16"\nshape = []\nclass = "fp-basic"',
     "is an exact integer probe"),
])
def test_the_new_declarations_are_validated(tmp_path, old, new, why):
    with pytest.raises(mf.ManifestError) as exc:
        mf.load(_variant(tmp_path, old, new))
    assert any(why in p for p in exc.value.problems), exc.value.problems


def test_a_quantiser_without_qmin_keeps_its_format_1_meaning():
    q = mf.Quantiser("q", "half_even", 127, 0.01, "exact", zero_point=3)
    assert (q.lo, q.hi) == (-124, 130)
    q = mf.Quantiser("q", "half_even", 255, 0.01, "exact", qmin=0, zero_point_probe="z")
    assert (q.lo, q.hi) == (0, 255)


def test_the_emulator_must_pass_a_per_vector_zero_point(m):
    from agentsparse.bridge.system.emulator import Emulator

    e = Emulator(m)
    with pytest.raises(BridgeError, match="pass zero_point="):
        e.codes("attn_in_quant", np.zeros(4))
    with pytest.raises(BridgeError, match="declared static"):
        e.codes("k_quant", np.zeros(4), zero_point=3)


def test_the_prompt_state_carries_one_history_key_per_history(state):
    assert {"history.k_new", "history.v_new", "history.sv_new"} <= set(state)
    with pytest.raises(BridgeError, match="history"):
        rundir.write_prompt_state(Path("/nonexistent/x.npz"), {"token": 1, "position": 2})


def test_a_broken_run_json_entry_is_refused(k1, m, state, tmp_path):
    run = _run(k1, m, state, tmp_path, steps=2, rule_vectors=True)
    doc = json.loads((run / "run.json").read_text())
    f = run / doc["rule_vectors"]["k_quant"]["file"]
    f.write_bytes(b"x")
    with pytest.raises(BridgeError, match="sha256 differs"):
        check.check_run(m, run, controls="none")


def test_a_token_fed_that_is_not_the_previous_output_fails_unless_declared(k1, m, state,
                                                                          tmp_path):
    """A feedback-path defect (its own output + 1 fed after step 30, token_fed dumped
    truthfully) is not a forced-token run: forced tokens are declared in run.json."""
    o = check.check_run(m, _run(k1, m, state, tmp_path / "a", feed_plus_one=30),
                        controls="none")
    assert not o.ok and o.exit == exits.FAILED and "FORCED" not in o.verdict
    assert any(f.startswith("token fed at step 31 is not the token produced at step 30 and "
                            "the run does not declare forced tokens") for f in o.doc["failures"])
    run = _run(k1, m, state, tmp_path / "b", forced=_forced(k1, m), declare_forced=False)
    o = check.check_run(m, run, controls="none")
    assert not o.ok and o.doc["metrics"]["forced_steps"] == 0
    assert json.loads((run / "run.json").read_text()).get("forced_tokens") is None


# .. the head's own checks, one test each ......................................................


def test_a_token_that_is_not_its_own_top1_id_fails(k1, m, state, tmp_path):
    """The top-2 dumped in swapped order (ids and values consistent): only the top-1 check
    sees it."""
    o = check.check_run(m, _run(k1, m, state, tmp_path, top2_swap=12), controls="none")
    st = {x["step"]: x for x in o.doc["steps"]}
    assert st[12]["token"] == "fail" and "is not its own top-1 id" in st[12]["why"]
    assert all(x["token"] == "equal" for s, x in st.items() if s != 12)


def test_duplicate_top2_ids_fail(k1, m, state, tmp_path):
    o = check.check_run(m, _run(k1, m, state, tmp_path, top2_dup=13), controls="none")
    st = {x["step"]: x for x in o.doc["steps"]}
    assert st[13]["token"] == "fail" and "repeat an id" in st[13]["why"], st[13]
    assert o.verdict == "FAIL"


def test_a_head_zero_point_dumped_off_fails_the_token(k1, m, state, tmp_path):
    o = check.check_run(m, _run(k1, m, state, tmp_path, head_z_off=14), controls="none")
    st = {x["step"]: x for x in o.doc["steps"]}
    assert st[14]["token"] == "fail"
    assert st[14]["why"].startswith("zero point of head_in_quant differs (kernel ")
    assert all(x["token"] == "equal" for s, x in st.items() if s != 14)


def test_a_rule_vector_differing_only_in_its_last_code_fails(k1, m, state, tmp_path):
    import json

    import numpy as np

    run = _run(k1, m, state, tmp_path, rule_vectors=True)
    doc = json.loads((run / "run.json").read_text())
    ent = doc["rule_vectors"]["o_in_quant"]
    f = run / ent["file"]
    with np.load(f) as z:
        v, c = z["v"], z["codes"].copy()
    c.reshape(-1)[-1] += 1 if c.reshape(-1)[-1] < 255 else -1
    np.savez(f, v=v, codes=c)
    ent["sha256"] = check.rundir.sha256_file(f)
    (run / "run.json").write_text(json.dumps(doc))
    o = check.check_run(m, run, controls="none")
    assert o.verdict == "FAIL"
    assert any(" 1 of " in x and "rule vector differ" in x for x in o.lines), o.lines


def test_a_clamp_bound_the_data_never_reach_is_named(k1, m, state, tmp_path):
    """A wrong upper clamp at 254 would pass here (attention codes reach 187): the check
    says which bounds its data did not reach, as a line (the verdict is unchanged)."""
    o = check.check_run(m, _run(k1, m, state, tmp_path), controls="none")
    line = next(x for x in o.lines if x.startswith("  clamp: "))
    assert "attn_in_quant: upper bound not reached (largest code seen 187 of 255)" in line
    assert "sv_quant: lower bound not reached (smallest code seen 98 of 1)" in line
    assert "o_in_quant" not in line and o.verdict.startswith("PASS")
    cl = {(x["quantiser"], x["bound"]): x for x in o.doc["clamp"]}
    assert cl[("o_in_quant", "upper")]["reached"] and not cl[("attn_in_quant", "upper")][
        "reached"]
