"""The system check on tinydec (docs/system-check.md): K1, the kernel stand-in, against K0,
the emulator. A clean run passes with genuine ties recognised by tap and by search and
within budget; every default control is caught with its block named; planted defects in
K1 fail at the right step and layer (a lane swap, an inflated upstream error on tie rate,
a 2-code difference as a defect, a wrong token fed back, a guarded byte); a logit tie
explains a free-running divergence; two runs compare byte for byte; nothing judged is no
verdict; outputs never go inside the package checkout.

NumPy only (the ci tier). No float is pinned to its last bit: the assertions are on
verdicts, locations and counts with wide margins."""

from __future__ import annotations

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from agentsparse import exits, results
from agentsparse.bridge.errors import BridgeError
from agentsparse.bridge.system import check, freerun, guard, record, rundir, teacher, ties
from agentsparse.bridge.system import manifest as mf
from agentsparse.bridge.system import verdicts as V

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures" / "system" / "tinydec"
STEPS = 512          # long enough for genuine ties (about 14 on the workstation)
SHORT = 64


def _k1():
    name = "_tinydec_k1_fixture"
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


@pytest.fixture(scope="module")
def runs(tmp_path_factory, k1, m, state):
    d = tmp_path_factory.mktemp("sysruns")
    k1.kernel(m).run(state, STEPS, d / "l2", taps=True)
    k1.kernel(m).run(state, STEPS, d / "l1", taps=False)
    return d


@pytest.fixture(scope="module")
def clean_l2(m, runs):
    return check.check_run(m, runs / "l2")


@pytest.fixture(scope="module")
def clean_l1(m, runs):
    return check.check_run(m, runs / "l1")


def _run(k1, m, state, tmp_path, steps=SHORT, taps=True, **defects):
    out = tmp_path / "run"
    k1.kernel(m, defects=k1.Defects(**defects)).run(state, steps, out, taps=taps)
    return out


def _fails(doc):
    return [b for b in doc["blocks"] if b["verdict"] == "fail"]


# .. the clean run .............................................................................


def test_k1_against_k0_passes_with_ties_recognised_by_tap(clean_l2, m):
    o, d = clean_l2, clean_l2.doc
    assert o.verdict == "PASS" and o.ok and o.exit == exits.OK, o.lines
    mt = d["metrics"]
    assert mt["blocks_failed"] == 0 and mt["blocks_checked"] == 2 * STEPS
    assert mt["blocks_clean"] > 0 and mt["blocks_tie"] > 0
    assert mt["ties"] >= 3 and mt["ties"] == mt["ties_tap"]
    assert len({t["quantiser"] for t in d["ties"]}) >= 2
    for t in d["ties"]:  # each a code off by one within the tie limit of k + 1/2
        q = m.quantisers[t["quantiser"]]
        lim = ties.tie_limit(q, m.tolerance)
        assert lim < q.eps_code  # the declared upstream error, not eps_code, sets it
        assert abs(t["card"] - t["emulator"]) == 1 and t["margin"] <= lim
        assert abs(abs(t["value"] - np.floor(t["value"]) - 0.5) - t["margin"]) < 1e-12
    assert all(b["ok"] for b in d["tie_budget"]) and d["tie_budget"]
    assert any("x the expected" in line for line in o.lines)  # the budget's factor shown
    assert mt["argmax_equal"] + mt["logit_ties"] == STEPS and mt["guard_bytes_changed"] == 0
    assert mt["block_err_max"] <= m.tolerance.block_rel


def test_without_taps_the_ties_are_found_by_search(clean_l1, clean_l2):
    o, d = clean_l1, clean_l1.doc
    assert o.ok and o.verdict == "PASS WITH GAPS" and o.exit == exits.GAPS, o.lines
    assert any("no probe o_in_codes" in g for g in d["gaps"])
    # asp next reads it back from the record (review of 2026-11-27: it was not listed)
    soft = record.soft_verdicts(record.build(None, d, name="tinydec"))
    assert [v for v, _, _ in soft] == [V.GAPS] and "no probe o_in_codes" in soft[0][1]
    assert d["metrics"]["blocks_failed"] == 0
    search = [t for t in d["ties"] if t["method"] == "search"]
    assert len(search) >= 1
    for t in search:  # each flip reduced the block error
        assert t["err_after"] < t["err_before"]
    assert d["searched"] and "kv_quant" not in d["searched"]  # the K/V append is observed
    # the same blocks need an explanation either way
    tie_blocks = {(b["step"], b["layer"]) for b in d["blocks"] if b["verdict"] == "tie"}
    tap_blocks = {(b["step"], b["layer"]) for b in clean_l2.doc["blocks"]
                  if b["verdict"] == "tie"}
    assert len(tie_blocks & tap_blocks) >= len(tap_blocks) // 2


def test_each_default_control_is_caught_with_its_block_named(clean_l2, m):
    ctl = {c["control"]: c for c in clean_l2.doc["controls"]}
    assert set(ctl) == set(m.controls)
    for c in ctl.values():
        assert c["status"] == "caught", c
        at = c["caught_at"]
        assert at["step"] == 0 and at["probe"], c
    assert ctl["swap_rows:layer=1,op=q_proj,rows=0,1"]["caught_at"]["layer"] == 1
    # each control run stopped at its first new failure (block 0 held, block 1 failed)
    assert ctl["swap_rows:layer=1,op=q_proj,rows=0,1"]["blocks_judged"] == 2
    assert ctl["drop_append:layer=0"]["blocks_judged"] == 1
    assert ctl["drop_append:layer=0"]["caught_at"]["layer"] == 0
    s = clean_l2.doc["separation"]
    assert s["clean_max"] <= s["rule"] <= s["weakest_control"] and not s["flag"]
    assert clean_l2.doc["metrics"]["controls_caught"] == len(m.controls)
    # the record's weakest_control_err stays relative whatever the probe's class
    mt = clean_l2.doc["metrics"]
    rel = min(c["error"] for c in ctl.values() if c["error"] is not None)
    assert mt["weakest_control_err"] == rel
    assert mt["weakest_control_ulp"] == min(c["error_ulp"] for c in ctl.values()
                                            if c["error_ulp"] is not None)


def test_an_fp_basic_separation_keeps_the_relative_metric():
    from types import SimpleNamespace

    from agentsparse.bridge.system import controls

    c = controls.Control("x", "caught", None, 1.15e-7, error_ulp=256)
    s = controls.separation(SimpleNamespace(blocks=[]), [c], "fp-basic",
                            tol=SimpleNamespace(ulp=4))
    assert s["unit"] == "ulp" and s["weakest_control"] == 256.0
    assert s["weakest_control_rel"] == 1.15e-7 and s["weakest_control_ulp"] == 256.0


def test_a_rounding_rule_the_data_never_exercises_is_a_blind_spot(m, runs):
    """round_rule changes a code only at an exact k + 1/2, which tinydec's float data
    never hold: the control is run, not caught, and the pass says so."""
    o = check.check_run(m, runs / "l2", controls="all")
    ctl = {c["control"].split(":")[0]: c for c in o.doc["controls"]}
    assert ctl["round_rule"]["status"] == "not caught"
    assert ctl["swap_rows"]["status"] == "caught"
    assert o.ok and o.exit == exits.GAPS
    assert o.verdict.startswith("PASS, SENSITIVITY NOT SHOWN for: ")
    assert ctl["round_rule"]["control"] in o.verdict
    assert "exact k + 1/2" in ctl["round_rule"]["reason"]
    rec = record.build(None, o.doc, name="tinydec")
    assert rec["ok"] and rec["note"].startswith("SENSITIVITY NOT SHOWN:")
    soft = {v: d for v, d, _ in record.soft_verdicts(rec)}  # what asp next lists
    assert V.SENSITIVITY in soft and ctl["round_rule"]["control"] in soft[V.SENSITIVITY]


def test_no_control_run_is_not_a_plain_pass(m, runs):
    o = check.check_run(m, runs / "l2", controls="none")
    assert o.ok and o.exit == exits.GAPS
    assert o.verdict == "PASS, SENSITIVITY NOT SHOWN for: no control was run"
    soft = record.soft_verdicts(record.build(None, o.doc, name="tinydec"))
    assert [(v, d) for v, d, _ in soft][:1] == [(V.SENSITIVITY, "no control was run")]


def test_a_subset_of_steps_is_not_a_full_pass(m, runs, clean_l2):
    o = check.check_run(m, runs / "l2", steps="0-3")
    assert o.ok and o.exit == exits.GAPS
    assert o.verdict == f"PASS ON A SUBSET (5 of {STEPS} steps)"  # 0-3 and the divergence
    mt = o.doc["metrics"]
    assert mt["subset"] and mt["steps_total"] == STEPS and mt["steps_checked"] == 5
    # the divergence is at a later step: with the steps before it unchecked, not judged
    dv = o.doc["divergence"]
    assert dv["step"] == clean_l2.doc["divergence"]["step"] > 4
    assert not dv["explained"] and not dv["judged"] and dv["why"].startswith("NOT JUDGED")
    assert clean_l2.doc["divergence"]["explained"]
    o = check.check_run(m, runs / "l2", steps="0-3", controls="none")
    assert o.verdict.startswith("PASS ON A SUBSET (") and "SENSITIVITY NOT SHOWN" in o.verdict
    o = check.check_run(m, runs / "l2", steps="first:8")
    assert o.doc["metrics"]["subset"] and o.exit == exits.GAPS
    assert check.subset_text([0, 1, 2, 3], 10) == "steps 0-3 of 10"
    rec = record.build(None, o.doc, name="tinydec")
    assert rec["ok"] and rec["note"].startswith("SUBSET:")
    soft = {v: d for v, d, _ in record.soft_verdicts(rec)}
    assert soft[V.SUBSET] == f"{o.doc['metrics']['steps_checked']} of {STEPS} steps checked"
    assert rec["metrics"]["steps_total"]["value"] == STEPS


# .. planted defects ...........................................................................


@pytest.mark.parametrize("op,probe", [("q_proj", "block_in"), ("k_proj", "kv_new")])
def test_a_planted_lane_swap_fails_its_block_at_the_right_step_and_layer(
        k1, m, state, tmp_path, op, probe):
    run = _run(k1, m, state, tmp_path, taps=False,
               swap=f"swap_rows:op={op},rows=3,4,layer=1", swap_from=5)
    o = check.check_run(m, run, controls="none")
    assert not o.ok and o.exit == exits.FAILED and o.verdict == "FAIL"
    bad = _fails(o.doc)
    assert (bad[0]["step"], bad[0]["layer"]) == (5, 1)
    assert bad[0]["failed"] == probe
    if op == "q_proj":  # the tie search must not explain a lane swap away
        assert "above the rule" in bad[0]["why"]
        assert bad[0]["err_before_ties"] > 100 * m.tolerance.block_rel
    assert all(b["verdict"] != "fail" for b in o.doc["blocks"] if b["step"] < 5)


def test_an_inflated_upstream_error_fails_on_tie_rate(k1, m, state, tmp_path):
    """Symmetric noise of 1e-3 code on mlp_in's value: every flip lies within the tie
    limit and the ties fall on both sides, so only their number shows it."""
    run = _run(k1, m, state, tmp_path, steps=256, noise=("mlp_in_quant", 1e-3))
    o = check.check_run(m, run, controls="none")
    assert not o.ok and o.exit == exits.FAILED
    bud = {b["quantiser"]: b for b in o.doc["tie_budget"]}
    b = bud["mlp_in_quant"]
    assert not b["within"] and b["observed"] > b["bound"] > 0 and not b["one_sided"]
    assert any(f.startswith("tie rate at mlp_in_quant") for f in o.doc["failures"])
    assert o.doc["defects"] == []
    assert all(x["ok"] for q, x in bud.items() if q != "mlp_in_quant")


def test_an_op_through_float16_fails(k1, m, state, tmp_path):
    run = _run(k1, m, state, tmp_path, steps=128, f16_quant="mlp_in_quant")
    o = check.check_run(m, run, controls="none")
    assert not o.ok and any("mlp_in_quant" in f for f in o.doc["failures"])


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_a_quantiser_rounding_v_plus_0_004_fails_on_every_prompt(k1, m, tmp_path, seed):
    st = k1.prompt_state(m, seed=seed)
    run = _run(k1, m, st, tmp_path, steps=256, bias=("down_in_quant", 0.004))
    o = check.check_run(m, run)
    assert not o.ok and o.exit == exits.FAILED and o.verdict == "FAIL"
    b = {x["quantiser"]: x for x in o.doc["tie_budget"]}["down_in_quant"]
    assert not b["within"] and b["one_sided"] and b["down"] == 0
    assert any(f.startswith("ties are one-sided at down_in_quant: ") and " up, 0 down" in f
               for f in o.doc["failures"])
    assert any("above the tie limit" in d["why"] for d in o.doc["defects"])


@pytest.mark.parametrize("q", ["kv_quant", "mlp_in_quant"])
def test_a_bias_within_the_tie_limit_fails_on_rate_and_direction(k1, m, tmp_path, q):
    """5e-4 code: below the tie limit, so no single code is a defect; the smallest bias
    every prompt caught at these quantisers in 256 steps (docs/system-check.md)."""
    for seed in (1, 2):
        st = k1.prompt_state(m, seed=seed)
        run = _run(k1, m, st, tmp_path / str(seed), steps=256, bias=(q, 5e-4))
        o = check.check_run(m, run, controls="none")
        b = {x["quantiser"]: x for x in o.doc["tie_budget"]}[q]
        assert not o.ok and o.doc["defects"] == []
        assert not b["within"] or b["one_sided"]
        assert b["up"] > 0 and b["down"] == 0


@pytest.mark.parametrize("q", ["kv_quant", "down_in_quant"])
@pytest.mark.parametrize("taps", [True, False], ids=["taps", "search"])
def test_a_code_flipped_at_margin_0_03_every_other_step_fails(k1, m, state, tmp_path, q,
                                                               taps):
    run = _run(k1, m, state, tmp_path, steps=32, taps=taps, flip_mid=(q, 2, 0.03))
    o = check.check_run(m, run, controls="none")
    assert not o.ok and o.exit == exits.FAILED
    bad = _fails(o.doc)
    assert bad and bad[0]["step"] == 0
    assert len({b["step"] for b in bad}) >= 16 - 1  # every flipped step fails
    if q == "kv_quant" or taps:  # observed: a defect, too far from the boundary
        assert any("above the tie limit" in d["why"] for d in o.doc["defects"])
    else:  # searched: not a candidate, the block stays outside its rule
        assert "above the rule" in bad[0]["why"]


def test_a_two_code_difference_is_a_defect_not_a_tie(k1, m, state, tmp_path):
    run = _run(k1, m, state, tmp_path, plus2=(9, 0, "kv_quant", 5))
    o = check.check_run(m, run, controls="none")
    assert not o.ok
    d = o.doc["defects"][0]
    assert (d["step"], d["layer"], d["probe"], d["index"]) == (9, 0, "kv_new", 5)
    assert d["card"] - d["emulator"] == 2 and "differs by 2" in d["why"]
    assert (_fails(o.doc)[0]["step"], _fails(o.doc)[0]["layer"]) == (9, 0)


def test_a_wrong_token_fed_back_fails_and_its_divergence_is_unexplained(
        k1, m, state, tmp_path):
    run = _run(k1, m, state, tmp_path, wrong_feed_at=20)
    o = check.check_run(m, run, controls="none")
    assert not o.ok
    st = {s["step"]: s for s in o.doc["steps"]}
    assert st[21]["input"] == "differs" and st[20]["input"] == "equal"
    dv = o.doc["divergence"]
    assert dv is not None and dv["step"] >= 21 and not dv["explained"]
    assert any("unexplained" in f for f in o.doc["failures"])


def test_a_changed_guarded_byte_fails(k1, m, state, tmp_path):
    run = _run(k1, m, state, tmp_path, steps=8, corrupt_prompt=True)
    o = check.check_run(m, run, controls="none")
    assert not o.ok and o.doc["guards"] == {"kv_cache": 1}
    assert any("kv_cache: 1 byte(s) changed" in f for f in o.doc["failures"])


def _manifest_variant(tmp_path, old, new):
    d = tmp_path / "variant"
    shutil.copytree(FIX, d, ignore=shutil.ignore_patterns("__pycache__"))
    p = d / "system.toml"
    text = p.read_text()
    assert old in text
    p.write_text(text.replace(old, new, 1))
    return mf.load(p)


def test_a_divergence_at_a_logit_tie_is_explained(k1, m, tmp_path):
    """Head rows a and b made equal: their logits are equal at every step; K0 takes the
    lower index, K1 the later one, so the texts part where a tops the logits. Such a head
    has exact logit ties by design, which its manifest declares (head_tie_rate)."""
    free = k1.emulator(m)
    st0 = k1.prompt_state(m)
    from agentsparse.bridge.system import freerun

    toks, _ = freerun.decode(m, free, st0, 8)
    a = int(toks[3])
    b = next(t for t in range(a + 1, k1.V) if t not in set(toks.tolist()))
    tm = _manifest_variant(tmp_path, "head_tie_rate = 1e-4", "head_tie_rate = 0.5")
    emu = k1.emulator(tm, tie_rows=(a, b))
    state = k1.prompt_state(tm, tie_rows=(a, b))
    run = tmp_path / "tie"
    k1.kernel(tm, tie_rows=(a, b), defects=k1.Defects(argmax_last=True)).run(state, 16, run)
    o = check.check_run(tm, run, emulator=emu, controls="none")
    dv = o.doc["divergence"]
    first = int(np.flatnonzero(toks == a)[0])
    assert dv["step"] == first and dv["card"] == b and dv["emulator"] == a
    assert dv["explained"] and dv["margin_card_state"] == 0.0
    assert o.doc["metrics"]["logit_ties"] >= 1 and o.ok, o.lines
    # the same run against tinydec's own declaration: exact ties are not expected there
    run2 = tmp_path / "tie2"
    k1.kernel(m, tie_rows=(a, b), defects=k1.Defects(argmax_last=True)).run(state, 16, run2)
    o = check.check_run(m, run2, emulator=k1.emulator(m, tie_rows=(a, b)), controls="none")
    assert o.doc["metrics"]["logit_ties"] > o.doc["logit_budget"]["bound"]
    assert not o.ok and any(f.startswith("logit ties: ") for f in o.doc["failures"])


# .. two runs byte for byte ....................................................................


def test_two_runs_compare_byte_for_byte(k1, m, state, tmp_path):
    a = tmp_path / "a"
    b = tmp_path / "b"
    c = tmp_path / "c"
    k1.kernel(m).run(state, 16, a)
    k1.kernel(m).run(state, 16, b)
    k1.kernel(m, defects=k1.Defects(plus2=(9, 1, "kv_quant", 7))).run(state, 16, c)
    same = check.check_pair(m, a, b)
    assert same.ok and same.exit == exits.OK and same.doc["pair"]["bit_exact"]
    assert same.doc["metrics"]["probes_equal"] == same.doc["metrics"]["probes_compared"]
    other = check.check_pair(m, a, c)
    assert not other.ok and other.exit == exits.FAILED
    first = {d["probe"]: d for d in other.doc["pair"]["differences"]}
    assert first["kv_new"]["index"][:2] == [9, 1]
    rec = record.build(None, other.doc, name="tinydec")
    assert rec["tools"]["rung"] == "4b" and rec["ok"] is False


# .. nothing judged, refusals ..................................................................


def test_nothing_judged_is_no_verdict_and_not_ok(k1, m, state, tmp_path):
    ps = tmp_path / "ps.npz"
    rundir.write_prompt_state(ps, state)
    probes = {"block_in": np.zeros((0, 3, 64), np.float32),
              "kv_new": np.zeros((0, 2, 2, 2, 16), np.int8),
              "token": np.zeros(0, np.int32)}
    rundir.write(tmp_path / "empty", m, executor="emulator", steps=0, probes=probes,
                 prompt_state=ps)
    o = check.check_run(m, tmp_path / "empty", controls="none")
    assert o.verdict == "NO VERDICT" and not o.ok and o.exit == exits.FAILED
    assert o.doc["metrics"]["judgments"] == 0
    rec = record.build(None, o.doc, name="tinydec")
    assert rec["ok"] is False and rec["note"].startswith("NOTHING JUDGED")


def test_a_run_that_did_not_complete_is_refused(k1, m, state, tmp_path):
    run = _run(k1, m, state, tmp_path, steps=2)
    doc = json.loads((run / "run.json").read_text())
    doc.update(status="not_started", error="the runner's Python has no NumPy")
    (run / "run.json").write_text(json.dumps(doc))
    with pytest.raises(BridgeError, match="not_started"):
        check.check_run(m, run)


def test_the_output_guard_refuses_a_path_inside_the_package_checkout(tmp_path):
    with pytest.raises(BridgeError, match="agentsparse framework"):
        guard.refuse_tool_checkout(ROOT / "build" / "system" / "x")
    with pytest.raises(BridgeError):
        guard.refuse_tool_checkout(FIX / "out")
    assert guard.refuse_tool_checkout(tmp_path / "out") == tmp_path / "out"
    inj = tmp_path / "any-name"
    (inj / "torch_model_injector").mkdir(parents=True)
    (inj / "torch_model_injector" / "__init__.py").write_text("")
    (inj / "pyproject.toml").write_text("")
    with pytest.raises(BridgeError, match="injector"):
        guard.refuse_tool_checkout(inj / "deep" / "out")
    tpl = tmp_path / "tpl"
    tpl.mkdir()
    (tpl / "template.toml").write_text("")
    with pytest.raises(BridgeError, match="template"):
        guard.refuse_tool_checkout(tpl / "out")


# .. the command, its record and the dossier ...................................................


def _study(tmp_path: Path) -> Path:
    root = tmp_path / "tinystudy"
    shutil.copytree(FIX, root, ignore=shutil.ignore_patterns("__pycache__"))
    (root / "study.toml").write_text('[study]\nname = "tinystudy"\ntop = "tinydec"\n')
    return root


def test_the_command_writes_the_document_and_a_record_the_dossier_lists_apart(
        k1, state, tmp_path, capsys, monkeypatch):
    from agentsparse.cli import main
    from agentsparse.dossier import report
    from agentsparse.dossier.doc import markdown

    root = _study(tmp_path)
    monkeypatch.chdir(tmp_path)  # asp -C changes the directory: restored after the test
    monkeypatch.setenv("ASP_BUILD_DIR", str(tmp_path / "builds"))
    sm = mf.load(root / "system.toml")
    run = tmp_path / "runs" / "r1"
    k1.kernel(sm).run(state, 24, run)
    code = main(["-C", str(root), "bridge", "system", "check", str(run), "--steps", "0-11"])
    out = capsys.readouterr().out
    assert code == exits.GAPS, out
    assert "VERDICT: PASS ON A SUBSET (steps 0-11 of 24)" in out and "record " in out
    docs = list((tmp_path / "builds").rglob("check.json"))
    assert len(docs) == 1 and (docs[0].parent / "check.md").is_file()
    doc = json.loads(docs[0].read_text())
    assert doc["rerun"].startswith("asp bridge system check ") and "--steps 0-11" in doc["rerun"]
    rows = results.load(root)
    assert len(rows) == 1 and record.is_system_check(rows[0])
    rec = rows[0]
    assert rec["tier"] == "model" and rec["estimated"] and rec["link"] == "function"
    assert rec["tools"]["manifest_sha256"] == sm.sha256 and rec["tools"]["rung"] == "3"
    assert rec["metrics"]["steps_checked"]["value"] == 12
    b = report.Builder(root, lint=False)
    assert [r["id"] for r in b.system_checks] == [rec["id"]]
    assert rec["id"] not in {r["id"] for r in b.ok}
    text = markdown(b.build())
    assert "## System checks" in text and rec["id"][-6:] in text
    row = next(x for x in text.splitlines() if rec["id"][-6:] in x and "subset" in x)
    assert "12 of 24" in row
    # an --out inside the package checkout is refused before anything runs
    code = main(["-C", str(root), "bridge", "system", "check", str(run), "--out",
                 str(ROOT / "build" / "sys")])
    assert code == exits.USAGE and not (ROOT / "build" / "sys").exists()


def test_audit_describe_runs_nothing_and_the_audit_itself_is_not_built(
        capsys, monkeypatch):
    from agentsparse.cli import main

    monkeypatch.chdir(FIX)
    assert main(["bridge", "system", "audit", "--describe"]) == exits.OK
    out = capsys.readouterr().out
    assert "system tinydec (format 1)" in out and "controls (default): swap_rows" in out
    assert main(["bridge", "system", "audit"]) == exits.USAGE
    assert "not built" in capsys.readouterr().err


def test_a_card_record_names_what_ran_or_says_it_is_unverified(clean_l2):
    doc = json.loads(json.dumps(clean_l2.doc))
    doc["inputs"]["run"]["executor"] = "card"
    rec = record.build(None, doc, name="tinydec")
    assert rec["tier"] == "fpga" and rec["tools"]["identity_unverified"]
    assert rec["note"].startswith("IDENTITY UNVERIFIED")
    doc["inputs"]["run"]["identity"] = {"xclbin_sha256": "ab" * 32, "backend": "card"}
    rec = record.build(None, doc, name="tinydec")
    assert rec["tools"]["xclbin_sha256"] == "ab" * 32 and rec["tools"]["identity_read"] == "run"


def test_a_record_stamped_ok_against_its_own_metrics_is_flagged(clean_l2):
    from agentsparse.results.conventions import kind_problems

    rec = record.build(None, clean_l2.doc, name="tinydec")
    assert kind_problems(rec) == []
    bad = json.loads(json.dumps(rec))
    bad["metrics"]["blocks_failed"] = {"value": 2, "unit": "count"}
    assert any(misread and "blocks_failed" in text for misread, text in kind_problems(bad))


# .. the control and divergence rules, on runs that already fail .................................


def test_a_control_is_not_caught_by_a_block_that_failed_in_the_clean_run(
        k1, m, state, tmp_path):
    run = _run(k1, m, state, tmp_path, steps=16, plus2=(2, 0, "kv_quant", 5))
    o = check.check_run(m, run, controls="none")
    assert [(b["step"], b["layer"]) for b in _fails(o.doc)] == [(2, 0)]
    drv = teacher.Driver(m, k1.emulator(m), rundir.open_run(run))
    steps = list(range(16))
    clean = drv.check(steps)
    from agentsparse.bridge.system import controls

    c = controls.run(drv, steps, "round_rule:attn_in_quant=half_away", clean)
    assert c.status == "not caught", c       # block (2, 0) failed before the fault too
    c = controls.run(drv, steps, "shift_pos:delta=1", clean)
    assert c.status == "caught" and (c.where["step"], c.where["layer"]) == (0, 0)


def test_a_fault_that_changes_nothing_is_not_applied(m, runs):
    """The embedding runs without faults: an f64 fault on it never applies."""
    from agentsparse.bridge.system import controls

    drv = teacher.Driver(m, _k1().emulator(m), rundir.open_run(runs / "l2"))
    c = controls.run(drv, [0, 1], "f64:op=embed", drv.check([0, 1]))
    assert c.status == "not applied" and "changed nothing" in c.reason


def test_max_tie_flips_holds_for_observed_ties(k1, m, state, tmp_path):
    """Two genuine-shaped ties in one block against max_tie_flips 1 (a manifest whose
    kv_quant allows wide ties, so only the count can fail the block)."""
    d = tmp_path / "wide"
    shutil.copytree(FIX, d, ignore=shutil.ignore_patterns("__pycache__"))
    p = d / "system.toml"
    text = p.read_text()
    old = ('name = "kv_quant"\nrule = {rounding = "half_even", qmax = 127}\neps_code = 1e-2\n'
           'delta_code = 1.2e-3\ntie_rate = 1e-4\n')
    assert old in text
    text = text.replace(old, 'name = "kv_quant"\nrule = {rounding = "half_even", qmax = 127}\n'
                        'eps_code = 0.4\ndelta_code = 0.4\ntie_rate = 0.5\n')
    p.write_text(text.replace("max_tie_flips = 4", "max_tie_flips = 1"))
    wm = mf.load(p)
    run = tmp_path / "run"
    k1.kernel(wm, defects=k1.Defects(flip_near=(3, 0, "kv_quant", 2))).run(state, 8, run)
    o = check.check_run(wm, run, controls="none")
    bad = _fails(o.doc)
    assert (bad[0]["step"], bad[0]["layer"]) == (3, 0)
    assert "more than max_tie_flips 1" in bad[0]["why"]


def test_a_divergence_after_a_failed_step_is_not_explained():
    blocks = [teacher.Block(2, 0, "fail", {"inf_rel": 1.0}, {"inf_rel": 1.0})]
    steps = [teacher.Step(s, "equal", "logit_tie" if s == 5 else "equal", 1, 1, 0.0)
             for s in range(8)]
    res = teacher.Result(list(range(8)), blocks, steps, {}, {})
    card, emu = np.array([1, 1, 1, 1, 1, 7, 1, 1]), np.ones(8, int)
    dv = freerun.divergence(card, emu, np.zeros(8), res, 0.04)
    assert dv.step == 5 and dv.judged and not dv.explained
    assert dv.why == "the teacher-forced check failed at step 2, before it"
    res.blocks = []
    dv = freerun.divergence(card, emu, np.zeros(8), res, 0.04)
    assert dv.explained
    res.steps = [x for x in steps if x.step != 3]
    dv = freerun.divergence(card, emu, np.zeros(8), res, 0.04)
    assert not dv.explained and not dv.judged and dv.why.startswith("NOT JUDGED")


def test_the_direction_test():
    def t(up):
        return ties.Tie(0, 0, "q", 0, 0.5, 0.0, 1 if up else 0, 0 if up else 1, "tap")

    assert ties.direction([t(True)] * 11)["one_sided"]
    assert not ties.direction([t(True)] * 9)["sign_tested"]      # below the minimum count
    d = ties.direction([t(True)] * 6 + [t(False)] * 6)
    assert d["sign_tested"] and not d["one_sided"] and d["sign_p"] == 1.0
    assert ties.sign_p(10, 0) == pytest.approx(2 / 1024)


# .. a broken run directory: one line, exit 2 .....................................


@pytest.mark.parametrize("damage", ["prompt", "probe", "pickled", "manifest"])
def test_a_broken_run_directory_is_one_line_and_exit_2(k1, m, state, tmp_path, capsys,
                                                       damage, monkeypatch):
    from agentsparse.cli import main

    monkeypatch.chdir(tmp_path)
    run = _run(k1, m, state, tmp_path, steps=2)
    doc = json.loads((run / "run.json").read_text())
    args = [str(FIX / "system.toml"), str(run), "--out", str(tmp_path / "o")]
    if damage == "prompt":
        (run / "prompt_state.npz").unlink()
    elif damage == "probe":
        (run / doc["probes"]["token"]["file"]).unlink()
    elif damage == "pickled":
        f = run / doc["probes"]["token"]["file"]
        np.save(f, np.array([{"a": 1}], dtype=object), allow_pickle=True)
        doc["probes"]["token"]["sha256"] = rundir.sha256_file(f)
        (run / "run.json").write_text(json.dumps(doc))
    else:
        args[0] = str(tmp_path / "nope.toml")
    code = main(["bridge", "system", "check", *args])
    err = capsys.readouterr().err.strip().splitlines()
    assert code == exits.USAGE and len(err) == 1 and err[0].startswith("asp bridge system: ")
    assert {"prompt": "prompt state", "probe": "token.npy", "pickled": "not a NumPy array",
            "manifest": "nope.toml does not exist"}[damage] in err[0]


# .. clean runs on several prompts .............................................................


def test_clean_runs_pass_on_eight_prompts_with_a_budget_near_what_they_show(k1, m, tmp_path):
    for seed in range(1, 9):
        st = k1.prompt_state(m, seed=seed)
        run = tmp_path / f"s{seed}"
        k1.kernel(m).run(st, STEPS, run)
        o = check.check_run(m, run)
        assert o.verdict == "PASS" and o.exit == exits.OK, (seed, o.lines)
        for b in o.doc["tie_budget"]:
            assert b["ok"] and b["bound"] <= 3 * b["expected"] + 6, (seed, b)


# .. the head, judged on the kernel's own state ..................................................


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_a_head_taking_the_runner_up_at_near_ties_fails(k1, m, tmp_path, seed):
    """On the kernel's own state the head's logits differ from the emulator's only by
    float error (head_tie): a runner-up taken at a top-2 margin of 0.04 is a wrong token,
    not a tie, whatever the free-running logit_tie."""
    st = k1.prompt_state(m, seed=seed)
    run = _run(k1, m, st, tmp_path, steps=256, runner_up_below=0.04)
    o = check.check_run(m, run, controls="none")
    assert not o.ok and o.exit == exits.FAILED
    assert o.doc["metrics"]["tokens_failed"] >= 5
    assert any("not the argmax of the kernel's own state" in f for f in o.doc["failures"])
    assert m.tolerance.head_tie < m.tolerance.logit_tie / 100


def test_logit_ties_have_a_budget_too(k1, m, state, tmp_path):
    """With head_tie declared as wide as the free-running logit_tie, the runner-up head's
    picks are read as logit ties: their number still fails the check."""
    wm = _manifest_variant(tmp_path, "head_tie = 2e-4", "head_tie = 4e-2")
    run = tmp_path / "r"
    k1.kernel(wm, defects=k1.Defects(runner_up_below=0.04)).run(state, 256, run)
    o = check.check_run(wm, run, controls="none")
    lb = o.doc["logit_budget"]
    assert o.doc["metrics"]["tokens_failed"] == 0 and lb["observed"] > lb["bound"]
    assert not o.ok and any(f.startswith("logit ties: ") for f in o.doc["failures"])
    assert any("at most" in x and "logit tie(s) within head_tie 0.04" in x for x in o.lines)


def test_loose_declarations_are_flagged_not_a_plain_pass(k1, m, tmp_path):
    """Declarations that buy slack (eps_code 5e-2, delta_code 3e-3, tie_rate 1e-2,
    tie_k 20): a value biased as v + 4e-3 * sign(v) at o_in_quant, balanced up and down
    and within the loose budget, must not read as a plain pass."""
    import re

    d = tmp_path / "loose"
    shutil.copytree(FIX, d, ignore=shutil.ignore_patterns("__pycache__"))
    p = d / "system.toml"
    text = p.read_text().replace("eps_code = 1e-2", "eps_code = 5e-2")
    text = re.sub(r"delta_code = \S+", "delta_code = 3e-3", text)
    text = re.sub(r"tie_rate = \S+", "tie_rate = 1e-2", text, count=6)
    p.write_text(text.replace("tie_k = 1.5", "tie_k = 20"))
    lm = mf.load(p)
    for seed in (1, 2):
        st = k1.prompt_state(lm, seed=seed)
        run = tmp_path / f"r{seed}"
        k1.kernel(lm, defects=k1.Defects(sign_bias=("o_in_quant", 4e-3))).run(st, 256, run)
        o = check.check_run(lm, run)
        assert o.ok and o.exit == exits.GAPS, o.lines
        assert o.verdict.startswith("PASS, DECLARATIONS LOOSE at: "), o.verdict
        assert any(x.startswith("  DECLARATION LOOSE at ") and "observed" in x
                   and "against declared 0.01" in x for x in o.lines)
        rec = record.build(None, o.doc, name="tinydec")
        assert rec["note"].startswith("DECLARATIONS LOOSE:")
        soft = {v: d for v, d, _ in record.soft_verdicts(rec)}
        assert soft[V.LOOSE] and soft[V.LOOSE] in o.verdict  # the quantisers it names
        assert "tolerances declared, not measured" in rec["note"]


def test_the_free_running_line_states_how_weak_its_explanation_is(clean_l2):
    line = next(x for x in clean_l2.lines if x.startswith("  free-running:"))
    share = clean_l2.doc["metrics"]["divergence_explain_share"]
    assert "explained" in line and f"occurs at {100 * share:.0f} % of this run" in line
    assert 0 < share < 0.5
    assert any(x.startswith("  tolerances: ") for x in clean_l2.lines)
