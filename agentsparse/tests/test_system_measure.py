"""`asp bridge system measure` and a manifest that cites its measurement; the manifest's
format checked before the emulator exists; op declarations per configuration
(docs/system-check.md, "Measuring the tolerances"). NumPy only (the ci tier)."""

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
from agentsparse.bridge.system import check, faults, measure, record
from agentsparse.bridge.system import manifest as mf
from agentsparse.bridge.system import verdicts as V

FIX = Path(__file__).parent / "fixtures" / "system" / "tinydec"


def _k1():
    name = "_tinydec_k1_fixture"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, FIX / "kernel_k1.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    k1 = _k1()
    m = k1.load_manifest()
    d = tmp_path_factory.mktemp("meas")
    for seed in (1, 2):
        k1.kernel(m).run(k1.prompt_state(m, seed=seed), 96, d / f"p{seed}", values=True,
                         workload=f"tinydec prompt {seed}")
    return d


def _copy(tmp_path):
    d = tmp_path / "tinydec"
    shutil.copytree(FIX, d, ignore=shutil.ignore_patterns("__pycache__"))
    return d


def test_the_command_measures_and_the_file_names_no_machine(runs, tmp_path, capsys,
                                                           monkeypatch):
    from agentsparse.cli import main

    monkeypatch.chdir(tmp_path)
    out = tmp_path / "m.json"
    code = main(["bridge", "system", "measure", str(FIX / "system.toml"), str(runs / "p1"),
                 str(runs / "p2"), "--out", str(out)])
    text = capsys.readouterr().out
    assert code == exits.OK, text
    assert "cite it in the manifest: [system] measurement = " in text
    doc = json.loads(out.read_text())
    assert doc["format"] == "system-measure" and len(doc["runs"]) == 2
    assert [r["workload"] for r in doc["runs"]] == ["tinydec prompt 1", "tinydec prompt 2"]
    assert str(tmp_path) not in out.read_text()
    q = doc["quantisers"]["o_in_quant"]
    assert q["source"] == "values" and 0 < q["err_mean"] < q["err_max"] < 1e-2
    assert doc["block"]["err_max"] < 1e-4 and doc["head"]["steps"] == 192
    assert set(doc["suggested"]["quantisers"]) == set(doc["quantisers"])
    # the rate the arithmetic predicts (the mean error) is the rate the ties show, roughly
    ties = sum(x["ties"] for x in doc["quantisers"].values())
    pred = sum(x["err_mean"] * x["codes"] for x in doc["quantisers"].values())
    assert pred / 4 < ties + 1 < pred * 4
    code = main(["bridge", "system", "measure", str(FIX / "system.toml"), str(runs / "p1"),
                 "--out", str(FIX / "m.json")])
    assert code == exits.USAGE and not (FIX / "m.json").exists()


DIMS = ('dims = {layers = 2, d_model = 64, kv_heads = 2, head_dim = 16, d_ff = 128, '
        'vocab = 512}')


def _cited(tmp_path: Path, name: str = "measurement.json") -> Path:
    """A copy of tinydec whose manifest cites its measurement file."""
    d = _copy(tmp_path)
    digest = check.rundir.sha256_file(d / name)
    p = d / "system.toml"
    p.write_text(p.read_text().replace(
        DIMS, DIMS + f'\nmeasurement = {{file = "{name}", sha256 = "{digest}"}}'))
    return d


def test_a_check_of_the_measured_kernel_says_self_calibrated(runs, tmp_path):
    """tinydec's measurement was taken on K1 runs; a check of K1 is therefore a
    self-calibrated one, and fp-library paths have no ceiling: a soft verdict."""
    d = _cited(tmp_path)
    m = mf.load(d)
    k1 = _k1()
    run = tmp_path / "r"
    k1.kernel(m).run(k1.prompt_state(m), 8, run)
    o = check.check_run(m, run, controls="none")
    assert not o.doc["metrics"]["tolerances_measured"] and o.exit == exits.GAPS
    assert "TOLERANCES SELF-CALIBRATED" in o.verdict
    soft = [v for v, _, _ in record.soft_verdicts(record.build(None, o.doc, name="tinydec"))]
    assert V.SELF_CALIBRATED in soft  # what asp next lists, from the real check
    assert any(x.startswith("  tolerances: calibrated on 8 runs of emulator:tinydec-K1:")
               and "SELF-CALIBRATED" in x for x in o.lines), o.lines
    # the same file, the checked run named as another kernel: an independent calibration
    doc = json.loads((run / "run.json").read_text())
    doc["kernel"] = {"name": "another kernel", "sha256": "ab" * 32}
    (run / "run.json").write_text(json.dumps(doc))
    o = check.check_run(m, run, controls="none")
    assert o.doc["metrics"]["tolerances_measured"] and "SELF" not in o.verdict
    line = next(x for x in o.lines if x.startswith("  tolerances: "))
    assert line.startswith("  tolerances: calibrated on 8 runs of emulator:tinydec-K1")
    assert "checked run: emulator:another kernel:abababababab (declared in run.json)" in line


def test_a_renamed_kernel_with_the_same_digest_is_still_self_calibrated(runs, tmp_path):
    """The identity is declared by the run itself: a name changed in run.json does not
    make the same kernel (the same digest) another one; no digest is "unverified"."""
    from agentsparse.bridge.system import record

    m = mf.load(_cited(tmp_path))
    k1 = _k1()
    run = tmp_path / "r"
    k1.kernel(m).run(k1.prompt_state(m), 8, run)
    doc = json.loads((run / "run.json").read_text())
    doc["kernel"]["name"] = "tinydec-K1-rebuilt"
    (run / "run.json").write_text(json.dumps(doc))
    o = check.check_run(m, run, controls="none")
    assert "TOLERANCES SELF-CALIBRATED" in o.verdict and o.exit == exits.GAPS
    line = next(x for x in o.lines if x.startswith("  tolerances: "))
    assert "(declared in run.json; measurement.json" in line
    assert "checked run: emulator:tinydec-K1-rebuilt:" in line
    assert "SELF-CALIBRATED (the same kernel digest as the run under check" in line
    note = record.build(None, o.doc, name="tinydec")["note"]
    assert "checked run: emulator:tinydec-K1-rebuilt:" in note and "SELF-CALIBRATED" in note
    del doc["kernel"]["sha256"]
    doc["kernel"]["name"] = "another kernel"
    (run / "run.json").write_text(json.dumps(doc))
    o = check.check_run(m, run, controls="none")
    assert "TOLERANCES SELF-CALIBRATED" in o.verdict
    assert any("identity unverified: the run under check declares no kernel digest" in x
               for x in o.lines)


def test_a_cited_measurement_that_changed_or_does_not_cover_is_a_gap(runs, tmp_path):
    d = _cited(tmp_path)
    (d / "measurement.json").write_text((d / "measurement.json").read_text() + " ")
    m = mf.load(d / "system.toml")
    src = measure.tolerances_source(m, check.rundir.sha256_file(d / "model" /
                                                                "tinydec_emu.py"))
    assert not src["measured"] and "the manifest cites" in src["problem"]
    d = _cited(tmp_path / "b")
    p = d / "system.toml"
    p.write_text(p.read_text().replace("delta_code = 6e-3", "delta_code = 1e-3"))
    m = mf.load(p)
    src = measure.tolerances_source(m, check.rundir.sha256_file(d / "model" /
                                                                "tinydec_emu.py"))
    assert not src["measured"] and "does not cover o_in_quant delta 0.001" in src["problem"]
    k1 = _k1()
    run = tmp_path / "r"
    k1.kernel(m).run(k1.prompt_state(m), 8, run)
    o = check.check_run(m, run, controls="none")
    assert any(g.startswith("tolerances: the cited measurement") for g in o.doc["gaps"])
    assert o.exit == exits.GAPS


def test_a_measurement_made_with_another_emulator_does_not_count(tmp_path):
    m = mf.load(_cited(tmp_path))
    src = measure.tolerances_source(m, "0" * 64)
    assert not src["measured"] and "another emulator" in src["problem"]


def test_coverage_names_each_declaration_below_the_measurement():
    m = mf.load(FIX / "system.toml")
    doc = json.loads((FIX / "measurement.json").read_text())
    assert measure.coverage(m, doc) == []
    doc["quantisers"]["kv_quant"]["err_max"] = 1.0
    doc["block"]["err_max"] = 1.0
    doc["divergence_margins"] = [0.5]
    doc["head"]["err_max"] = 1.0
    gaps = measure.coverage(m, doc)
    assert len(gaps) == 4 and gaps[0].startswith("kv_quant delta")
    assert "head_tie 0.0002 below the measured 1" in gaps


# .. the format before the emulator exists .....................................................


def test_the_format_is_checked_before_the_emulator_exists(tmp_path, capsys, monkeypatch):
    from agentsparse.cli import main

    monkeypatch.chdir(tmp_path)
    d = _copy(tmp_path)
    (d / "model" / "tinydec_emu.py").unlink()
    (d / "measurement.json").unlink()
    with pytest.raises(mf.ManifestError, match="does not exist"):
        mf.load(d)
    assert mf.load(d, check_files=False).name == "tinydec"
    assert main(["bridge", "system", "audit", str(d), "--format-only"]) == exits.OK
    assert "format 1 valid" in capsys.readouterr().out
    assert main(["bridge", "system", "audit", str(d), "--format-only", "--describe"]) == 0
    p = d / "system.toml"
    p.write_text(p.read_text().replace("format = 1", "format = 1\nflavour = 2"))
    assert main(["bridge", "system", "audit", str(d), "--format-only"]) == exits.USAGE


# .. op declarations per configuration .........................................................


def test_an_op_declaration_can_change_per_configuration():
    k1 = _k1()
    m = k1.load_manifest()
    e = k1.emulator(m)
    assert e.decl("o_proj").scale_bits == 8
    e.configure_op("o_proj", scale_bits=16, cls="fp-library")
    assert e.decl("o_proj").scale_bits == 16 and e.decl("o_proj").cls == "fp-library"
    assert type(e).OPS["o_proj"].scale_bits == 8          # the class is unchanged
    f = faults.parse("scale_lsb:op=o_proj")
    y = f.output("o_proj", 0, e.decl("o_proj"), np.ones(4, np.float32))
    assert y[0] == np.float32(1 + 2.0 ** -16)
    with pytest.raises(BridgeError):
        e.configure_op("o_proj", colour="red")
    with pytest.raises(BridgeError):
        e.configure_op("nope", scale_bits=4)
    # the fault reads the configured declaration when the emulator runs the op
    st = k1.prompt_state(m)
    h = e.run_embed(int(st["token"]))
    a = e.run_layer(0, h, st["history"][0], int(st["position"]),
                    faults=[faults.parse("scale_lsb:op=o_proj,layer=0")]).value
    e2 = k1.emulator(m)
    b = e2.run_layer(0, h, st["history"][0], int(st["position"]),
                     faults=[faults.parse("scale_lsb:op=o_proj,layer=0")]).value
    assert not np.array_equal(a, b)


# .. B1: a kernel measured on itself ..............................................................


def _set_q(text: str, q: str, delta: float, rate: float) -> str:
    import re

    pat = re.compile(r'(name = "' + q + r'"\nrule = [^\n]*\neps_code = [^\n]*\n)'
                     r'delta_code = [^\n]*\ntie_rate = [^\n]*\n')
    assert pat.search(text), q
    return pat.sub(lambda mm: mm.group(1) + f"delta_code = {delta!r}\ntie_rate = {rate!r}\n",
                   text, count=1)


def _biased_runs(d: Path, steps: int = 128) -> list[Path]:
    k1 = _k1()
    m = k1.load_manifest()
    out = []
    for seed in (1, 2, 3):
        dd = k1.Defects(sign_bias=("mlp_in_quant", 0.006))
        k1.kernel(m, defects=dd).run(k1.prompt_state(m, seed=seed), steps, d / f"s{seed}",
                                     values=True, workload=f"seed{seed}")
        out.append(d / f"s{seed}")
    return out


def test_a_defective_kernel_measured_on_itself_does_not_pass_plainly(tmp_path):
    """The case of the review: K1 with a sign-following bias of 0.006 at mlp_in_quant is
    measured on 3 of its runs, the declarations raised to what the measurement shows, the
    file cited, and the same kernel checked: never a plain PASS."""
    from agentsparse.bridge.system import emulator as emu_mod

    runs = _biased_runs(tmp_path / "runs")
    m = mf.load(FIX / "system.toml")
    emu, _ = emu_mod.load(m)
    sha = check.rundir.sha256_file(FIX / "model" / "tinydec_emu.py")
    doc = measure.measure(m, emu, runs, sha)
    mq = doc["quantisers"]["mlp_in_quant"]
    assert mq["bias"].startswith("mean error") and "withheld" in doc["suggested"][
        "quantisers"]["mlp_in_quant"]
    assert not any(q["bias"] for n, q in doc["quantisers"].items() if n != "mlp_in_quant")
    assert all(q["bias_checked"] for q in doc["quantisers"].values())
    assert not measure.bias_signature([], [])["bias_checked"]
    assert {r["kernel"] for r in doc["runs"]} == {
        check.rundir.open_run(runs[0]).kernel_identity()}
    # the study adopts the values anyway (the review's numbers at mlp_in_quant)
    d = _copy(tmp_path / "study")
    text = (d / "system.toml").read_text()
    for qn, sug in doc["suggested"]["quantisers"].items():
        q = m.quantisers[qn]
        if "withheld" in sug:
            text = _set_q(text, qn, 0.00718, 0.0121)
        else:
            text = _set_q(text, qn, max(q.delta_code, sug["delta_code"]),
                          max(q.tie_rate, sug["tie_rate"]))
    for keep_bias in (True, False):
        if not keep_bias:  # a measurement without the signature: still not a plain pass
            for q in doc["quantisers"].values():
                q["bias"] = ""
        digest = measure.write(doc, d / "meas.json")
        p = d / "system.toml"
        p.write_text(text.replace(
            'dims = {layers = 2, d_model = 64, kv_heads = 2, head_dim = 16, d_ff = 128, '
            'vocab = 512}',
            'dims = {layers = 2, d_model = 64, kv_heads = 2, head_dim = 16, d_ff = 128, '
            f'vocab = 512}}\nmeasurement = {{file = "meas.json", sha256 = "{digest}"}}'))
        vm = mf.load(p)
        k1 = _k1()
        run = tmp_path / f"chk{keep_bias}"
        k1.kernel(vm, defects=k1.Defects(sign_bias=("mlp_in_quant", 0.006))).run(
            k1.prompt_state(vm, seed=1), 128, run)
        o = check.check_run(vm, run)
        assert o.verdict != "PASS" and o.exit != exits.OK, o.lines
        line = next(x for x in o.lines if x.startswith("  tolerances: "))
        if keep_bias:
            assert any("shows a bias signature at mlp_in_quant" in g for g in o.doc["gaps"])
        else:
            assert "TOLERANCES SELF-CALIBRATED" in o.verdict and "SELF-CALIBRATED" in line
            assert line.startswith("  tolerances: calibrated on 3 runs of emulator:tinydec-K1")
            assert not o.doc["metrics"]["tolerances_measured"]


def test_a_calibration_on_another_kernel_counts_and_exact_ceilings_pass_plainly():
    m = mf.load(FIX / "system.toml")
    assert any("fp-library upstream has no ceiling" in x for x in measure.ceilings(m))
    asym = mf.load(FIX.parent / "tinyasym" / "system.toml")
    assert measure.ceilings(asym) == []      # every path exact: nothing to widen
    q = mf.Quantiser("q", "half_even", 127, 0.01, "fp-basic", delta_code=4 * 2.0 ** -23 * 127)
    assert measure.CEIL_ULP == 4 and q.delta_code == pytest.approx(6.06e-5, rel=1e-2)


# .. B4: a measurement covers only what it holds ...............................................


def test_an_emptied_measurement_covers_nothing(tmp_path):
    m = mf.load(FIX / "system.toml")
    doc = json.loads((FIX / "measurement.json").read_text())
    assert measure.coverage(m, doc) == []
    doc.update(quantisers={}, block={}, head={}, divergence_margins=[])
    gaps = measure.coverage(m, doc)
    for q in m.quantisers:
        assert f"{q} not measured (no entry in the measurement)" in gaps
    assert "the block probe not measured (no block entry)" in gaps
    assert any(g.startswith("head_tie 0.0002 not measured") for g in gaps)
    assert any(g.startswith("logit_tie 0.04 not measured") for g in gaps)
    d = _copy(tmp_path)
    (d / "measurement.json").write_text(json.dumps(doc))
    p = d / "system.toml"
    digest = check.rundir.sha256_file(d / "measurement.json")
    p.write_text(p.read_text().replace(
        DIMS, DIMS + f'\nmeasurement = {{file = "measurement.json", sha256 = "{digest}"}}'))
    vm = mf.load(p)
    src = measure.tolerances_source(vm, check.rundir.sha256_file(d / "model" /
                                                                 "tinydec_emu.py"))
    assert not src["measured"] and "kv_quant not measured" in src["problem"]


# .. S1: a malformed measurement file is one line, exit 2 ..........................................


@pytest.mark.parametrize("change,why", [
    (lambda d: [], "a list, not an object"),
    (lambda d: {**d, "quantisers": {"kv_quant": {**d["quantisers"]["kv_quant"],
                                                 "err_max": "lots"}}},
     "kv_quant: err_max is not a number"),
    (lambda d: {k: v for k, v in d.items() if k != "block"}, "missing block"),
    (lambda d: {**d, "divergence_margins": ["x"]}, "divergence_margins is a list of numbers"),
])
def test_a_malformed_measurement_is_one_line_and_exit_2(tmp_path, capsys, monkeypatch,
                                                         change, why):
    from agentsparse.cli import main

    monkeypatch.chdir(tmp_path)
    d = _copy(tmp_path)
    doc = json.loads((d / "measurement.json").read_text())
    (d / "measurement.json").write_text(json.dumps(change(doc)))
    digest = check.rundir.sha256_file(d / "measurement.json")
    p = d / "system.toml"
    p.write_text(p.read_text().replace(
        DIMS, DIMS + f'\nmeasurement = {{file = "measurement.json", sha256 = "{digest}"}}'))
    m = mf.load(p)
    k1 = _k1()
    run = tmp_path / "r"
    k1.kernel(m).run(k1.prompt_state(m), 4, run)
    code = main(["bridge", "system", "check", str(p), str(run), "--out", str(tmp_path / "o"),
                 "--controls", "none"])
    err = capsys.readouterr().err.strip().splitlines()
    assert code == exits.USAGE and len(err) == 1 and why in err[0], err
