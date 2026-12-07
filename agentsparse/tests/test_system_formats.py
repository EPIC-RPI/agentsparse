"""The system check's formats and pieces (docs/system-check.md): the manifest's strict
schema (unknown keys, bad shapes, a missing region, ...), the run directory (digests,
dtypes and shapes, required and optional probes), the fault library's written form, the
emulator protocol (taps, overrides, one rounding per quantiser), tie classification and
the binomial tie budget. NumPy only (the ci tier)."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from agentsparse.bridge.errors import BridgeError
from agentsparse.bridge.system import emulator as emu_mod
from agentsparse.bridge.system import faults, rundir, teacher, ties
from agentsparse.bridge.system import manifest as mf

FIX = Path(__file__).parent / "fixtures" / "system" / "tinydec"


def _copy(tmp_path: Path) -> Path:
    d = tmp_path / "tinydec"
    shutil.copytree(FIX, d, ignore=shutil.ignore_patterns("__pycache__"))
    return d


def _edit(tmp_path: Path, old: str, new: str) -> Path:
    d = _copy(tmp_path)
    p = d / "system.toml"
    text = p.read_text()
    assert old in text, old
    p.write_text(text.replace(old, new, 1))
    return p


# .. the manifest ..............................................................................


def test_the_reference_manifest_is_valid_and_described():
    m = mf.load(FIX)
    assert m.name == "tinydec" and m.layers == 2 and len(m.sha256) == 64
    assert m.teacher("layer").name == "block_in" and m.teacher("head").name == "token"
    assert m.history().name == "kv_new"
    assert m.array_shape(m.probe("block_in"), 5) == (5, 3, 64)
    assert m.array_shape(m.probe("kv_new"), 5) == (5, 2, 2, 2, 16)
    text = "\n".join(mf.describe(m))
    for word in ("kv_quant", "block_rel", "swap_rows", "probe_taps", "teacher layer",
                 "delta_code"):
        assert word in text


BAD = [
    ('[system]\nformat = 1', '[system]\nformat = 1\nflavour = "x"', "unknown key 'flavour'"),
    ('format = 1', 'format = 2', "format 2"),
    ('[[probe]]\nname = "block_in"', '[[probe]]\nnote = "x"\nname = "block_in"',
     "unknown key 'note'"),
    ('shape = ["d_model"]\nclass = "fp-library"', 'shape = ["d_modl"]\nclass = "fp-library"',
     "shape entry 'd_modl'"),
    ('shape = ["d_model"]\nclass = "fp-library"', 'shape = [-1]\nclass = "fp-library"',
     "shape entry -1"),
    ('class = "fp-library"\nregion = "probe_io"\n', 'class = "fp-library"\n',
     "no region"),
    ('class = "fp-library"\nregion', 'class = "float"\nregion', "class 'float'"),
    ('quantiser = "kv_quant"\nregion', 'quantiser = "kv_quantiser"\nregion',
     "declared [[quantiser]]"),
    ('index = ["step", "layer"]\ndtype = "float32"', 'index = ["layer", "step"]\n'
     'dtype = "float32"', "starting with 'step'"),
    ('eps_code = 1e-2\ndelta_code', 'eps_code = 0.7\ndelta_code', "eps_code must be"),
    ('rule = {rounding = "half_even", qmax = 127}\neps_code = 1e-2\ndelta_code = 5e-5\n',
     'rule = "spec.input"\neps_code = 1e-2\ndelta_code = 5e-5\n', "format 1 takes a table"),
    ('delta_code = 5e-5\ntie_rate = 5e-6', 'delta_code = 5e-5\ntie_rate = 2', "tie_rate must"),
    ('tie_k = 1.5', 'tie_k = 0', "tie_k must be"),
    ('rounding = "half_even", qmax = 127}', 'rounding = "nearest", qmax = 127}',
     "rounding 'nearest'"),
    ('region = "kv_cache"\nrange', 'region = "kv_kache"\nrange', "no probe's region"),
    ('fp-library = {block_rel = 1e-4', 'fp-library = {block_rel = -1e-4', "block_rel"),
    ('fp-basic = {ulp = 0}', 'fp-basic = {ulp = 0, mode = "rne"}', "unknown key 'mode'"),
    ('"scale_lsb:op=o_proj"', '"scale_lsb:row=1"', "needs op="),
    ('"drop_append:layer=0"', '"drop_apend:layer=0"', "unknown fault"),
    ('emulator = "model/tinydec_emu.py:TinyDecEmulator"',
     'emulator = "model/nope.py:TinyDecEmulator"', "does not exist"),
    ('layers = 2, ', '', "dims.layers is required"),
    ('teacher = "head"', 'teacher = "tail"', "teacher 'tail'"),
    ('teacher = "layer"', 'teacher = "head"', "a teacher = 'head' probe is an integer"),
]


@pytest.mark.parametrize("old,new,why", BAD, ids=[b[2][:24] for b in BAD])
def test_the_manifest_refuses(tmp_path, old, new, why):
    p = _edit(tmp_path, old, new)
    with pytest.raises(mf.ManifestError) as exc:
        mf.load(p)
    assert any(why in prob for prob in exc.value.problems), exc.value.problems


def test_every_problem_is_listed_at_once(tmp_path):
    p = _edit(tmp_path, 'format = 1', 'format = 1\nflavour = 1')
    p.write_text(p.read_text().replace('region = "probe_io"\n', '', 1)
                 .replace('shape = ["d_ff"]', 'shape = ["d_fff"]'))
    with pytest.raises(mf.ManifestError) as exc:
        mf.load(p)
    assert len(exc.value.problems) >= 3


# .. the run directory .........................................................................


def _probes(m, steps):
    out = {}
    for p in m.probes:
        if not p.optional:
            out[p.name] = np.zeros(m.array_shape(p, steps), dtype=p.dtype)
    return out


def _state():
    return {"history": np.zeros((2, 3, 2, 2, 16), np.int8), "token": np.int64(1),
            "position": np.int64(3)}


def test_a_run_directory_round_trips_and_binds_by_digest(tmp_path):
    m = mf.load(FIX)
    ps = tmp_path / "ps.npz"
    sha = rundir.write_prompt_state(ps, _state())
    path = rundir.write(tmp_path / "r", m, executor="csim", steps=4, probes=_probes(m, 4),
                        prompt_state=ps, guards_after={"kv_cache": _state()["history"]})
    run = rundir.open_run(path.parent)
    assert run.executor == "csim" and run.steps == 4 and run.status == "complete"
    assert run.doc["prompt_state"]["sha256"] == sha
    assert run.doc["manifest_sha256"] == m.sha256
    errors, gaps = rundir.problems(run, m)
    assert errors == [] and len(gaps) == 7  # the four optional taps, the head's three
    assert run.guard_after("kv_cache").shape == (2, 3, 2, 2, 16)
    # a probe file changed after the run: refused by its digest
    f = path.parent / run.doc["probes"]["token"]["file"]
    data = bytearray(f.read_bytes())
    data[-1] ^= 1
    f.write_bytes(bytes(data))
    run = rundir.open_run(path.parent)
    errors, _ = rundir.problems(run, m)
    assert any("sha256 differs" in e for e in errors)


def test_a_run_directory_against_another_manifest_or_shape_is_refused(tmp_path):
    m = mf.load(FIX)
    ps = tmp_path / "ps.npz"
    rundir.write_prompt_state(ps, _state())
    pr = _probes(m, 4)
    pr["block_in"] = np.zeros((4, 2, 64), np.float32)  # one layer short
    del pr["token"]
    path = rundir.write(tmp_path / "r", m, executor="emulator", steps=4, probes=pr,
                        prompt_state=ps)
    doc = json.loads(path.read_text())
    doc["manifest_sha256"] = "0" * 64
    path.write_text(json.dumps(doc))
    errors, _ = rundir.problems(rundir.open_run(path.parent), m)
    assert any("manifest_sha256 differs" in e for e in errors)
    assert any("probe block_in: float32 [4, 2, 64]" in e for e in errors)
    assert any("no probe token" in e for e in errors)


@pytest.mark.parametrize("change,why", [({"format": "other"}, "format"),
                                        ({"status": "done"}, "status"),
                                        ({"executor": "fpga"}, "executor"),
                                        ({"extra": 1}, "unknown key")])
def test_run_json_is_strict(tmp_path, change, why):
    m = mf.load(FIX)
    ps = tmp_path / "ps.npz"
    rundir.write_prompt_state(ps, _state())
    path = rundir.write(tmp_path / "r", m, executor="emulator", steps=1,
                        probes=_probes(m, 1), prompt_state=ps)
    doc = json.loads(path.read_text())
    doc.update(change)
    path.write_text(json.dumps(doc))
    with pytest.raises(BridgeError, match=why):
        rundir.open_run(path.parent)


# .. faults ....................................................................................


def test_the_fault_library_reads_its_written_form():
    f = faults.parse("swap_rows:layer=1,op=q_proj,rows=0,1")
    assert (f.kind, f.op, f.layer, f.rows) == ("swap_rows", "q_proj", 1, (0, 1))
    assert faults.parse("round_rule:mlp_in_quant=half_away").quantiser == "mlp_in_quant"
    assert faults.parse("shift_pos").delta == 1 and faults.parse("drop_append").layer is None
    for bad in ("swap_rows:op=q,rows=1,1", "round_rule:q=nearest", "scale_lsb:op=o,row=x",
                "shift_pos:delta=0", "f64", "drop_append:lane=2"):
        with pytest.raises(BridgeError):
            faults.parse(bad)


def test_the_rounding_fault_changes_codes_only_at_exact_halves():
    m = mf.load(FIX)

    class E(emu_mod.Emulator):
        @emu_mod.op("q", cls="quantiser", quantiser="kv_quant")
        def q(self, v):
            return self.codes("kv_quant", v)

        def layer(self, ly, h_in, history, pos):
            return self.q(h_in).astype(np.float32)

    e = E(m)
    v = np.array([0.5, 1.5, -2.5, 2.4999], np.float32)
    clean = e.run_layer(0, v, np.zeros((0,)), 0).value
    f = faults.parse("round_rule:kv_quant=half_away")
    away = e.run_layer(0, v, np.zeros((0,)), 0, faults=[f]).value
    assert clean.tolist() == [0, 2, -2, 2] and away.tolist() == [1, 2, -3, 2]
    assert f.applied == 1


# .. the emulator protocol .....................................................................


def test_taps_overrides_and_one_rounding_per_quantiser():
    m = mf.load(FIX)

    class E(emu_mod.Emulator):
        @emu_mod.op("q", cls="quantiser", quantiser="kv_quant")
        def q(self, v):
            return self.codes("kv_quant", v)

        def layer(self, ly, h_in, history, pos):
            c = self.q(h_in)
            if pos == 1:
                self.q(h_in)
            return c.astype(np.float32)

    e = E(m)
    assert set(E.OPS) == {"q"} and E.OPS["q"].cls == "quantiser"
    out = e.run_layer(0, np.array([3.2, 200.0], np.float32), np.zeros(0), 0,
                      overrides={"kv_quant": {0: 4}})
    assert out.value.tolist() == [4, 127]  # forced, and clamped to qmax
    assert out.taps["kv_quant"].value.tolist()[0] == pytest.approx(3.2, rel=1e-6)
    assert out.calls == {"q": 1}
    with pytest.raises(BridgeError, match="twice"):
        e.run_layer(0, np.zeros(2, np.float32), np.zeros(0), 1)
    with pytest.raises(BridgeError, match="class"):
        emu_mod.op("x", cls="float")
    with pytest.raises(BridgeError, match="not an Emulator"):
        emu_mod.load_class("kernel_k1.py:Defects", FIX)


# .. ties and the budget .......................................................................


def _q(eps=0.05, delta=None, upstream="fp-library", rate=None):
    return mf.Quantiser("q", "half_even", 127, eps, upstream, delta_code=delta,
                        tie_rate=rate)


def test_tie_classification():
    v = np.array([2.501, 2.4, 3.51, 7.5, -1.5004, 140.0])
    emu = np.array([3, 2, 4, 8, -2, 127])
    card = np.array([2, 3, 5, 10, -1, 126])
    tt, dd = ties.classify(card, emu, v, _q(), 0.05, step=1, layer=0, probe="p")
    assert [(t.index, t.card, t.emulator) for t in tt] == [(0, 2, 3), (4, -1, -2)]
    why = {d.index: d.why for d in dd}
    assert "margin 0.1" in why[1] and "above the tie limit" in why[1]
    assert "not across the boundary" in why[2]   # 4 -> 5 at 3.51: the boundary is 3.5
    assert "differs by 2" in why[3]               # at exactly 7.5, still a defect
    assert "past the clamp" in why[5]
    # with a tighter limit the off-by-one at margin 0.001 is a defect, at 0.0004 a tie
    tt, dd = ties.classify(card, emu, v, _q(), 5e-4, step=1, layer=0, probe="p")
    assert [t.index for t in tt] == [4] and 0 in {d.index for d in dd}


def test_the_tie_limit_is_the_declared_error_not_eps_code():
    tol = mf.Tolerance(block_rel=1e-4, tie_k=2.0)
    assert ties.tie_limit(_q(eps=0.05, delta=1e-3), tol) == pytest.approx(2e-3)
    assert ties.tie_limit(_q(eps=1e-3, delta=1e-2), tol) == pytest.approx(1e-3)  # outer
    assert ties.tie_limit(_q(upstream="exact"), tol) == 0.0


def test_candidates_are_the_codes_near_a_boundary_nearest_first():
    v = np.array([0.49, 3.2, -4.48, 9.5])
    codes = np.array([0, 3, -4, 10])
    c = ties.candidates(codes, v, _q(eps=0.05), 0.05)
    assert [(i, code) for _, i, code in c] == [(3, 9), (0, 1), (2, -5)]


def test_the_binomial_bound():
    n, p, conf = 400, 0.01, 0.999
    cdf, k = 0.0, -1
    while cdf < conf:
        k += 1
        cdf += math.comb(n, k) * p ** k * (1 - p) ** (n - k)
    assert ties.binom_quantile(n, p, conf) == k
    assert ties.binom_quantile(10 ** 6, 0.0, conf) == 0
    big = ties.binom_quantile(10 ** 6, 0.005, conf)
    assert 5000 < big < 5000 + 4 * math.sqrt(5000 * 0.995)


def test_the_budget_follows_the_declared_upstream_error():
    tol = mf.Tolerance(block_rel=1e-4)
    assert ties.upstream_delta(_q(), tol) == pytest.approx(0.0127)
    assert ties.upstream_delta(_q(delta=3e-3), tol) == 3e-3
    one = [ties.Tie(0, 0, "q", 0, 0.5, 0.0, 1, 0, "tap")]
    exact = ties.budget(10_000, one, _q(upstream="exact"), tol)
    assert exact["bound"] == 0 and not exact["ok"]     # an exact path allows no tie
    # the expected rate is the mean error, at most delta: not 2 * delta
    b = ties.budget(10_000, one * 25, _q(delta=1e-3), tol)
    assert b["expected"] == pytest.approx(10.0) and b["bound"] < 25 and not b["within"]
    b = ties.budget(10_000, one * 25, _q(delta=1e-3, rate=2e-3), tol)
    assert b["rate_source"] == "tie_rate" and b["within"] and b["one_sided"]
    assert b["bound_factor"] == pytest.approx(b["bound"] / 20.0)


def test_steps_specifications():
    assert teacher.parse_steps(None, 4) == [0, 1, 2, 3]
    assert teacher.parse_steps("1-2,5", 8) == [1, 2, 5]
    s = teacher.parse_steps("first:3,sample:4,seed:1", 100)
    assert s[:3] == [0, 1, 2] and len(s) == 7 and s == teacher.parse_steps(
        "first:3,sample:4,seed:1", 100)
    for bad in ("3-9", "x", "first:a"):
        with pytest.raises(BridgeError):
            teacher.parse_steps(bad, 5)
