"""agentsparse.bridge: capture loading, quantization, spec agreement, replay, agreement."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from agentsparse import bridge
from agentsparse.bridge import agreement, replay
from agentsparse.bridge.capture import validate
from agentsparse.bridge.spec import parse

FIX = Path(__file__).parent / "fixtures" / "bridge"
CAP = FIX / "l10_subset"
SPEC = FIX / "spec.json"


@pytest.fixture
def cap() -> bridge.Capture:
    return bridge.load(CAP)


@pytest.fixture
def spec() -> bridge.Spec:
    return bridge.load_spec(SPEC)


def _copy(tmp: Path, name: str = "c") -> Path:
    for suffix in (".npz", ".capture.json"):
        shutil.copy(CAP.with_name(CAP.name + suffix), tmp / f"{name}{suffix}")
    return tmp / name


def _rewrite(stem: Path, arrays: dict | None = None, manifest: dict | None = None) -> None:
    if arrays is not None:
        np.savez(stem.with_name(stem.name + ".npz"), **arrays)
    if manifest is not None:
        stem.with_name(stem.name + ".capture.json").write_text(json.dumps(manifest))


# ── load and validate ────────────────────────────────────────────────────────────────────


def test_load_real_subset(cap):
    assert cap.samples == 4 and cap.n_in == 5632 and cap.rows == 4
    assert cap.policy == {"name": "topk_activation", "config": {"k": 704}}
    assert cap.arrays["selected"].shape == (4, 704)


@pytest.mark.parametrize("form", ["stem", "npz", "json", "dir"])
def test_find_forms(tmp_path, form):
    stem = _copy(tmp_path)
    path = {"stem": stem, "npz": stem.with_suffix(".npz"),
            "json": stem.with_name("c.capture.json"), "dir": tmp_path}[form]
    assert bridge.find(path) == stem


def test_find_refuses_ambiguous_dir_and_missing_half(tmp_path):
    _copy(tmp_path, "a")
    _copy(tmp_path, "b")
    with pytest.raises(bridge.BridgeError, match="2 captures"):
        bridge.find(tmp_path)
    (tmp_path / "a.npz").unlink()
    with pytest.raises(bridge.BridgeError, match="a.npz not found"):
        bridge.find(tmp_path / "a")


def test_validate_names_each_problem(cap):
    arrays = dict(cap.arrays)
    man = json.loads(json.dumps(cap.manifest))
    assert validate(man, arrays) == []
    arrays["selected"] = arrays["selected"][:, ::-1].copy()
    man["arrays"]["selected"]["dtype"] = "int64"
    del arrays["weight_scale"]
    arrays["extra"] = np.zeros(1)
    man["samples"] = 5
    problems = " | ".join(validate(man, arrays))
    for needle in ("not the .npz: ['weight_scale']", "not the manifest: ['extra']",
                   "samples 5 != input rows 4", "row 0 is not strictly ascending"):
        assert needle in problems
    assert validate({**man, "format": 3}, arrays) == [
        "manifest format 3 unsupported (this reader: 1, 2)"]


def test_load_rejects_bad_shape(tmp_path, cap):
    stem = _copy(tmp_path)
    arrays = dict(cap.arrays)
    arrays["output_int"] = arrays["output_int"][:3]
    _rewrite(stem, arrays)
    with pytest.raises(bridge.BridgeError, match="output_int: shape"):
        bridge.load(stem)


# ── quantization ─────────────────────────────────────────────────────────────────────────


def test_check_reproduces_capture_with_cuda_rounding(cap, spec):
    rep = bridge.check(cap, spec)
    assert rep == {"checked": ["input_int", "input_scale", "weight_int", "weight_scale"],
                   "rounding": "reciprocal", "law": "div"}  # a capture of before 2026-11-24


def test_check_with_division_names_first_mismatch(cap, spec):
    with pytest.raises(bridge.QuantMismatch) as exc:
        bridge.check(cap, spec, scale_rounding="div")
    msg = str(exc.value)
    assert "input_int: 1 of 22528 differ; first at [3, 2144]: recomputed 63, capture 64" in msg
    assert "weight_scale: 1 of 4 differ; first at [3]" in msg


def test_quantize_definitions(spec):
    x = np.array([[0.0, 0.0, 0.0], [1.0, -2.0, 0.5], [127.0, 63.5, -64.5]], np.float32)
    out = bridge.quantize({"input": x, "weight": x}, spec)
    assert out["input_int"].dtype == np.int8
    assert out["input_scale"].tolist() == pytest.approx([1.0, 2 / 127, 1.0])
    # half-even: 63.5 -> 64, -64.5 -> -64; zero row has scale 1
    assert out["input_int"].tolist() == [[0, 0, 0], [64, -127, 32], [127, 64, -64]]
    assert np.array_equal(out["weight_int"], out["input_int"])


def test_the_linear_law_makes_the_input_codes(spec):
    """quant.law (2026-11-24): vllm, the default, multiplies by fl32(qmax / absmax); div,
    the law before (the fixture's), divides by s. The tie absmax/2: 63.5 in real numbers,
    fl32(x / s) = 63.4999962 -> 63, fl32(x * r) = 63.5 -> 64 (half even)."""
    x = np.float32([[0.140625, 0.0703125]])
    vllm = parse({k: v for k, v in spec.raw.items() if k != "quant"}
                 | {"quant": {k: v for k, v in spec.raw["quant"].items() if k != "law"}})
    assert (vllm.law, spec.law) == ("vllm", "div")
    assert bridge.quantize({"input": x}, vllm)["input_int"].tolist() == [[127, 64]]
    assert bridge.quantize({"input": x}, spec)["input_int"].tolist() == [[127, 63]]
    assert bridge.quantize({"weight": x}, vllm)["weight_int"].tolist() == [[127, 63]]


def test_a_capture_of_the_old_law_under_the_new_default(tmp_path, cap, spec):
    raw = {**spec.raw, "quant": {k: v for k, v in spec.raw["quant"].items() if k != "law"}}
    new = parse(raw)
    # the manifest names no law (written before laws): its numerics line is div's
    assert any(p.startswith("numerics") for p in bridge.check_spec(cap, new))
    # the laws differ on ties only: none among these 22,528 codes, so the integers alone
    # cannot tell (the manifest's law is what check_spec reads)
    assert bridge.check(cap, new)["law"] == "vllm"
    # put ties x = absmax * k / 254 into sample 0, its codes made under div as the capture's
    arrays = {k: np.array(v) for k, v in cap.arrays.items()}
    x = arrays["input"]
    a = np.abs(x[0]).max()
    x[0, 1:128] = (a * (np.arange(1, 255, 2)[:127] / np.float32(254))).astype(np.float32)
    q = bridge.quantize({"input": x}, spec, scale_rounding="reciprocal")["input_int"]
    assert not np.array_equal(q, bridge.quantize({"input": x}, new,
                                                 scale_rounding="reciprocal")["input_int"])
    arrays["input_int"] = q
    stem = _copy(tmp_path)
    _rewrite(stem, arrays=arrays)
    with pytest.raises(bridge.QuantMismatch, match="they follow law 'div'"):
        bridge.check(bridge.load(stem), new)
    assert bridge.check(bridge.load(stem), spec)["law"] == "div"


def test_check_spec_compares_the_law(tmp_path, spec):
    stem = _copy(tmp_path)
    (tmp_path / "spec.json").write_text(json.dumps(spec.raw))
    man = json.loads(stem.with_name("c.capture.json").read_text())
    man["spec"]["path"] = str(tmp_path / "spec.json")
    man["spec"].pop("sha256")
    _rewrite(stem, manifest=man)
    c = bridge.load(stem)
    assert bridge.check_spec(c, spec) == []  # no law in the manifest: div, as the study
    new = parse({**spec.raw, "quant": {**spec.raw["quant"], "law": "vllm"}})
    assert bridge.check_spec(c, new) == [
        "quant.law: capture 'div' != study 'vllm' (a capture written before laws were "
        "named: re-capture it, or set \"law\": \"div\" in the study spec's quant to keep "
        "using it)"]
    man["spec"]["law"] = "vllm"
    _rewrite(stem, manifest=man)
    assert bridge.check_spec(bridge.load(stem), spec) == [
        "quant.law: capture 'vllm' != study 'div'"]


def test_check_spec_reads_a_spec_path_relative_to_the_manifest(tmp_path, spec, monkeypatch):
    """The injector names the capture's spec relative to the manifest's directory (since
    2026-12-02; absolute before), so a committed capture names no machine path. The check
    resolves it there, not against the working directory. Before: a relative path was
    looked up from the working directory, not found, and the spec file went unread."""
    (tmp_path / "caps").mkdir()
    stem = _copy(tmp_path / "caps")
    (tmp_path / "spec.json").write_text(json.dumps(spec.raw))
    man = json.loads(stem.with_name("c.capture.json").read_text())
    man["spec"] = {"path": "../spec.json", "sha256": "0" * 64, "numerics": spec.describe()}
    _rewrite(stem, manifest=man)
    monkeypatch.chdir("/")  # the working directory holds no spec.json
    assert any("changed since the capture" in p and str(tmp_path / "spec.json") in p
               for p in bridge.check_spec(bridge.load(stem), spec))
    man["spec"]["path"] = str(tmp_path / "spec.json")  # a capture written before
    _rewrite(stem, manifest=man)
    assert any("changed since the capture" in p
               for p in bridge.check_spec(bridge.load(stem), spec))


def test_full_layer_script_reads_the_capture_spec_beside_its_manifest(tmp_path, spec,
                                                                       monkeypatch):
    """``tb/op_topk_matvec/full_layer.py`` reads the capture's spec through
    ``bridge.docpaths`` too (it read ``spec.path`` from the
    working directory, where a same-named file could stand in for it)."""
    from agentsparse.harness.operator.units.topk_matvec.tb.op_topk_matvec import full_layer

    (tmp_path / "caps").mkdir()
    stem = _copy(tmp_path / "caps")
    (tmp_path / "caps" / "spec.json").write_text(json.dumps(spec.raw))
    decoy = tmp_path / "cwd"
    decoy.mkdir()
    (decoy / "spec.json").write_text(json.dumps({**spec.raw, "params": {"DECOY": 1}}))
    man = json.loads(stem.with_name("c.capture.json").read_text())
    man["spec"] = {"path": "spec.json", "numerics": spec.describe()}
    _rewrite(stem, manifest=man)
    monkeypatch.chdir(decoy)
    _, got = full_layer.capture_spec(stem.with_suffix(".npz"))
    assert "DECOY" not in got.params and got.sha256 == bridge.load_spec(
        tmp_path / "caps" / "spec.json").sha256


@pytest.mark.skipif(shutil.which("git") is None, reason="git not available")
def test_check_spec_accepts_a_spec_that_since_names_the_capture_law(tmp_path, spec):
    """The capture names its spec file and that file's sha256. A study that writes
    ``"law": "div"`` into it (the law its old captures were made with) changed the text,
    not the meaning: found in the file's git history, it is no disagreement. Any other
    edit, or a law other than the capture's, still is."""
    import subprocess

    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True,
                       env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "HOME": "/",
                            "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t",
                            "PATH": "/usr/bin:/bin"})

    lawless = {**spec.raw, "quant": {k: v for k, v in spec.raw["quant"].items()
                                     if k != "law"}}
    text = json.dumps(lawless, indent=1) + "\n"
    f = tmp_path / "spec.json"
    f.write_text(text)
    git("init", "-q")
    git("add", "spec.json")
    git("commit", "-qm", "a")
    stem = _copy(tmp_path)
    man = json.loads(stem.with_name("c.capture.json").read_text())
    import hashlib

    man["spec"] = {"path": str(f), "sha256": hashlib.sha256(text.encode()).hexdigest(),
                   "numerics": spec.describe()}  # a capture of before: no law named
    _rewrite(stem, manifest=man)
    c = bridge.load(stem)

    def stated(law, **more):
        raw = {**lawless, "quant": {**lawless["quant"], "law": law}, **more}
        f.write_text(json.dumps(raw, indent=2) + "\n")
        return bridge.load_spec(f)

    assert bridge.check_spec(c, stated("div")) == []
    git("commit", "-qam", "law stated")
    assert bridge.check_spec(c, stated("div")) == []
    assert "sha256 differs" in " ".join(bridge.check_spec(c, stated("vllm")))
    assert "sha256 differs" in " ".join(bridge.check_spec(c, stated("div", params={"K": 1})))


def _per_tensor_vllm_capture(tmp_path, cap, spec, *, inverse: bool, fmt: int = 2):
    """A per-tensor input capture under vllm whose scale does not give back the run's
    reciprocal: ``fl32(127 / fl32(s * 127)) != fl32(127 / absmax)`` for this absmax."""
    sp = parse({**spec.raw, "quant": {"input": {"scale": "per_tensor_absmax"},
                                      "weight": spec.raw["quant"]["weight"],
                                      "law": "vllm"}})
    n = cap.samples
    x = np.array(cap.arrays["input"], dtype=np.float32)
    sharedspec = pytest.importorskip("torch_model_injector.sharedspec")
    # every absmax in [8, 16): the first whose reciprocal rebuilt from its scale differs
    a = (np.arange(1 << 23, 1 << 24, dtype=np.float64) * 2.0 ** -20).astype(np.float32)
    rebuilt = sharedspec.inverse_of((sharedspec.scale_of(a, 127) * np.float32(127))
                                    .astype(np.float32), 127)
    differs = rebuilt != sharedspec.inverse_of(a, 127)
    assert 0.005 < differs.mean() < 0.01  # about 0.8 % of int8 scales
    amax = a[np.argmax(differs)]
    x = (x / np.abs(x).max() * amax).astype(np.float32)
    x[0, 0] = amax
    r = sharedspec.inverse_of(amax, 127)
    # put a code on the rounding boundary between the two reciprocals
    r_bad = sharedspec.inverse_of(np.float32(sharedspec.scale_of(amax, 127) * np.float32(127)),
                                  127)
    hit = None
    for k in range(1, 127):
        v = np.float32((k + 0.5) / np.float64(r))
        for _ in range(8):
            if np.round(v * r) != np.round(v * r_bad):
                hit = v
                break
            v = np.nextafter(v, np.float32(0))
        if hit is not None:
            break
    assert hit is not None and hit < amax
    x[0, 1] = hit
    ints, s = sharedspec.quantize_array(x, sp.input, scale=np.float32([sharedspec.scale_of(
        amax, 127)]), inverse=np.float32([r]))
    arrays = {k: np.array(v) for k, v in cap.arrays.items()}
    arrays["input"] = x
    arrays["input_int"] = ints
    arrays["input_scale"] = np.full(n, s.reshape(-1)[0], np.float32)
    if inverse:
        arrays["input_inverse"] = np.full(n, r, np.float32)
    stem = _copy(tmp_path)
    man = json.loads(stem.with_name("c.capture.json").read_text())
    man["format"] = fmt
    man["arrays"] = {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()}
    man.pop("spec", None)
    _rewrite(stem, arrays=arrays, manifest=man)
    return bridge.load(stem), sp


def test_capture_format_2_stores_the_reciprocal(tmp_path, cap, spec):
    """Per-tensor input under vllm: the capture stores input_scale, and the reciprocal
    rebuilt from it is not always the run's (99.2 % of int8 scales); format 2 stores the
    run's (``input_inverse``) and the checker uses it."""
    c2, sp = _per_tensor_vllm_capture(tmp_path, cap, spec, inverse=True)
    rep = bridge.check(c2, sp)
    assert "input_inverse" in rep["checked"] and rep["law"] == "vllm"
    (tmp_path / "old").mkdir()
    c1, _ = _per_tensor_vllm_capture(tmp_path / "old", cap, spec, inverse=False, fmt=1)
    with pytest.raises(bridge.QuantMismatch, match=r"reciprocal: input_int: \d+ of 22528 "
                       r"differ; first at \[0, 1\]"):
        bridge.check(c1, sp)  # format 1: rebuilt from the scale, the boundary code off


def test_the_other_law_hint_uses_the_captures_reciprocal(tmp_path, cap, spec):
    """A format-2 per-tensor vllm capture checked against a div spec: the hint that the
    integers follow law 'vllm' must try that law with the capture's own reciprocal
    (``input_inverse``), not one rebuilt from the scale (which misses the boundary code
    the capture was built to hold; before the fix the hint was dropped)."""
    c2, sp = _per_tensor_vllm_capture(tmp_path, cap, spec, inverse=True)
    assert bridge.check(c2, sp)["law"] == "vllm"
    div = parse({**sp.raw, "quant": {**sp.raw["quant"], "law": "div"}})
    with pytest.raises(bridge.QuantMismatch, match="they follow law 'vllm'"):
        bridge.check(c2, div)


def test_the_hardware_side_degenerate_range_is_the_injectors(spec):
    """``0 < absmax < 127 / FLT_MAX``: fl32(127 / absmax) is +inf; the law's codes are the
    signs times 127 and 0 for a zero (vLLM's cvt.rni.sat: NaN -> 0, inf saturates). The
    bridge computes through the shared arithmetic, so it gives the same, without an
    overflow or invalid-value warning (before: NaN cast to int8, platform-defined)."""
    vllm = parse({**spec.raw, "quant": {**spec.raw["quant"], "law": "vllm"}})
    x = np.float32([[3.0e-37, 1.5e-37, 0.0, -0.75e-37]])
    with np.errstate(over="raise", invalid="raise"):
        q = bridge.quantize({"input": x}, vllm)
    assert q["input_int"].tolist() == [[127, 127, 0, -127]]
    assert q["input_scale"].tolist() == [float(np.float32(3.0e-37) / np.float32(127))]


@pytest.mark.parametrize("law", ["vllm", "div"])
def test_a_non_finite_capture_is_refused_as_a_bridge_error(spec, law):
    """A NaN in a capture's input makes no code under either law (the shared arithmetic
    refuses it); the bridge says so as a BridgeError naming the operand (before: under
    vllm a NaN row quantized to codes of 0, under div NaN was cast to int8)."""
    sp = parse({**spec.raw, "quant": {**spec.raw["quant"], "law": law}})
    x = np.float32([[0.5, np.nan, 0.0, -0.25]])
    with pytest.raises(bridge.BridgeError, match="input: an operand is not finite"):
        bridge.quantize({"input": x}, sp)


def test_replay_quantize_keeps_the_specs_law():
    """``harness.replay.capture.quantize(arrays, spec)`` with a spec that pins
    ``"law": "div"`` quantizes by division; before the fix ``study_spec`` dropped the law
    and the replay ran the default (vllm). Expected codes written out here in float32."""
    from agentsparse.harness.replay import capture as rcap

    x = np.float32([[1.0000001, 0.0118110245, 0.0, -1.0]])
    w = np.float32([[1.0, 0.5, 0.25, 0.125]])
    amax = np.abs(x).max(-1, keepdims=True)
    s = (amax / np.float32(127)).astype(np.float32)
    want_div = np.clip(np.round((x / s).astype(np.float32)), -127, 127).astype(int)
    r = (np.float32(127) / amax).astype(np.float32)
    want_vllm = np.clip(np.round((x * r).astype(np.float32)), -127, 127).astype(int)
    assert not np.array_equal(want_div, want_vllm)  # the row sits on a boundary
    pinned = {"quant": {"law": "div"}}
    assert rcap.study_spec(pinned).law == "div"
    assert rcap.quantize({"input": x, "weight": w}, pinned)["x"].tolist() == want_div.tolist()
    vllm = {"quant": {"law": "vllm"}}
    assert rcap.quantize({"input": x, "weight": w}, vllm)["x"].tolist() == want_vllm.tolist()
    assert rcap.study_spec(None).law == "vllm"  # no law stated: the default


def test_capture_formats_read(tmp_path, cap):
    assert bridge.load(CAP).manifest["format"] == 1  # format 1 still reads
    stem = _copy(tmp_path)
    man = json.loads(stem.with_name("c.capture.json").read_text())
    for fmt, ok in ((2, True), (3, False)):
        man["format"] = fmt
        _rewrite(stem, manifest=man)
        if ok:
            assert bridge.load(stem).manifest["format"] == 2
        else:
            with pytest.raises(bridge.BridgeError, match="format 3 unsupported"):
                bridge.load(stem)
    arrays = dict(cap.arrays)
    arrays["input_inverse"] = np.ones(cap.samples + 1, np.float32)
    man["format"] = 2
    man["arrays"]["input_inverse"] = {"shape": [cap.samples + 1], "dtype": "float32"}
    _rewrite(stem, arrays=arrays, manifest=man)
    with pytest.raises(bridge.BridgeError, match="input_inverse: .* rows"):
        bridge.load(stem)


def test_per_row_reciprocal_is_checked(tmp_path, cap, spec):
    sp = parse({**spec.raw, "quant": {**spec.raw["quant"], "law": "vllm"}})
    arrays = dict(cap.arrays)
    arrays.update(bridge.quantize({"input": cap.arrays["input"]}, sp,
                                  scale_rounding="reciprocal"))
    sharedspec = pytest.importorskip("torch_model_injector.sharedspec")
    inv = sharedspec.inverse_of(np.abs(cap.arrays["input"]).max(-1), 127)
    arrays["input_inverse"] = inv
    stem = _copy(tmp_path)
    man = json.loads(stem.with_name("c.capture.json").read_text())
    man["format"] = 2
    man["arrays"] = {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in arrays.items()}
    _rewrite(stem, arrays=arrays, manifest=man)
    assert "input_inverse" in bridge.check(bridge.load(stem), sp)["checked"]
    arrays["input_inverse"] = (inv * np.float32(1.0000001)).astype(np.float32)
    _rewrite(stem, arrays=arrays)
    with pytest.raises(bridge.QuantMismatch, match="input_inverse"):
        bridge.check(bridge.load(stem), sp)


def test_per_tensor_needs_the_capture_scale():
    sp = parse({"format": 1, "quant": {"input": {"scale": "per_tensor_absmax"},
                                       "weight": {"scale": "per_row_absmax"}}})
    x = np.ones((2, 3), np.float32)
    with pytest.raises(bridge.BridgeError, match="per_tensor_absmax spans"):
        bridge.quantize({"input": x}, sp)
    got = bridge.quantize({"input": x}, sp, scales={"input": np.float32([0.5])})
    assert got["input_int"].tolist() == [[2, 2, 2], [2, 2, 2]]


# ── spec ────────────────────────────────────────────────────────────────────────────────


def test_spec_parse_rules(spec):
    assert spec.params == {"K": 704, "N_IN": 5632}
    assert spec.describe() == "input int8 per_row_absmax, weight int8 per_row_absmax, cell exact"
    bad = [({"format": 1, "policy": "x"}, "not a shared specification"),
           ({"format": 2}, "format 2"),
           ({"format": 1, "quant": {"input": {"scale": "per_row_absmax"}}}, "exactly"),
           ({"format": 1, "quant": {"input": {"bits": 8}, "weight": {}}}, "unsupported keys"),
           ({"format": 1, "quant": {"input": {"dtype": "int32"}, "weight": {}}}, "int2..int16")]
    for raw, needle in bad:
        with pytest.raises(bridge.BridgeError, match=needle):
            parse(raw)


def test_spec_of_study(tmp_path):
    (tmp_path / "study.toml").write_text('[study]\nname = "s"\ntop = "t"\n')
    assert bridge.spec(tmp_path) is None
    shutil.copy(SPEC, tmp_path / "spec.json")
    (tmp_path / "model").mkdir()
    assert bridge.spec(tmp_path / "model").params["K"] == 704


def test_check_spec(cap, spec):
    assert bridge.check_spec(cap, spec) == []
    other = parse({**spec.raw, "params": {"K": 128}})
    assert bridge.check_spec(cap, other) == [
        "policy topk_activation k=704 != study params K=128"]
    assert bridge.check_spec(cap, other, policy=False) == []
    per_tensor = parse({**spec.raw, "quant": {**spec.raw["quant"],
                                              "input": {"scale": "per_tensor_absmax"}}})
    assert "numerics" in bridge.check_spec(cap, per_tensor)[0]


# ── slice ───────────────────────────────────────────────────────────────────────────────


def test_slice_drops_what_no_longer_applies(tmp_path, cap, spec):
    stem = bridge.slice_capture(cap, tmp_path, columns=64, rows=2)
    s = bridge.load(stem)
    assert stem.name == "l10_subset.in64_rows2"
    assert sorted(s.arrays) == ["input", "position", "weight"]
    assert s.arrays["weight"].shape == (2, 64) and s.policy is None
    assert s.manifest["derived"]["original_policy"]["config"] == {"k": 704}
    q = bridge.quantize(s.arrays, spec)
    assert np.abs(q["input_int"]).max(axis=1).tolist() == [127] * 4
    with pytest.raises(bridge.BridgeError, match="columns must be"):
        bridge.slice_capture(cap, tmp_path, columns=0)


# ── replay ──────────────────────────────────────────────────────────────────────────────


def test_request_and_choose(monkeypatch):
    monkeypatch.delenv(replay.ENV, raising=False)
    assert replay.request() is None
    monkeypatch.setenv(replay.ENV, str(CAP))
    monkeypatch.setenv(replay.ENV_VECTORS, "2")
    monkeypatch.setenv(replay.ENV_SEED, "3")
    req = replay.request()
    assert req == replay.Request(str(CAP), 2, 3)
    idx = replay.choose(50, 5, 7)
    assert idx.tolist() == sorted(idx.tolist()) and len(set(idx.tolist())) == 5
    assert np.array_equal(idx, replay.choose(50, 5, 7))
    assert replay.choose(4, 10, 0).tolist() == [0, 1, 2, 3]
    monkeypatch.setenv(replay.ENV_VECTORS, "x")
    with pytest.raises(bridge.BridgeError, match="must be integers"):
        replay.request()


def test_open_replay_subsamples_and_restricts(spec):
    rp = replay.open_replay(CAP, vectors=2, seed=1, spec=spec, rows=3)
    assert len(rp) == 2 and rp.quant["rounding"] == "reciprocal"
    assert rp.workload == "TinyLlama/TinyLlama-1.1B-Chat-v1.0:l10_subset:2vec:seed1"
    assert rp["weight_int"].shape == (3, 5632) and rp["output_int"].shape == (2, 3)
    vecs = list(rp)
    assert [v["index"] for v in vecs] == rp.indices.tolist()
    assert np.array_equal(vecs[0]["input_int"], bridge.load(CAP).arrays["input_int"][rp.indices[0]])
    full = replay.open_replay(CAP, spec=spec)
    assert full.workload.endswith(":4vec") and full.seed is None


def test_open_replay_refuses_other_numerics(spec):
    other = parse({**spec.raw, "quant": {**spec.raw["quant"],
                                         "weight": {"dtype": "int4", "scale": "per_row_absmax"}}})
    with pytest.raises(bridge.BridgeError, match="different numerics"):
        replay.open_replay(CAP, spec=other)


def test_tb_helper(monkeypatch, tmp_path):
    from agentsparse.bridge.tb import replay_vectors

    monkeypatch.delenv(replay.ENV, raising=False)
    assert replay_vectors() is None
    monkeypatch.setenv(replay.ENV, str(CAP))
    monkeypatch.chdir(tmp_path)  # no study here: the capture's own integers, unchecked
    rp = replay_vectors(rows=2, n_in=5632)
    assert rp is not None and rp["weight_int"].shape == (2, 5632)
    assert "unchecked" in rp.quant["note"]
    with pytest.raises(bridge.BridgeError, match="--set N_IN=5632"):
        replay_vectors(n_in=1024)


# ── agreement ───────────────────────────────────────────────────────────────────────────


def _low_index(x, k):
    return np.argsort(-np.abs(x.astype(np.int64)), kind="stable")[:k]


def _high_index(x, k):  # a different, also deterministic, tie rule
    a = np.abs(x.astype(np.int64))
    return (len(a) - 1 - np.argsort(-a[::-1], kind="stable"))[:k]


def _agree(rule, monkeypatch, tmp_path) -> tuple[int, dict]:
    monkeypatch.setenv(replay.ENV, str(CAP))
    monkeypatch.setenv(agreement.ENV_REPORT, str(tmp_path / "report.json"))
    monkeypatch.chdir(tmp_path)
    rp, res = agreement.start({"K": 704, "N_OUT": 4}, tie_rule="test", rows=4)
    w = rp["weight_int"].astype(np.int64)
    for vec in rp:
        res.vector()
        x = vec["input_int"].astype(np.int64)
        sel = rule(x, 704)
        xm = np.zeros_like(x)
        xm[sel] = x[sel]
        res.selection(vec["index"], sel, vec["selected"], x)
        res.values(vec["index"], "output_int", w @ xm, vec["output_int"])
    code = agreement.finish(res)
    return code, json.loads((tmp_path / "report.json").read_text())


def test_agreement_low_index_matches_capture(monkeypatch, tmp_path):
    code, rep = _agree(_low_index, monkeypatch, tmp_path)
    assert code == 0 and rep["agree"] and rep["vectors"] == 4 and rep["mismatches"] == 0
    assert rep["tied_vectors"] == 4  # every captured vector ties at the k=704 boundary


def test_agreement_other_tie_rule_is_tie_only(monkeypatch, tmp_path, capsys):
    code, rep = _agree(_high_index, monkeypatch, tmp_path)
    assert code == 1 and not rep["agree"] and rep["mismatches"] == 4
    assert rep["checks"]["selected"] == {"compared": 4, "mismatches": 4, "tie_only": 4}
    assert "tie-only" in capsys.readouterr().out


def test_agreement_flags_point_params(monkeypatch, tmp_path):
    monkeypatch.setenv(replay.ENV, str(CAP))
    monkeypatch.chdir(tmp_path)
    _, res = agreement.start({"K": 128}, tie_rule="t")
    assert res.problems == ["capture policy topk_activation k=704 but this point has K=128"]


def test_agreement_skips(monkeypatch, tmp_path, cap):
    monkeypatch.setenv(agreement.ENV_REPORT, str(tmp_path / "r.json"))
    monkeypatch.delenv(replay.ENV, raising=False)
    assert agreement.start({}, tie_rule="t") == (None, None)
    assert json.loads((tmp_path / "r.json").read_text())["status"] == "skip"
    stem = bridge.slice_capture(cap, tmp_path, columns=8)
    monkeypatch.setenv(replay.ENV, str(stem))
    monkeypatch.chdir(tmp_path)
    assert agreement.start({}, tie_rule="t") == (None, None)
    assert "no policy reference" in json.loads((tmp_path / "r.json").read_text())["reason"]


def test_boundary():
    x = np.array([5, -3, 3, 3, 1, 0])
    assert agreement.boundary(x, 2) == {"magnitude": 3, "candidates": 3, "slots": 1}
    assert agreement.boundary(x, 6)["candidates"] == 0


def test_template_is_shipped():
    tpl = Path(agreement.__file__).parent / "data" / "check_agreement.py"
    text = tpl.read_text()
    assert "agreement.start(" in text and "agreement.finish(res)" in text
