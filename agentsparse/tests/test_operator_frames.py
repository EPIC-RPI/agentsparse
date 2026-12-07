"""The study-level operator harness (2026-11-22): the frame starter, units
registered from a study (``"<study>::<unit>"``, a bitstream's ``study_units``, descriptor
checks, cfg_user from a CSR map), operator-frame captures (``bridge.opframes``: write,
read, validate, golden check), per-frame results, the ``harness`` regress step and
partial writes of card tensors. The end-to-end test (template -> frame starter -> regress
through the kernel on fastsim) is marked ``hardware``."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from agentsparse import results, runtime
from agentsparse import study as study_mod
from agentsparse.bridge import opframes
from agentsparse.bridge.errors import BridgeError
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.memory_path.fpga import build as mp_build
from agentsparse.harness.operator import cli as op_cli
from agentsparse.harness.operator import regress as op_regress
from agentsparse.harness.operator import starter, units
from agentsparse.harness.operator.fpga import build as op_build
from agentsparse.runtime import card as rt_card
from agentsparse.runtime import session as rt_session

AVAILABLE, WHY = cocotb_run.available()


def _template_study(tmp: Path) -> Path:
    """A study as `asp new --harness operator` leaves it (the worked example present)."""
    for rel in starter.WORKED_EXAMPLE:
        (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp / rel).write_text("// worked example\n")
    (tmp / "model" / "config.py").write_text('PARAMS = {"DATA_W": 16}\n')
    (tmp / "hw" / "rtl" / "gen").mkdir(parents=True, exist_ok=True)
    (tmp / "walkthrough.md").write_text("# Walkthrough\n\n## sparsify_unit\n")
    (tmp / "study.toml").write_text('[study]\nname = "toy"\ntop = "sparsify_unit"\n\n'
                                    '[harness]\nname = "operator"\n'
                                    'baseline = "op_passthrough"\n\n'
                                    '[style]\nmax_module_statements = 120\nwaivers = []\n')
    return tmp


@pytest.fixture(scope="module")
def frame_study(tmp_path_factory):
    root = _template_study(tmp_path_factory.mktemp("frame"))
    out = starter.init(root, "qk", "frame")
    assert out["starter"] == "frame"
    assert not (root / "hw" / "fv" / "sparsify_unit_props.sv").exists()
    return root


def test_frame_starter_writes_a_complete_unit(frame_study):
    root = frame_study
    for rel in ("hw/rtl/qk.sv", "hw/rtl/qk_front.sv", "hw/rtl/qk_fetch.sv", "hw/rtl/qk_acc.sv",
                "hw/fv/qk_props.sv", "hw/fv/qk_acc_props.sv", "model/qk.py", "model/test_qk.py",
                "model/make_capture.py", "tb/qk_acc/test_qk_acc.py", "harness_points.json",
                "captures/qk_tiny_attn.frames.json", "captures/qk_random.npz"):
        assert (root / rel).is_file(), rel
    assert "fdot" not in (root / "hw" / "rtl" / "qk_acc.sv").read_text()
    st = study_mod.load(root)
    assert st.top == "qk" and st.baseline_params == {"DENSE": 1}
    assert not st.raw["style"]["waivers"]  # S14 and S15 pass without one
    walk = (root / "walkthrough.md").read_text()
    assert all(f"## {m}" in walk for m in ("qk", "qk_front", "qk_fetch", "qk_acc"))
    assert op_regress.planned(st)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                        "model"], cwd=root, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr


def test_study_unit_by_reference_and_descriptor(frame_study):
    u = units.get(f"{frame_study}::qk")
    assert u.name == "qk" and u.per_call == ("DENSE",) and u.info["PORTS"] == ("in", "res", "out")
    assert u.cfg_user({"DENSE": 1}, {}, set()) == 1 and u.descriptor.name == "qk.py"
    info = runtime.unit_info(f"{frame_study}::qk")
    assert info["study"] == str(frame_study) and info["CSR"] == {"DENSE": (0, 1)}
    reg = units.registration(u)
    assert reg["study"] == str(frame_study) and len(reg["sources_sha256"]) >= 4


def test_unit_found_through_a_bitstream_and_refused_when_changed(frame_study, tmp_path):
    u = units.from_study(frame_study, "qk")
    units._REGISTERED.pop("qk", None)
    xclbin = tmp_path / "op_krnl.xclbin"
    (tmp_path / "build.json").write_text(json.dumps(
        {"units": ["op_passthrough", "qk"], "study_units": {"qk": units.registration(u)}}))
    assert units.get("qk", xclbin=xclbin).name == "qk"
    units._REGISTERED.pop("qk", None)
    bad = json.loads((tmp_path / "build.json").read_text())
    bad["study_units"]["qk"]["descriptor_sha256"] = "0" * 64
    (tmp_path / "build.json").write_text(json.dumps(bad))
    with pytest.raises(KeyError, match="changed since"):
        units.get("qk", xclbin=xclbin)
    with pytest.raises(KeyError, match="<study dir>::<unit>"):
        units.get("no_such_unit")


def test_check_descriptor_and_csr_packing():
    sig = {"operands": [{"name": "x", "role": "stream", "dtype": "int8", "shape": ["frames", 64]}],
           "out": {}}
    assert units.check_descriptor(sig, {"PORTS": ("in", "out"), "FRAME": {"in_bytes": 64}}) == []
    probs = units.check_descriptor(sig, {"PORTS": ("in", "res", "dma"), "FRAME": {"in_bytes": 32},
                                         "CSR": {"A": (0, 4), "B": (3, 2), "C": (31, 2)}})
    assert len(probs) == 5, probs  # dma, res without resident, overlap, outside, in_bytes
    assert units.cfg_from_csr({"A": (0, 4), "B": (8, 2)})({"A": 0x1F, "B": 3}) == 0x30F


def test_prepare_records_soft_reset_and_study_units(frame_study, tmp_path):
    u = units.from_study(frame_study, "qk")
    prep = op_build.prepare(tmp_path / "b", units=["op_passthrough", "qk"],
                            extra_sources=u.sources, include_dirs=u.include_dirs,
                            soft_reset=True, study_units={"qk": units.registration(u)})
    b = json.loads((tmp_path / "b" / "build.json").read_text())
    assert b["soft_reset"] and b["study_units"]["qk"]["study"] == str(frame_study)
    assert any(s.endswith("op_soft_reset.sv") for s in prep["sources"])
    # the vendored spill register's include roots, added when the IP is staged
    assert any("third_party" in str(d) for d in mp_build.include_roots(prep))


def _signature():
    return {"unit": "toy", "golden": "x:y",
            "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "int8",
                          "shape": ["frames", 4], "layout": "row"},
                         {"name": "w", "role": "resident", "opnd": 1, "dtype": "int8",
                          "shape": ["n", 4], "layout": "row"}],
            "out": {"name": "y", "role": "out", "dtype": "int32", "shape": ["frames", 1],
                    "layout": "row"}}


def _toy_golden(x, w, **params):
    return (x.astype(np.int32) @ w.astype(np.int32).sum(axis=0))[:, None].astype(np.int32)


def test_capture_round_trip_validate_and_check(tmp_path):
    rng = np.random.default_rng(0)
    calls = []
    for k in range(2):
        x = rng.integers(-128, 128, (3, 4), dtype=np.int8)
        w = rng.integers(-128, 128, (5, 4), dtype=np.int8)
        calls.append({"stream": x, "resident": {"w": w}, "expected": _toy_golden(x, w),
                      "frames": [{"layer": k, "head": 0, "step": i,
                                  "reads": [{"operand": "w", "offset": 0, "bytes": 20}]}
                                 for i in range(3)]})
    calls[1]["frames"][2]["selected"] = [3, 1]  # JSON beside the numbers
    for i, f in enumerate(f for c in calls for f in c["frames"]):
        f["sigma"], f["requests"], f["call"] = 0.5 * i, 3, i // 2
        f["reads"].append({"operand": "w", "offset": 64 * i, "bytes": 4, "purpose": "meta"})
    calls.append({**calls[0], "frames": [dict(f) for f in calls[0]["frames"]]})  # same w
    m, a = opframes.write(tmp_path / "cap", unit="toy", signature=_signature(), params={},
                          calls=calls, provenance={"writer": "test"})
    cap = opframes.read(m)
    assert cap.n_frames == 9 and [c.first for c in cap.calls()] == [0, 3, 6]
    man = json.loads(m.read_text())
    assert man["calls"][0]["resident"] == man["calls"][2]["resident"]  # stored once
    assert "reads" not in man["frames"][0] and man["frame_values"] == ["requests", "sigma"]
    assert cap.call(1).frames[0]["layer"] == 1 and cap.call(0).useful_bytes == 3 * 24
    assert cap.call(1).frames[1]["sigma"] == 2.0 and cap.call(1).frames[2]["selected"] == [3, 1]
    assert cap.calls()[0].frames[2]["call"] == 1 and cap.values("requests").tolist() == [3] * 9
    tr = cap.reads(4)
    assert tr["purpose"] == ["", "meta"] and tr["offset"].tolist() == [0, 256]
    assert opframes.check(cap, _toy_golden) == []
    s = opframes.summary(cap)
    assert s["format"] == "operator-frames 1.0" and s["identity"]["layer"] == [0, 1]
    assert s["resident_arrays"] == 2 and s["reads"] == 18
    # a wrong expected row is found, named by its frame and identity
    arrays = dict(np.load(a))
    arrays["expected"] = arrays["expected"].copy()
    arrays["expected"][4, 0] += 1
    np.savez(a, **arrays)
    bad = opframes.check(opframes.read(m), _toy_golden)
    assert [b["frame"] for b in bad] == [4] and bad[0]["identity"]["step"] == 1
    assert bad[0]["identity"]["call"] == 2
    # structural problems are refused with every reason
    man = json.loads(m.read_text())
    man["calls"][1]["frames"] = [4, 6]
    man["version"] = "2.0"
    m.write_text(json.dumps(man))
    with pytest.raises(BridgeError, match="version 2.0"):
        opframes.read(m)
    man["version"] = "1.0"
    m.write_text(json.dumps(man))
    with pytest.raises(BridgeError, match="do not continue"):
        opframes.read(m)


def test_per_frame_from_a_timeline():
    y = np.arange(6).reshape(3, 2)
    ref = y.copy()
    exp = y.copy()
    exp[2, 1] = 99
    tl = [[100, 4, 64, 64, 30], [180, 8, 128, 128, 120], [260, 8, 128, 128, 200]]
    rows = op_cli.per_frame(tl, y, ref, exp, [{"layer": 2, "step": 7}] * 3, beat_bytes=32)
    assert [r["cycles"] for r in rows] == [100, 80, 80]
    assert [r["requests"] for r in rows] == [4, 4, 0]
    assert [r["bytes_read"] for r in rows] == [2048, 2048, 0]
    assert [r["latency_cycles"] for r in rows] == [70, 60, 60]
    assert [r["bit_exact"] for r in rows] == [True, True, False]
    assert rows[0]["identity"] == {"layer": 2, "step": 7}
    assert op_cli.per_frame(None, y, ref) == []


class _Rec(rt_session.Buffer):
    def sync_to_device(self, n=None, offset=None):
        self.syncs = [*getattr(self, "syncs", []), (n, offset)]


def test_partial_writes_move_only_their_bytes():
    s = runtime.open("golden", "op_dense_small", params={"N_IN": 64})
    real = s.backend.alloc if hasattr(s.backend, "alloc") else None

    def alloc(nbytes, channel):
        return _Rec(address=0x1000, channel=channel, nbytes=nbytes,
                    host=np.zeros(nbytes, dtype=np.uint8))

    s.backend.alloc = alloc
    try:
        kv = s.to(np.zeros((8, 2, 48), dtype=np.int8))  # rows of 48 bytes, padded to 64
        new = np.full((2, 2, 48), 7, dtype=np.int8)
        kv.write(new, at=5)
        assert kv._buf.syncs[-1] == (2 * 2 * 64, 5 * 2 * 64)
        got = kv.cpu()
        assert (got[5:7] == 7).all() and (got[:5] == 0).all() and (got[7:] == 0).all()
        b = s.to(np.zeros(16, dtype=np.int32))
        b.write(np.array([1, 2, 3], dtype=np.int32), at=13)
        assert b._buf.syncs[-1] == (12, 52) and b.cpu()[13:].tolist() == [1, 2, 3]
        w = s.to(np.zeros((32, 8), dtype=np.int8), layout="column")
        w.write(np.ones((32, 2), dtype=np.int8), at=6)
        assert w._buf.syncs[-1] == (64, 192) and w.cpu()[:, 6:].sum() == 64
        with pytest.raises(rt_session.RuntimeCallError, match="rows"):
            kv.write(np.zeros((2, 2, 47), dtype=np.int8), at=0)
        with pytest.raises(rt_session.RuntimeCallError, match="dtype"):
            b.write(np.zeros(1, dtype=np.int16), at=0)
    finally:
        if real is not None:
            s.backend.alloc = real
        s.close()


def test_card_sync_ranges():
    assert rt_card.sync_range(8192, 100) == (4096, 0)  # whole-buffer syncs: whole pages
    assert rt_card.sync_range(8192, 100, 0) == (100, 0)  # a partial write: exact
    assert rt_card.sync_range(8192, 64, 4000) == (64, 4000)
    with pytest.raises(rt_session.RuntimeCallError, match="outside"):
        rt_card.sync_range(8192, 400, 8000)


def test_regress_plans_the_harness_step_only_for_operator_studies(frame_study, tmp_path):
    from agentsparse.flow import regress

    run = regress.Run(frame_study, through="harness", record=False, echo=None)
    assert "harness" in run.planned()
    assert all(callable(run.step_function(n)) for n in run.planned())  # every step has code
    other = tmp_path / "o"
    (other / "model").mkdir(parents=True)
    (other / "model" / "config.py").write_text("PARAMS = {}\n")
    (other / "study.toml").write_text('[study]\nname = "o"\ntop = "t"\n\n[harness]\n'
                                      'name = "none"\nbaseline = "none"\n')
    (other / "harness_points.json").write_text("[]\n")
    names = regress.Run(other, through="harness", record=False, echo=None).planned()
    assert "harness" not in names and names[-1] == "prove"


@pytest.mark.hardware
def test_frame_starter_from_template_to_fastsim_records(tmp_path):
    """asp new -> asp harness init UNIT --starter frame -> asp regress --through harness:
    every step passes, the harness step runs random and captured frames through the whole
    kernel on fastsim with their dense baselines, and records each call and frame."""
    if not AVAILABLE:
        pytest.skip(f"simulator absent: {WHY}")
    from agentsparse.flow.new import NewError, template_dir
    from agentsparse.harness.operator import fastsim

    try:
        template_dir(None)
    except NewError as exc:
        pytest.skip(f"no study template: {exc}")
    if not fastsim.available()[0]:
        pytest.skip("fastsim unavailable")
    study = tmp_path / "s"

    def asp(*args):
        return subprocess.run([sys.executable, "-m", "agentsparse.cli", *args],
                              capture_output=True, text=True, timeout=3000)

    assert asp("new", str(study), "--flavor", "rtl", "--harness", "operator").returncode == 0
    r = asp("-C", str(study), "harness", "init", "attn", "--starter", "frame")
    assert r.returncode == 0, r.stdout + r.stderr
    subprocess.run(["git", "add", "-A"], cwd=study, check=True)
    subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "s"],
                   cwd=study, check=True)
    r = asp("-C", str(study), "regress", "--through", "harness")
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]
    assert "harness    ok" in r.stdout and "4 proven" in r.stdout
    rows = [x for x in results.load(study) if x["link"] == "behaviour"]
    frames = [x for x in rows if "frame" in x["params"]]
    assert len(rows) - len(frames) == 8 and len(frames) == 32
    assert all(x["ok"] for x in rows) and {x["role"] for x in frames} == {"candidate", "baseline"}
    assert any(x["params"].get("frame_model") == "tiny-numpy-attention" for x in frames)
