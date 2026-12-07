"""A unit that writes its resident memory: what it wrote is in the session's resident
tensor after the call on every backend, as in card memory, so the next call (the writer's
own, or a reader unit's in another session on the same memory) reads the written image
(``runtime/session.py``, module doc; ``CallPlan.writes``).

Test unit: ``tests/data/op_kv_strb`` (appends whole or masked beats into its image; a read
frame sums beats). The reader of another session is the plain reader ``op_rd_probe``
(XOR of the beats it reads)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from agentsparse import runtime
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.operator import fastsim, units
from agentsparse.harness.operator.model import rd_probe as rp

DATA = Path(__file__).parent / "data"
STRB_SRC = DATA / "op_kv_strb" / "op_kv_strb.sv"
FAST, WHY = fastsim.available()
COCOTB, WHY_C = cocotb_run.available()
needs_fast = pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY}")
needs_cocotb = pytest.mark.skipif(not COCOTB, reason=f"cocotb absent: {WHY_C}")

sys.path.insert(0, str(DATA / "op_kv_strb"))
import kv_strb_model as ksm  # noqa: E402

BB = ksm.BB
N_BEATS = 64


def _unit(resident=ksm.golden_resident) -> units.OperatorUnit:
    sig = {"unit": "op_kv_strb", "golden": "kv_strb_model:golden",
           "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "uint8",
                         "shape": ["frames", 2 * BB], "layout": "row"},
                        {"name": "img", "role": "resident", "opnd": 1, "dtype": "uint8",
                         "shape": ["n"], "layout": "row"}],
           "out": {"name": "y", "role": "out", "dtype": "uint8", "shape": ["frames", BB],
                   "layout": "row"}}
    u = units.OperatorUnit(name="op_kv_strb", signature=sig, golden=ksm.golden,
                           param_defaults={}, cfg_user=lambda up, sp, present: 0,
                           sources=[STRB_SRC], golden_resident=resident)
    units.register(u)
    return u


def _calls(seed: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The image, a writing call (three appends, one masked) and a reading call (the
    appended beats summed)."""
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 256, N_BEATS * BB, dtype=np.uint8)
    w = np.stack([ksm.frame(0, 40 + k, data=rng.integers(0, 256, BB, dtype=np.uint8).tobytes(),
                            strb=(0x00FF00FF << k) if k == 1 else None) for k in range(3)])
    r = np.stack([ksm.frame(1, 40, 3), ksm.frame(1, 41, 1)])
    return img, w, r


def _writer_then_reader(backend: str, tmp: Path | None, **opts) -> dict:
    u = _unit()
    img, w, r = _calls()
    after = ksm.run(w, img)[1]  # the image the writing call leaves
    kw = dict(opts, **({"build_dir": tmp / "w"} if tmp is not None else {}))
    with runtime.open(backend, u, **kw) as sess:
        t = sess.to(img, name="img")
        assert sess.writes
        sess.call(w, t)
        held = t.cpu()
        y = sess.call(r, t)  # the writer's own next call reads what it wrote
        rd_kw = dict(opts, **({"build_dir": tmp / "r"} if tmp is not None else {}))
        with runtime.open(backend, "op_rd_probe", **rd_kw) as rd:  # another session
            probe = rp.sequential(N_BEATS * BB, beats=16)[None, :]
            z = rd.call(probe, t)
    return {"after": after, "held": held, "y": y, "want_y": ksm.run(r, after)[0],
            "stale_y": ksm.run(r, img)[0], "z": z, "want_z": rp.rd_probe(probe, after)}


def _check(got: dict) -> None:
    assert np.array_equal(got["held"], got["after"])
    assert not np.array_equal(got["want_y"], got["stale_y"])  # the test can tell
    assert np.array_equal(got["y"], got["want_y"])
    assert np.array_equal(got["z"], got["want_z"])


def test_golden_backend_keeps_the_written_image():
    _check(_writer_then_reader("golden", None))


@needs_fast
@pytest.mark.sim
def test_fastsim_keeps_the_written_image(tmp_path):
    _check(_writer_then_reader("fastsim", tmp_path))


@needs_cocotb
@pytest.mark.sim
def test_cocotb_sim_keeps_the_written_image(tmp_path):
    _check(_writer_then_reader("sim", tmp_path))


@needs_fast
@pytest.mark.sim
def test_engines_keep_each_engines_written_image(tmp_path):
    """Two engines, each with its own image: frame f appends on engine f mod 2, so each
    image holds its own engine's appends; the next call's reads on each engine see them,
    on fastsim and on the golden backend alike."""
    u = _unit()
    rng = np.random.default_rng(3)
    imgs = [rng.integers(0, 256, N_BEATS * BB, dtype=np.uint8) for _ in range(2)]
    w = np.stack([ksm.frame(0, 10 + k, data=rng.integers(0, 256, BB, dtype=np.uint8).tobytes(),
                            strb=0xFFFF0000 if k == 2 else None) for k in range(4)])
    r = np.stack([ksm.frame(1, 10, 4), ksm.frame(1, 10, 4)])
    after = [ksm.run(w[e::2], imgs[e])[1] for e in range(2)]
    want = np.stack([ksm.run(r[e:e + 1], after[e])[0][0] for e in range(2)])
    for backend, kw in (("fastsim", {"build_dir": tmp_path / "f"}), ("golden", {})):
        with runtime.open(backend, u, engines=2, **kw) as sess:
            t = sess.per_engine(imgs, name="img")
            sess.call(w, t)
            for e in range(2):
                assert np.array_equal(t.tensors[e].cpu(), after[e]), (backend, e)
            assert np.array_equal(sess.call(r, t), want), backend


@needs_fast
@pytest.mark.sim
def test_a_writer_runs_call_by_call_in_call_many(tmp_path):
    """call_many on fastsim batches independent calls; a writer's calls depend on each
    other, so they run one by one and the second sees the first one's appends."""
    u = _unit()
    img, w, r = _calls(seed=11)
    after = ksm.run(w, img)[1]
    with runtime.open("fastsim", u, build_dir=tmp_path) as sess:
        t = sess.to(img, name="img")
        out = sess.call_many([(w, t), (r, t)])
    assert np.array_equal(out[1], ksm.run(r, after)[0])


def test_a_writer_is_not_sampled():
    """sample_frames simulates some frames of a call: a writer's image afterwards would
    hold only those frames' writes, so it is refused."""
    from agentsparse.runtime.session import RuntimeCallError

    u = _unit()
    img, w, _ = _calls()
    with runtime.open("fastsim", u, sample_frames=1) as sess:
        t = sess.to(img)
        with pytest.raises(RuntimeCallError, match="no sample_frames"):
            sess.call(w, t)


def test_which_units_write():
    from agentsparse.runtime.session import unit_writes

    assert unit_writes(_unit())
    assert unit_writes(_unit(resident=None))  # its RTL declares the write port
    assert not unit_writes(units.get("op_dense_small"))
    assert not unit_writes(units.get("op_rd_probe"))


@needs_fast
@pytest.mark.sim
def test_the_card_scenario_on_fastsim(tmp_path):
    """tests/test_card_write_port.py's scenario (read-back whole and unaligned, the next
    call, a host partial write beside the unit's bytes) on fastsim: the test's own logic
    checked where it can run."""
    import kv_strb_scenario as sc

    u = sc.unit(sources=[STRB_SRC])
    with runtime.open("fastsim", u, build_dir=tmp_path) as sess:
        out = sc.run_scenario(sess)
    assert out["bytes_checked"] == sc.N_BEATS * sc.BB + 2 * sc.BB - 7
