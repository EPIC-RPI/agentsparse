"""The runtime session's call path for engine arrays (harness/operator/engines.py): engine
k's resident operands on HBM[pcs[k]], every engine's operand table written, frame f on
engine f mod N, the output in input order; proven on fastsim with the frame starter at 2
and 4 engines against the engine simulator of the shell (``engine_sim``), cycle for
cycle."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agentsparse import runtime
from agentsparse.harness.operator import engine_sim, engines, fastsim, starter, units
from agentsparse.runtime import session as rt_session
from agentsparse.runtime.hostmem import CHANNEL_BYTES, SHARED

FAST, WHY = fastsim.available()
needs_fast = pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY}")


def _frame_study(tmp: Path) -> Path:
    """A study as `asp new --harness operator` leaves it, then the frame starter (``qk``)."""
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
    starter.init(tmp, "qk", "frame")
    return tmp


@pytest.fixture(scope="module")
def qk(tmp_path_factory):
    root = _frame_study(tmp_path_factory.mktemp("eng_frame"))
    return f"{root}::qk", tmp_path_factory.mktemp("eng_build")


@pytest.mark.sim
@needs_fast
@pytest.mark.parametrize("n", [2, 4])
def test_session_on_an_engine_array_equals_the_engine_simulator(qk, n):
    ref, build = qk
    u = units.get(ref)
    w = engine_sim.workload(u, n, {"frames": 9, "n_pages": 12, "seed": 3})
    x, images = w["frames"], [im[0] for im in w["images"]]
    want = engine_sim.run(u, n, x, [[im] for im in images], build_dir=build / f"es{n}")
    assert want["bit_exact"], want
    SHARED.reset()  # the session's tensors at the engine simulator's addresses
    with runtime.open("fastsim", ref, engines=n, build_dir=build / f"rt{n}") as s:
        assert s.engines == {"n": n, "pcs": [8 + k for k in range(n)]}
        y = s.call(x, images)  # one key image per engine, staged on its channel
        c = s.counters()
        gold = engines.per_engine_golden(u.golden, x, [[im] for im in images], n,
                                         **u.params())
        assert np.array_equal(y, gold)
        assert c["counters"]["busy_cycles"] == want["busy_cycles"]
        per = engines.decode_counters(c["counters"], n)
        assert [e["res_beats_delivered"] for e in per] == \
            [e["res_beats_delivered"] for e in want["engines"]]
        # card tensors per engine, the same image everywhere: replicate, cached plan
        t = s.replicate(images[0], name="k")
        assert [b.channel for b in t.tensors] == [8 + k for k in range(n)]
        y1 = s.call(x, t)
        y2 = s.call(x, t)
        same = engines.per_engine_golden(u.golden, x, [[images[0]]] * n, n, **u.params())
        assert np.array_equal(y1, same) and np.array_equal(y2, same)
        # a frame's result depends on its engine's image: per-engine images matter
        assert not np.array_equal(y, y1)


def test_engine_operands_are_checked(qk, tmp_path):
    ref, _ = qk
    u = units.get(ref)
    w = engine_sim.workload(u, 2, {"frames": 3, "n_pages": 4, "seed": 1})
    x, img = w["frames"], w["images"][0][0]
    s = runtime.open("golden", ref)
    try:
        with pytest.raises(rt_session.RuntimeCallError, match="not an engine array"):
            s.replicate(img)
        with pytest.raises(rt_session.RuntimeCallError, match="engine array"):
            s.call(x, [img, img])
    finally:
        s.close()
    s = runtime.open("golden", ref)
    s.engines = {"n": 2, "pcs": [8, 9]}  # as a backend with an engine array sets it
    try:
        wrong = s.to(img, channel=4)
        with pytest.raises(rt_session.RuntimeCallError, match="reads HBM\\[9\\] only"):
            s.call(x, [s.to(img, channel=8), wrong])
        with pytest.raises(rt_session.RuntimeCallError, match="one per engine"):
            s.call(x, wrong)
        with pytest.raises(rt_session.RuntimeCallError, match="2 engines, 3 values"):
            s.call(x, [img, img, img])
        y = s.call(x, s.per_engine([img, img[::-1].copy()]))  # golden: per engine
        g = engines.per_engine_golden(u.golden, x, [[img], [img[::-1].copy()]], 2,
                                      **u.params())
        assert np.array_equal(y, g)
        s.check_fit([(x, [img, img])])
        big = rt_session.ShapeOnly((CHANNEL_BYTES + 1,), img.dtype)
        if len(u.operands[1]["shape"]) == 2:
            big = rt_session.ShapeOnly((CHANNEL_BYTES // img.shape[1] + 1, img.shape[1]),
                                       img.dtype)
        with pytest.raises(rt_session.RuntimeCallError, match="channel 9"):
            s.check_fit([(x, [img, big])])
    finally:
        s.close()


@pytest.mark.sim
@needs_fast
def test_a_least_loaded_array_takes_one_image_for_every_engine(qk, tmp_path):
    """Least-loaded dispatch runs a frame on any engine: the session refuses one image per
    engine and runs a replicated one (a host array, or sess.replicate)."""
    ref, _ = qk
    u = units.get(ref)
    w = engine_sim.workload(u, 2, {"frames": 7, "n_pages": 12, "seed": 5}, same=True)
    x, img = w["frames"], w["images"][0][0]
    SHARED.reset()
    with runtime.open("fastsim", ref, engines={"n": 2, "dispatch": "least-loaded"},
                      build_dir=tmp_path) as s:
        assert s.engines["dispatch"] == "least-loaded"
        with pytest.raises(rt_session.RuntimeCallError, match="same image"):
            s.per_engine([img, img])
        with pytest.raises(rt_session.RuntimeCallError, match="same image"):
            s.call(x, [img, img])
        gold = np.asarray(u.golden(x, img, **u.params()))
        assert np.array_equal(s.call(x, img), gold)
        assert np.array_equal(s.call(x, s.replicate(img, name="k")), gold)
