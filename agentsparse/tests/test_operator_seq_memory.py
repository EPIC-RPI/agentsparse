"""Sequencer programs on fastsim and the golden walk: two op_rd_probe
engines on one DDR bank read slower than one on each bank, as outside programs (the
program build had no shared bank); a writer's image reaches the later calls of the golden
program walk."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from agentsparse import runtime
from agentsparse.harness.operator import engine_sim, fastsim
from agentsparse.harness.operator.model import rd_probe as rp

FAST, WHY = fastsim.available()
needs_fast = pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY}")

UNITS = ["op_passthrough", "op_dense_small", "op_rd_probe"]


def _prog(pcs, tmp):
    rng = np.random.default_rng(0)
    span = 1 << 16
    s = runtime.open("golden", "op_rd_probe", engines={"n": 2, "pcs": pcs})
    imgs = [rng.integers(0, 256, span, dtype=np.uint8) for _ in pcs]
    t = s.per_engine(imgs, name="img")
    x = np.stack([rp.sequential(span, beats=4)] * 2)
    with s.program() as prog:
        s.call(x, t)
    prog.compile(units=UNITS)
    g = prog.golden()
    out = prog.run_fastsim("host", build_dir=tmp, engines={"op_rd_probe": {"n": 2, "pcs": pcs}})
    assert out["ok"], out.get("log_tail")
    assert out["regions"] == g["regions"]
    ref = engine_sim.run("op_rd_probe", 2, x, [[i] for i in imgs], pcs=pcs,
                         build_dir=tmp / "es", checked=False, properties=False)
    s.close()
    return out["timeline"]["calls"][0]["unit_cycles"], ref["busy_cycles"]


@needs_fast
@pytest.mark.sim
def test_shared_bank_in_a_program(tmp_path):
    shared, ref_shared = _prog([32, 32], tmp_path / "a")
    split, ref_split = _prog([32, 33], tmp_path / "b")
    assert shared > 1.5 * split
    assert abs(shared / ref_shared - 1) < 0.05 and abs(split / ref_split - 1) < 0.05


def test_golden_program_keeps_a_writers_image():
    """The golden program walk: a writer's call (op_kv_strb appends) then a read of the
    same beats, as one program, equals the two calls made one by one on the golden backend
    (where writes persist since WP2)."""
    import sys

    sys.path.insert(0, str(Path(__file__).parent / "data" / "op_kv_strb"))
    import kv_strb_model as ksm
    import kv_strb_scenario as sc

    u = sc.unit(sources=[])
    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, 64 * ksm.BB, dtype=np.uint8)
    w = np.stack([ksm.frame(0, 9 + k, data=rng.integers(0, 256, ksm.BB, dtype=np.uint8).tobytes())
                  for k in range(3)])
    r = np.stack([ksm.frame(1, 9, 3)])
    s = runtime.open("golden", u)
    t = s.to(img, name="img")
    with s.program() as prog:
        s.call(w, t)
        s.call(r, t)
    prog.compile(units=["op_passthrough", "op_dense_small", "op_kv_strb"])
    g = prog.golden()
    after = ksm.run(w, img)[1]
    assert g["regions"][1] == ksm.run(r, after)[0].tobytes()
    s.close()
