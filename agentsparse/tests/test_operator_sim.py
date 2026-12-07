"""Simulation tests of the operator harness (cocotb + Verilator): every module testbench,
the kernel (shell + both built-in units, three AXI ports on the calibrated HBM model,
protocol monitors on every port) through the runtime's ``sim`` backend, and the sim
backend catching a unit whose RTL disagrees with its golden model. Skipped cleanly when
the simulator is absent."""

import dataclasses

import numpy as np
import pytest

from agentsparse import runtime
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.operator import units
from agentsparse.harness.operator.model import config, csr, shell
from agentsparse.harness.operator.model import dense_small as ds
from agentsparse.harness.operator.sim.run import simulate
from agentsparse.harness.operator.tb import MODULES, run_module_tb

AVAILABLE, WHY = cocotb_run.available()
pytestmark = [pytest.mark.hardware,
              pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")]
P = config.params()


@pytest.mark.parametrize("module", MODULES)
def test_module_testbench(module, tmp_path):
    r = run_module_tb(module, tmp_path)
    assert r["ok"], r.get("log_tail") or r


@pytest.fixture(scope="module")
def sim_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("op_sim")


def test_kernel_calls_edge_cases(sim_dir):
    """Page-crossing weights with a bias on another channel, zero-frame calls, an output
    region smaller than the output (beats dropped, then a normal call), all judged by
    model/shell.py::judge, resident requests equal to the golden list."""
    rng = np.random.default_rng(2)
    out_base, mem, calls, checks = 0x2000_0000, [(0x2000_0000, bytes(65536))], [], []
    nxt = [0x0100_0000]

    def add(blob):
        addr = nxt[0]
        nxt[0] += (len(blob) // 4096 + 2) * 4096
        mem.append((addr, blob))
        return addr

    def call(ui, frames, fbytes, user, stream, ops, cap, expected, reqs):
        s = add(stream) if stream else 0
        calls.append({"regs": csr.call_registers(
            unit_index=ui, frames=frames, frame_bytes=fbytes, cfg_user=user,
            out_base=out_base, out_bytes=cap,
            operands=[(s, len(stream))] + ops + [(0, 0)] * (3 - len(ops))),
            "out_base": out_base, "out_bytes": cap})
        checks.append(shell.Call("u", frames, fbytes, user, stream, expected, cap, reqs))

    x = rng.integers(-128, 128, (7, 224), dtype=np.int8)
    call(0, 7, 224, 0, x.tobytes(), [], 65536, x.tobytes(), [])
    n = 256
    w = rng.integers(-128, 128, (32, n), dtype=np.int8)
    b = rng.integers(-2**30, 2**30, 32).astype(np.int32)
    wa, ba = 0x4000_0400, 0x5000_0040
    mem += [(wa, w.T.copy().tobytes()), (ba, b.tobytes())]
    x = rng.integers(-128, 128, (5, n), dtype=np.int8)
    call(1, 5, n, ds.cfg_user(n, True, P), x.tobytes(), [(wa, w.nbytes), (ba, 128)], 65536,
         ds.dense_small(x, w, b).astype("<i4").tobytes(), ds.requests(n, 5, True, wa, ba, P))
    call(1, 0, n, ds.cfg_user(n, False, P), b"", [(wa, w.nbytes), (0, 0)], 65536, b"", [])
    x = rng.integers(-128, 128, (2, n), dtype=np.int8)
    call(1, 2, n, ds.cfg_user(n, False, P), x.tobytes(), [(wa, w.nbytes), (0, 0)], 96,
         ds.dense_small(x, w).astype("<i4").tobytes(), ds.requests(n, 2, False, wa, 0, P))
    x = rng.integers(-128, 128, (3, 64), dtype=np.int8)
    call(0, 3, 64, 0, x.tobytes(), [], 65536, x.tobytes(), [])
    out = simulate(units=["op_passthrough", "op_dense_small"], mem=mem, calls=calls,
                   build_dir=sim_dir)
    assert out["ok"], out.get("verdict")
    for k, (r, c) in enumerate(zip(out["results"], checks, strict=True)):
        j = shell.judge(c, r, P, r["written"])
        assert j["bit_exact"], (k, j["mismatches"])
        assert r["ar_res"] == c.requests, k
    assert out["results"][3]["result"] == 256  # produced, of which 96 bytes written
    # res_active_cycles: the pass-through never uses the resident port; a dense call
    # uses it for at least every beat it reads and for less than the whole call (the
    # first input beat arrives before the first column is requested, the last output
    # leaves after the last column arrived)
    for k in (0, 4):
        assert out["results"][k]["counters"]["res_active_cycles"] == 0
    c = out["results"][1]["counters"]
    assert c["res_beats_delivered"] <= c["res_active_cycles"] < c["busy_cycles"]


def test_sim_backend_sampled_frames_and_chaining(sim_dir):
    rng = np.random.default_rng(3)
    w = rng.integers(-128, 128, (32, 96), dtype=np.int8)
    b = rng.integers(-2**20, 2**20, 32).astype(np.int32)
    x = rng.integers(-128, 128, (9, 96), dtype=np.int8)
    with runtime.open("sim", "op_dense_small", params={"N_IN": 96}, sample_frames=3,
                      build_dir=sim_dir / "rt") as s:
        wt, bt = s.load("w", w), s.to(b, name="b")
        assert np.array_equal(s.call(x, wt, bt), ds.dense_small(x, w, b))
        c = s.counters()
        assert len(c["frames_simulated"]) == 3 and c["bit_exact"] and c["kernel_s_simulated"]
        assert s.last_timing["kernel_s"] > 0
    with runtime.open("sim", "op_passthrough", params={"N": 64},
                      build_dir=sim_dir / "rt2") as s:
        x = rng.integers(-128, 128, (4, 64), dtype=np.int8)
        assert np.array_equal(s.call(s.call(x, out="card")), x)


def test_sim_two_units_chain(sim_dir):
    """A tensor written on the card by one unit's call is another unit's stream operand."""
    rng = np.random.default_rng(4)
    x = rng.integers(-128, 128, (3, 64), dtype=np.int8)
    w = rng.integers(-128, 128, (32, 64), dtype=np.int8)
    with runtime.open("sim", "op_passthrough", params={"N": 64},
                      build_dir=sim_dir / "rt4") as a, \
            runtime.open("sim", "op_dense_small", params={"N_IN": 64},
                         build_dir=sim_dir / "rt5") as b:
        t = a.call(x, out="card")
        assert np.array_equal(b.call(t, b.load("w", w)), ds.dense_small(x, w))


def test_topk_matvec_in_the_kernel(sim_dir):
    """The reference unit in this kernel through the runtime (64 x 64, headers rendered
    for the session's sizes), every K mode bit-exact against its golden function."""
    from agentsparse.harness.operator.units.topk_matvec.model import tkm

    rng = np.random.default_rng(5)
    w = rng.integers(-128, 128, (128, 64), dtype=np.int8)
    x = rng.integers(-128, 128, (4, 64), dtype=np.int8)
    for k, d in ((8, 0), (0, 0), (5, 1)):
        with runtime.open("sim", "topk_matvec", params={"N_IN": 64, "N_OUT": 128, "K": k,
                                                        "DENSE": d},
                          build_dir=sim_dir / "tk") as s:
            y = s.call(x, s.load("w", w))
            assert np.array_equal(y, tkm.topk_matvec(x, w, K=k, DENSE=d)["out"]), (k, d)
            c = s.counters()
            assert c["bit_exact"]
            cnt = c["counters"]  # the selection preamble (front pass) is not memory time
            assert cnt["res_beats_delivered"] <= cnt["res_active_cycles"] < cnt["busy_cycles"]


def test_sim_backend_catches_a_wrong_unit(sim_dir):
    """A unit whose golden model disagrees with its RTL (here: passthrough RTL, golden
    adds one) is refused with the frame and the output named."""
    pt = units.get("op_passthrough")
    wrong = dataclasses.replace(pt, golden=lambda x, **_: (x.astype(np.int16) + 1)
                                .astype(np.int8))
    units.register(wrong)
    try:
        with runtime.open("sim", wrong, params={"N": 32}, build_dir=sim_dir / "rt3") as s, \
                pytest.raises(runtime.RuntimeCallError, match="frame 0: output 0"):
            s.call(np.zeros((2, 32), dtype=np.int8))
    finally:
        units.register(pt)


def _asp(*args):
    import os
    import subprocess
    import sys

    # labels another test may have leaked into os.environ (apply_label_args) stay out
    env = {k: v for k, v in os.environ.items() if k not in ("ASP_ROLE", "ASP_VARIANT")}
    return subprocess.run([sys.executable, "-m", "agentsparse.cli", *args], env=env,
                          capture_output=True, text=True, timeout=1800)


def test_new_init_sim_in_a_fresh_study(tmp_path):
    """`asp new --harness operator` -> `asp harness init` -> `asp harness sim`: the study's
    own unit compiled into the kernel beside the built-ins, records paired with the
    baseline, `asp lint` clean."""
    import json

    from agentsparse.flow.new import NewError, template_dir

    try:
        template_dir(None)
    except NewError as exc:
        pytest.skip(f"no study template: {exc}")
    study = tmp_path / "myop"
    r = _asp("new", str(study), "--flavor", "rtl", "--harness", "operator", "--no-git")
    assert r.returncode == 0, r.stderr
    assert 'baseline = "op_passthrough"' in (study / "study.toml").read_text()
    r = _asp("-C", str(study), "harness", "init")
    assert r.returncode == 0, r.stdout + r.stderr
    r = _asp("-C", str(study), "harness", "sim", "--build-dir", str(tmp_path / "b"))
    assert r.returncode == 0, r.stdout + r.stderr
    rows = [json.loads(x) for x in (study / "results" / "records.jsonl").read_text()
            .splitlines()]
    assert [x["role"] for x in rows] == ["candidate", "baseline", "candidate"]
    assert rows[0]["params"] == rows[1]["params"] and all(x["ok"] for x in rows)
    assert rows[0]["unit"] == "myop" and rows[0]["harness"] == "operator"
    r = _asp("-C", str(study), "lint")
    assert r.returncode == 0, r.stdout + r.stderr
