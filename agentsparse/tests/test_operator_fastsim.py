"""The compiled simulation backend (``fastsim``) of the operator runtime against the
cocotb one (``sim``): the same kernel RTL and memory model, so every call must give the
same output bytes, cycle counts and counters, exactly. Also: Python's random generator
reproduced in C++, the checked mode catching a protocol violation the fast mode does not
look for, ``call_many`` over several processes equal to calls one by one, and the
reference unit at full size. Skipped cleanly without Verilator (and without cocotb for
the comparisons with ``sim``)."""

from __future__ import annotations

import random

import numpy as np
import pytest

from agentsparse import runtime
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.operator import fastsim
from agentsparse.harness.operator.model import config, csr
from agentsparse.harness.operator.model import dense_small as ds
from agentsparse.hwtools.sim import AxiReadMemory
from agentsparse.runtime.hostmem import SHARED

FAST, WHY = fastsim.available()
COCOTB, WHY_C = cocotb_run.available()
needs_fast = pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY}")
needs_both = pytest.mark.skipif(not (FAST and COCOTB), reason=f"simulator absent: {WHY_C}")
P = config.params()
UNITS = ["op_passthrough", "op_dense_small"]


def test_memory_settings_are_the_presets():
    """Every model parameter comes from the preset the sim backend would use (no copy of
    the constants here), and ASP_MP_MEMORY selects it the same way."""
    s = fastsim.memory_settings("hbm_u280_banks2")
    kw = AxiReadMemory.PRESETS["hbm_u280_banks2"]
    for k in ("latency", "jitter", "max_outstanding", "row_bytes", "row_hit_saving",
              "bank_page_bytes", "banks", "bank_cycle", "row_open", "dram_beat"):
        assert s[k] == kw[k], k
    assert s["ar_ready_p"] == 1.0 and s["interleave_p"] == 0.0
    assert fastsim.memory_settings("hbm_u280")["bank_page_bytes"] is None


@pytest.fixture(scope="module")
def build_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("fastsim")


@pytest.mark.hardware
@needs_fast
def test_python_random_reproduced(build_dir):
    exe = fastsim.build(build_dir / "k", UNITS)["exe"]
    for seed in (0, 1, 7, 300, 2**32 + 5):
        r = random.Random(seed)
        want = [r.random() for _ in range(3)] + [r.randint(0, 8) for _ in range(3)] \
            + [r.choice([0, 1, 2]) for _ in range(3)]
        assert fastsim.rng_selftest(exe, seed) == want, seed


def _edge_calls():
    """tests/test_operator_sim.py's edge cases: page-crossing weights, a bias on another
    channel, a zero-frame call, an output region smaller than the output, two units."""
    rng = np.random.default_rng(2)
    out_base, mem, calls = 0x2000_0000, [(0x2000_0000, bytes(65536))], []
    nxt = [0x0100_0000]

    def add(blob):
        addr = nxt[0]
        nxt[0] += (len(blob) // 4096 + 2) * 4096
        mem.append((addr, blob))
        return addr

    def call(ui, frames, fbytes, user, stream, ops, cap):
        s = add(stream) if stream else 0
        calls.append({"regs": csr.call_registers(
            unit_index=ui, frames=frames, frame_bytes=fbytes, cfg_user=user,
            out_base=out_base, out_bytes=cap,
            operands=[(s, len(stream))] + ops + [(0, 0)] * (3 - len(ops))),
            "out_base": out_base, "out_bytes": cap, "seed": len(calls)})

    x = rng.integers(-128, 128, (7, 224), dtype=np.int8)
    call(0, 7, 224, 0, x.tobytes(), [], 65536)
    n = 256
    w = rng.integers(-128, 128, (32, n), dtype=np.int8)
    b = rng.integers(-2**30, 2**30, 32).astype(np.int32)
    wa, ba = 0x4000_0400, 0x5000_0040
    mem += [(wa, w.T.copy().tobytes()), (ba, b.tobytes())]
    x = rng.integers(-128, 128, (5, n), dtype=np.int8)
    call(1, 5, n, ds.cfg_user(n, True, P), x.tobytes(), [(wa, w.nbytes), (ba, 128)], 65536)
    call(1, 0, n, ds.cfg_user(n, False, P), b"", [(wa, w.nbytes), (0, 0)], 65536)
    x = rng.integers(-128, 128, (2, n), dtype=np.int8)
    call(1, 2, n, ds.cfg_user(n, False, P), x.tobytes(), [(wa, w.nbytes), (0, 0)], 96)
    x = rng.integers(-128, 128, (3, 64), dtype=np.int8)
    call(0, 3, 64, 0, x.tobytes(), [], 65536)
    return mem, calls


@pytest.mark.hardware
@needs_both
def test_kernel_edge_cases_equal_sim(build_dir):
    """Five calls in one simulation, monitors on in both: identical counters (all 21),
    result, checksum, STATUS, output region, sim_cycles and resident request list."""
    from agentsparse.harness.operator.sim.run import simulate

    mem, calls = _edge_calls()
    f = fastsim.simulate(units=UNITS, mem=mem, calls=calls, build_dir=build_dir / "k",
                         checked=True)
    s = simulate(units=UNITS, mem=mem, calls=calls, build_dir=build_dir / "cocotb")
    assert f["ok"] and s["ok"], (f.get("log_tail"), s.get("verdict"))
    assert f["geometry"] == s["geometry"]
    for k, (a, b) in enumerate(zip(s["results"], f["results"], strict=True)):
        assert a["counters"] == b["counters"], k
        for key in ("result", "checksum", "status", "written", "sim_cycles", "ar_res"):
            assert a[key] == b[key], (k, key)


def _runtime_cases(backend, root, **opt):
    """Runtime calls covering the reference unit (64 x 128, three modes), sampled frames
    with two resident operands, and on-card chaining; (name, output, counters()).
    The process's host arena restarts so both backends place tensors at the same
    addresses: the bank model's timing depends on them (8 % at this size)."""
    SHARED.reset()
    rows = []
    rng = np.random.default_rng(5)
    w = rng.integers(-128, 128, (128, 64), dtype=np.int8)
    x = rng.integers(-128, 128, (4, 64), dtype=np.int8)
    for k, d in ((8, 0), (0, 0), (5, 1)):
        with runtime.open(backend, "topk_matvec", params={"N_IN": 64, "N_OUT": 128, "K": k,
                                                          "DENSE": d},
                          build_dir=root / "tk", **opt) as s:
            rows.append((f"topk K={k} DENSE={d}", s.call(x, s.load("w", w)), s.counters()))
    w = rng.integers(-128, 128, (32, 96), dtype=np.int8)
    b = rng.integers(-2**20, 2**20, 32).astype(np.int32)
    x = rng.integers(-128, 128, (9, 96), dtype=np.int8)
    with runtime.open(backend, "op_dense_small", params={"N_IN": 96}, sample_frames=3,
                      build_dir=root / "ds", **opt) as s:
        wt, bt = s.load("w", w), s.to(b, name="b")
        for i in range(2):
            rows.append((f"dense_small sampled {i}", s.call(x, wt, bt), s.counters()))
    with runtime.open(backend, "op_passthrough", params={"N": 64}, build_dir=root / "pt",
                      **opt) as s:
        t = s.call(rng.integers(-128, 128, (4, 64), dtype=np.int8), out="card")
        rows.append(("chain", s.call(t), s.counters()))
    return rows


@pytest.mark.hardware
@needs_both
def test_runtime_backend_equals_sim(build_dir):
    f = _runtime_cases("fastsim", build_dir / "rf", checked=True)
    s = _runtime_cases("sim", build_dir / "rs")
    for (name, ya, ca), (_, yb, cb) in zip(s, f, strict=True):
        assert np.array_equal(ya, yb), name
        for key in ("counters", "checksum", "result", "sim_cycles", "frames_simulated"):
            assert ca[key] == cb[key], (name, key)
        assert cb["bit_exact"] and cb["protocol_checked"]


@pytest.mark.hardware
@needs_fast
def test_checked_mode_catches_what_fast_mode_does_not_look_for(build_dir):
    """A memory that answers one resident read on a tag never requested: the checked mode
    stops at that cycle with R1; the fast mode has no monitor, and says so."""
    rng = np.random.default_rng(6)
    w = rng.integers(-128, 128, (32, 64), dtype=np.int8)
    x = rng.integers(-128, 128, (2, 64), dtype=np.int8)
    mem = [(0x1000_0000, x.tobytes()), (0x4000_0000, w.T.copy().tobytes()),
           (0x2000_0000, bytes(4096))]
    regs = csr.call_registers(unit_index=1, frames=2, frame_bytes=64,
                              cfg_user=ds.cfg_user(64, False, P), out_base=0x2000_0000,
                              out_bytes=256, operands=[(0x1000_0000, x.nbytes),
                                                       (0x4000_0000, w.nbytes), (0, 0),
                                                       (0, 0)])
    calls = [{"regs": regs, "out_base": 0x2000_0000, "out_bytes": 256}]
    k = build_dir / "k"
    out = fastsim.simulate(units=UNITS, mem=mem, calls=calls, build_dir=k, checked=True,
                           inject=1)
    assert out["ok"] is False and "R1" in out["error"] and "no request" in out["error"]
    fast = fastsim.simulate(units=UNITS, mem=mem, calls=calls, build_dir=k, inject=1,
                            checked=False, max_cycles=200_000)
    # op_dense_small ignores rsp_tag: the fault passes unseen and the output is right
    assert fast["ok"] and fast["monitor"] is False and fast["violations"] == 0
    assert fast["results"][0]["written"] == ds.dense_small(x, w).astype("<i4").tobytes()
    clean = fastsim.simulate(units=UNITS, mem=mem, calls=calls, build_dir=k, checked=True)
    assert clean["ok"] and clean["monitor"] is True
    assert clean["results"][0]["written"] == ds.dense_small(x, w).astype("<i4").tobytes()


@pytest.mark.hardware
@needs_fast
def test_call_many_equals_calls_one_by_one(build_dir):
    """Twelve independent calls over four processes: the outputs and every call's
    counters equal those of the same calls made one by one (same seeds)."""
    rng = np.random.default_rng(7)
    w = rng.integers(-128, 128, (32, 128), dtype=np.int8)
    xs = [rng.integers(-128, 128, (1 + i % 3, 128), dtype=np.int8) for i in range(12)]
    with runtime.open("fastsim", "op_dense_small", params={"N_IN": 128},
                      build_dir=build_dir / "many", checked=False) as s:
        wt = s.load("w", w)
        one = []
        for x in xs:
            one.append((s.call(x, wt), s.counters()))
    with runtime.open("fastsim", "op_dense_small", params={"N_IN": 128},
                      build_dir=build_dir / "many", checked=False, procs=4) as s:
        wt = s.load("w", w)
        ys = s.call_many([(x, wt) for x in xs])
        batch = s.counters()["batch"]
    assert len(ys) == len(batch) == 12
    for (y1, c1), y2, c2, x in zip(one, ys, batch, xs, strict=True):
        assert np.array_equal(y1, y2) and np.array_equal(y2, ds.dense_small(x, w))
        assert c1["counters"] == c2["counters"] and c1["sim_cycles"] == c2["sim_cycles"]
    assert batch[0]["procs"] == 4


@pytest.mark.sim
@needs_fast
def test_a_timeout_says_so_and_holds_per_call_in_a_batch(build_dir):
    """Before 2026-11-25: ``timeout_s`` 0.5 became 0 (the call failed at once), the
    error then said nothing ('simulation of ... failed:' and an empty tail), and a batch
    took every call's limit from its first. A millisecond is too short for any run."""
    from agentsparse.runtime.session import RuntimeCallError

    rng = np.random.default_rng(7)
    w = rng.integers(-128, 128, (32, 128), dtype=np.int8)
    x = rng.integers(-128, 128, (2, 128), dtype=np.int8)
    with runtime.open("fastsim", "op_dense_small", params={"N_IN": 128},
                      build_dir=build_dir / "many", checked=False) as s:
        wt = s.load("w", w)
        assert np.array_equal(s.call(x, wt, cfg={"timeout_s": 30.5}), ds.dense_small(x, w))
        with pytest.raises(RuntimeCallError, match=r"fastsim timed out after 0\.001 s"):
            s.call(x, wt, cfg={"timeout_s": 1e-3})
        with pytest.raises(RuntimeCallError, match=r"fastsim timed out after 0\.001 s"):
            s.call_many([(x, wt), {"operands": (x, wt), "cfg": {"timeout_s": 1e-3}}])
        assert np.array_equal(s.call(x, wt), ds.dense_small(x, w))  # usable after


@pytest.mark.hardware
@needs_fast
def test_reference_unit_full_size(build_dir):
    """op_topk_matvec at 5632 x 2048 (random int8, 2 frames, K = 704 and dense, checked):
    bit-exact through the shell, the resident port busy, well under a second of
    simulation per 100 k cycles."""
    from agentsparse.harness.operator.units.topk_matvec.model import tkm

    rng = np.random.default_rng(8)
    w = rng.integers(-128, 128, (2048, 5632), dtype=np.int8)
    x = rng.integers(-128, 128, (2, 5632), dtype=np.int8)
    for k, d in ((704, 0), (0, 1)):
        with runtime.open("fastsim", "topk_matvec", params={"K": k, "DENSE": d},
                          build_dir=build_dir / "full", checked=True) as s:
            y = s.call(x, s.load("w", w))
            c = s.counters()
        assert np.array_equal(y, tkm.topk_matvec(x, w, K=k, DENSE=d)["out"])
        n = c["counters"]
        assert n["res_beats_delivered"] == 2 * (704 if k else 5632) * 64
        assert n["res_beats_delivered"] <= n["res_active_cycles"] < n["busy_cycles"]
        assert c["sim_wall_s"] < 10 * n["busy_cycles"] / 1e5


@pytest.mark.hardware
@needs_fast
def test_a_calls_cycles_do_not_depend_on_its_place_in_the_session(build_dir):
    """The same call made third in a session and first in a fresh one gives the same
    cycles. Before, the memory model's seed was the session's call count, so the HBM
    preset's jitter made the third call 2 cycles slower (2,272 against 2,270 busy cycles)."""
    rng = np.random.default_rng(7)
    w = rng.integers(-128, 128, (32, 128), dtype=np.int8)
    x = rng.integers(-128, 128, (16, 128), dtype=np.int8)
    got = []
    with runtime.open("fastsim", "op_dense_small", params={"N_IN": 128},
                      build_dir=build_dir / "position", checked=False) as s:
        wt = s.load("w", w)
        for _ in range(3):
            s.call(x, wt)
            got.append((s.counters()["sim_cycles"], s.counters()["counters"]))
    with runtime.open("fastsim", "op_dense_small", params={"N_IN": 128},
                      build_dir=build_dir / "position", checked=False) as s:
        s.call(x, s.load("w", w))
        alone = (s.counters()["sim_cycles"], s.counters()["counters"])
    assert all(g == alone for g in got)


def equal_results(s: dict, f: dict, keys=("result", "checksum", "status", "written",
                                          "sim_cycles", "ar_res", "ar_ports", "aborted")
                  ) -> None:
    """Two simulations of the same calls (cocotb ``s``, fastsim ``f``) agree on every
    counter and every key of each call's result."""
    assert f["ok"] and s["ok"], (f.get("error"), f.get("log_tail"), s.get("verdict"))
    assert f["geometry"] == s["geometry"]
    for k, (a, b) in enumerate(zip(s["results"], f["results"], strict=True)):
        assert a["counters"] == b["counters"], k
        for key in keys:
            assert a[key] == b[key], (k, key)


def _wide_calls():
    """Two pass-through calls at 512-bit beats (the only other width the slot takes), one
    crossing a page: ``(overrides, mem, calls)``."""
    over = {"BEAT_W": 512}
    bb = config.params(over)["BEAT_BYTES"]
    rng = np.random.default_rng(12)
    out_base, mem, calls = 0x2000_0000, [(0x2000_0000, bytes(1 << 14))], []
    for k, (frames, fbytes, at) in enumerate(((3, 2 * bb, 0x0100_0000),
                                              (5, bb, 0x0100_0000 + 4096 - 2 * bb))):
        x = rng.integers(-128, 128, (frames, fbytes), dtype=np.int8)
        mem.append((at, x.tobytes()))
        calls.append({"regs": csr.call_registers(
            unit_index=0, frames=frames, frame_bytes=fbytes, cfg_user=0, out_base=out_base,
            out_bytes=x.nbytes, operands=[(at, x.nbytes), (0, 0), (0, 0), (0, 0)]),
            "out_base": out_base, "out_bytes": x.nbytes, "seed": k})
    return over, mem, calls


@pytest.mark.sim
@needs_fast
def test_a_wide_slot_on_another_preset_reads_its_frames(build_dir, monkeypatch):
    """512-bit beats on the hbm_u280 preset (the default is hbm_u280_banks2): every frame
    comes out as it went in. Before 2026-11-25 fastsim read 32-byte preset beats on the
    64-byte bus and returned other bytes with ok true (the cocotb half, which failed on an
    unmapped address, is the nightly test below)."""
    monkeypatch.setenv("ASP_MP_MEMORY", "hbm_u280")
    over, mem, calls = _wide_calls()
    f = fastsim.simulate(units=["op_passthrough"], mem=mem, calls=calls, overrides=over,
                         build_dir=build_dir / "wide_f", checked=True)
    assert f["ok"] and f["memory"] == "hbm_u280", f.get("error")
    assert [r["written"] for r in f["results"]] == [blob for _, blob in mem[1:]]


@pytest.mark.slow_sim
@needs_both
def test_a_wide_slot_on_another_preset_equals_sim(build_dir, monkeypatch):
    """The same two calls on cocotb: every counter and result equals fastsim's."""
    from agentsparse.harness.operator.sim.run import simulate

    monkeypatch.setenv("ASP_MP_MEMORY", "hbm_u280")
    over, mem, calls = _wide_calls()
    kw = {"units": ["op_passthrough"], "mem": mem, "calls": calls, "overrides": over}
    f = fastsim.simulate(**kw, build_dir=build_dir / "wide_f", checked=True)
    s = simulate(**kw, build_dir=build_dir / "wide_s")
    equal_results(s, f)
    assert [r["written"] for r in s["results"]] == [blob for _, blob in mem[1:]]


def test_the_cocotb_memory_reads_the_slots_beat():
    """No simulation: the cocotb test's read model (HBM preset and DDR) takes the slot's
    beat, 64 bytes at 512 bits (before: the preset's 32, an unmapped read at 512 bits)."""
    pytest.importorskip("cocotb")
    import importlib

    t = importlib.import_module("agentsparse.harness.operator.sim.test_op_krnl")
    p = config.params({"BEAT_W": 512})
    assert t._core({}, p, 0).beat_bytes == 64
    assert t._core({}, p, 0, ddr=True).beat_bytes == 64
    assert t._core({}, config.params(), 0).beat_bytes == 32

