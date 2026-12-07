"""Soft reset of a kernel with an engine array (``op_eng_sr_gate`` per engine between the
engine and its read adapter, the engines in ``op_soft_reset``'s unit reset): a call
aborted while every engine has bursts in flight ends, its engines' ports go quiet, and the
next calls on the same kernel are bit-exact. The plain reader ``op_rd_probe`` is the
engine (long reads, so the abort lands mid-burst)."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.operator import engines, fastsim, kernel, memory_plan
from agentsparse.harness.operator.model import config, csr, shell
from agentsparse.harness.operator.model import rd_probe as rp
from agentsparse.harness.operator.model.soft_reset import eng_gate
from agentsparse.harness.operator.sim.run import simulate
from agentsparse.harness.operator.units import get

# the card-like write side (fastsim `write`, seeded)
WRITE_STRESS = {"aw_ready_p": 0.5, "w_ready_p": 0.6, "b_latency": 20, "b_jitter": 40,
                "seed": 7}
P = config.params()
COCOTB, WHY = cocotb_run.available()
FAST, WHY_F = fastsim.available()


def test_engine_kernel_with_soft_reset_has_a_gate_per_engine():
    u = ["op_passthrough", "op_rd_probe"]
    s = engines.spec_for(u, {"op_rd_probe": 2})
    top = kernel.generate_top("op_krnl", u, P, soft_reset=True, engines=s)
    assert top.count("op_eng_sr_gate u_e") == 2
    assert ".feed_idle(feed_idle && eng_quiet)" in top
    assert ".rst_n(unit_rst_n)" in top and ".rst_ni(unit_rst_ni)" in top
    plain = kernel.generate_top("op_krnl", u, P, engines=s)
    assert "op_eng_sr_gate" not in plain and "eng_quiet" not in plain
    w = engines.spec_for(u, {"op_rd_probe": 2}, wr_units=["op_rd_probe"])
    top = kernel.generate_top("op_krnl", u, P, soft_reset=True, engines=w)  # was refused
    assert top.count("op_wr_sr_gate u_e") == 2 and "e1_quiet, e1_wquiet" in top


def test_gate_golden_holds_a_pending_request_and_drops_responses():
    req = {"u_req_valid": 1, "u_req_addr": 0x40, "u_req_beats": 16, "u_req_tag": 0}
    cyc = [{"rst_n": 0}, {**req, "req_ready": 0},  # shown, not taken
           {"hold": 1, "u_req_valid": 0, "req_ready": 0},  # engine in reset: copy shown
           {"hold": 1, "req_ready": 1, "occupancy": 0},  # taken
           {"hold": 1, "rsp_valid": 1, "u_rsp_ready": 0, "occupancy": 1},
           {"hold": 1, "occupancy": 0}]
    o = eng_gate(cyc)
    assert o[2]["req_valid"] == 1 and o[2]["req_addr"] == 0x40 and o[2]["u_req_ready"] == 0
    assert o[3]["req_valid"] == 1 and o[4]["req_valid"] == 0
    assert o[4]["rsp_ready"] == 1 and o[4]["u_rsp_valid"] == 0 and o[4]["quiet"] == 0
    assert o[5]["quiet"] == 1


def _abort_calls(n: int, unit):
    """Four calls on n plain readers: the first aborted while every engine has bursts in
    flight, the third aborted after it ended; their checks."""
    rng = np.random.default_rng(3)
    imgs = [rng.integers(0, 256, 1 << 16, dtype=np.uint8) for _ in range(n)]
    pcs = [8 + k for k in range(n)]
    mem = [(memory_plan.sim_base(c), im.tobytes()) for c, im in zip(pcs, imgs, strict=True)]
    tables = engines.table_registers([[(memory_plan.sim_base(c), len(im)), (0, 0), (0, 0)]
                                      for c, im in zip(pcs, imgs, strict=True)])
    out_base, stream_at = 2 << 28, [0x10_0000]
    mem.append((out_base, bytes(1 << 12)))
    calls, checks = [], []

    def call(x: np.ndarray, abort: int | None = None) -> None:
        addr = stream_at[0]
        stream_at[0] += 1 << 14
        mem.append((addr, x.tobytes()))
        y = engines.per_engine_golden(unit.golden, x, [[im] for im in imgs], n)
        regs = csr.call_registers(unit_index=1, frames=len(x), frame_bytes=32, cfg_user=0,
                                  out_base=out_base, out_bytes=1 << 12,
                                  operands=[(addr, x.nbytes), (0, 0), (0, 0), (0, 0)])
        regs.update(tables)
        c = {"regs": regs, "out_base": out_base, "out_bytes": 1 << 12}
        if abort is not None:
            c["abort_after"] = abort
        calls.append(c)
        checks.append(shell.Call("op_rd_probe", len(x), 32, 0, x.tobytes(),
                                 y.tobytes(), 1 << 12))

    long = np.stack([rp.sequential(1 << 16)] * 4)  # 2,048 beats per frame, two per engine
    call(long, abort=400)  # every engine has bursts in flight
    call(np.stack([rp.scattered(1 << 16, 32), rp.sequential(1 << 12)]))
    call(np.stack([rp.sequential(1 << 12, beats=4)] * 3), abort=6000)  # after it ended
    call(np.stack([rp.sequential(1 << 13), rp.scattered(1 << 15, 8, page=256)] * 2))
    return mem, calls, checks, pcs


def _check_abort(out, checks, n):
    assert out["ok"], out.get("verdict") or out.get("log_tail") or out.get("error")
    r = out["results"]
    assert r[0]["aborted"] and r[0]["status"] & csr.FEED_IDLE
    per = engines.decode_counters(r[0]["counters"], n)
    assert all(0 < e["res_beats_delivered"] < 2 * 2048 for e in per), per  # cut mid-way
    assert [x["status"] >> csr.CALLS_SHIFT for x in r] == [1, 2, 3, 4]
    for k in (1, 2, 3):
        j = shell.judge(checks[k], r[k], P, r[k]["written"])
        assert j["bit_exact"], (k, j["mismatches"])


def _sources(unit, n):
    return [*unit.sources, *kernel.sim_props(list(unit.sources), True, n)]


@pytest.mark.hardware
@pytest.mark.skipif(not COCOTB, reason=f"simulator absent: {WHY}")
def test_abort_an_engine_call_then_correct(tmp_path):
    n, unit = 2, get("op_rd_probe")
    mem, calls, checks, pcs = _abort_calls(n, unit)
    out = simulate(units=["op_passthrough", "op_rd_probe"], mem=mem, calls=calls,
                   extra_sources=_sources(unit, n), build_dir=tmp_path, soft_reset=True,
                   engines={"op_rd_probe": {"n": n, "pcs": pcs}})
    _check_abort(out, checks, n)


def _abort_kw(n, unit, pcs, mem, calls):
    return {"write": WRITE_STRESS, "units": ["op_passthrough", "op_rd_probe"], "mem": mem,
            "calls": calls, "extra_sources": _sources(unit, n), "soft_reset": True,
            "engines": {"op_rd_probe": {"n": n, "pcs": pcs}}}


@pytest.mark.sim
@pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY_F}")
def test_abort_on_fastsim_with_the_reader_watching_its_responses(tmp_path):
    """The merge-tier form: fastsim aborts the call (``abort_after``), and the reader's
    property file assumes every response beat it sees is owed, so a beat that reaches an
    engine after its reset stops the simulation."""
    n, unit = 2, get("op_rd_probe")
    mem, calls, checks, pcs = _abort_calls(n, unit)
    out = fastsim.simulate(**_abort_kw(n, unit, pcs, mem, calls), build_dir=tmp_path)
    _check_abort(out, checks, n)


@pytest.mark.slow_sim
@pytest.mark.skipif(not (FAST and COCOTB), reason=f"simulator absent: {WHY}")
def test_an_engine_abort_under_write_stress_equals_cocotb(tmp_path):
    """The same four calls (an engine array, a soft-reset abort, the stressed write side)
    on cocotb: right there too, and every counter and result equals fastsim's (before
    2026-11-25 neither an engine array nor an abort was compared with cocotb)."""
    from test_operator_fastsim import equal_results

    n, unit = 2, get("op_rd_probe")
    mem, calls, checks, pcs = _abort_calls(n, unit)
    kw = _abort_kw(n, unit, pcs, mem, calls)
    out = fastsim.simulate(**kw, build_dir=tmp_path / "fastsim")
    ref = simulate(**kw, build_dir=tmp_path / "cocotb")
    _check_abort(ref, checks, n)
    equal_results(ref, out)


@pytest.mark.sim
@pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY_F}")
def test_a_gate_that_ends_the_call_with_bursts_outstanding_is_caught(tmp_path, monkeypatch):
    """The review's mutation (quiet blind to outstanding bursts): the call ends early, the
    engine leaves reset with beats still on their way, and they reach it."""
    rtl = tmp_path / "rtl"
    shutil.copytree(kernel.RTL_DIR, rtl)
    g = rtl / "op_eng_sr_gate.sv"
    g.write_text(g.read_text().replace("!pend_q && occupancy == '0 && !arvalid",
                                       "!pend_q && !arvalid"))
    monkeypatch.setattr(kernel, "RTL_DIR", rtl)
    n, unit = 2, get("op_rd_probe")
    mem, calls, checks, pcs = _abort_calls(n, unit)
    out = fastsim.simulate(
        write=WRITE_STRESS, units=["op_passthrough", "op_rd_probe"], mem=mem, calls=calls,
                           extra_sources=_sources(unit, n), build_dir=tmp_path / "b",
                           soft_reset=True, engines={"op_rd_probe": {"n": n, "pcs": pcs}})
    assert not out["ok"], "the mutated gate passed"
    # which check: an engine gate's own live property (measured 2026-11-25: "Assertion
    # failed in TOP.op_krnl.u_e1_gate.u_props.a_quiet_means")
    import re

    assert re.search(r"u_e\d+_gate\.u_props\.a_quiet_means", out.get("log_tail") or ""), out
