"""Soft reset with a write port (``rtl/op_wr_sr_gate.sv`` between a unit's write port and
``op_wr_adapter``; ``model/soft_reset.py::wr_gate``): until 2026-11-24 the kernel refused
soft reset with a writer, and with it a writing unit in a sequencer kernel.

What a hold (the unit in op_soft_reset's reset) does to a write in flight: a request shown
untaken is kept until taken; every burst the adapter took is completed, with the unit's
beat it was showing and then fillers that enable no byte; a beat shown with no burst is
dropped (it never reached the AXI channel); the call ends only once the gate is quiet
(nothing owed, every burst acknowledged: ``feed_idle && wr_quiet``).

Here: the kernel option (generated top, plain and engine writer), the golden on directed
traces, the unit bench against the golden in the merge tier (and three mutations it
catches), the property file proven (and mutations caught), the kernel in fastsim aborted
mid-burst on ``tests/data/op_wr_burst`` (long bursts, slow beats) with a memory that fails
on a write left unsettled or a stray beat, the slot then bit-exact; the same with the gate
reduced to a wire (the kernel before this change, with the refusal lifted) failing; and
the strobe unit ``tests/data/op_kv_strb`` under the sequencer: a writer call then a
reader call in one program, sequencer-driven, host-driven and golden, bit-exact."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from agentsparse import runtime
from agentsparse.harness import lib
from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.operator import engines, fastsim, kernel, units
from agentsparse.harness.operator import tb as op_tb
from agentsparse.harness.operator.model import config, csr
from agentsparse.harness.operator.model.soft_reset import wr_gate
from agentsparse.verify import prove

DATA = Path(__file__).parent / "data"
BURST_SRC = DATA / "op_wr_burst" / "op_wr_burst.sv"
STRB_SRC = DATA / "op_kv_strb" / "op_kv_strb.sv"
# the card-like write side (fastsim `write`, seeded)
WRITE_STRESS = {"aw_ready_p": 0.5, "w_ready_p": 0.6, "b_latency": 20, "b_jitter": 40,
                "seed": 7}
P = config.params()
BB = P["BEAT_BYTES"]
COCOTB, WHY_C = cocotb_run.available()
FAST, WHY_F = fastsim.available()
TOOLS = prove.tools()
needs_cocotb = pytest.mark.skipif(not COCOTB, reason=f"simulator absent: {WHY_C}")
needs_fast = pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY_F}")
needs_sby = pytest.mark.skipif(not TOOLS["ok"],
                               reason=f"yosys with read_slang, sby, z3: {TOOLS['missing']}")
GATE = kernel.RTL_DIR / "op_wr_sr_gate.sv"
PROPS = kernel.FV_DIR / "op_wr_sr_gate_props.sv"
DVALID = ("assign wr_dvalid   = front_v && (hold || u_wr_dvalid);"
          "  // a beat only for a taken burst")

sys.path.insert(0, str(DATA / "op_wr_burst"))
sys.path.insert(0, str(DATA / "op_kv_strb"))
import kv_strb_model as ksm  # noqa: E402
import wr_burst_model as wbm  # noqa: E402

# a wire: the gate's every output passes the unit's port, quiet at once (the kernel as it
# would be with the refusal simply lifted)
WIRE = {
    "assign wr_valid    = hold ? rq_q : u_wr_valid;": "assign wr_valid    = u_wr_valid;",
    "assign wr_addr     = hold ? rq_addr_q : u_wr_addr;": "assign wr_addr     = u_wr_addr;",
    "assign wr_beats    = hold ? rq_beats_q : u_wr_beats;": "assign wr_beats    = u_wr_beats;",
    "assign u_wr_ready  = wr_ready && !hold;": "assign u_wr_ready  = wr_ready;",
    DVALID:
        "assign wr_dvalid   = u_wr_dvalid;",
    "assign wr_data     = hold ? (bt_q ? bt_data_q : '0) : u_wr_data;":
        "assign wr_data     = u_wr_data;",
    "assign wr_dstrb    = hold ? (bt_q ? bt_strb_q : '0) : u_wr_dstrb;  // a filler: no byte":
        "assign wr_dstrb    = u_wr_dstrb;",
    "assign wr_dlast    = hold ? (bt_q ? bt_last_q : last_beat) : u_wr_dlast;":
        "assign wr_dlast    = u_wr_dlast;",
    "assign u_wr_dready = wr_dready && !hold;": "assign u_wr_dready = wr_dready;",
    "assign quiet       = !rq_q && !bt_q && !front_v && wr_pending == '0;":
        "assign quiet       = 1'b1;",
}
MUTATIONS = {  # each breaks one job of the gate
    "filler_writes": ("assign wr_dstrb    = hold ? (bt_q ? bt_strb_q : '0) : u_wr_dstrb;",
                      "assign wr_dstrb    = hold ? (bt_q ? bt_strb_q : '1) : u_wr_dstrb;"),
    "lost_request": ("assign wr_valid    = hold ? rq_q : u_wr_valid;",
                     "assign wr_valid    = hold ? 1'b0 : u_wr_valid;"),
    "lost_beat": (DVALID,
                  "assign wr_dvalid   = front_v && (hold ? bt_q : u_wr_dvalid);"),
    # a beat shown before its burst was taken (the adapter cannot take it), withdrawn
    # when a hold begins (the RTL before 2026-11-24 evening; mutant M-SV-2 is this with
    # the copy's owed request ignored)
    "beat_withdrawn": (DVALID,
                       "assign wr_dvalid   = hold ? (bt_q ? (front_v || rq_q) : front_v)"
                       " : u_wr_dvalid;"),
    "quiet_with_b_owed": ("&& !front_v && wr_pending == '0;", "&& !front_v;"),
}


UNUSED = ("assign unused = &{1'b0, push_ready, count};",
          "assign unused = &{1'b0, push_ready, count, hold, rq_q, bt_q, rq_addr_q, rq_beats_q,"
          " bt_data_q, bt_strb_q, bt_last_q, last_beat, front_v, wr_pending};")


def _mutated(tmp: Path, edits: dict[str, str]) -> Path:
    """The gate with ``edits``; every net it may leave unread listed as unused (lint)."""
    text = GATE.read_text()
    for old, new in {**edits, UNUSED[0]: UNUSED[1]}.items():
        assert old in text, old
        text = text.replace(old, new)
    path = tmp / "op_wr_sr_gate.sv"
    path.write_text(text)
    return path


def _rtl_dir_with(tmp: Path, gate: Path) -> Path:
    rtl = tmp / "rtl"
    shutil.copytree(kernel.RTL_DIR, rtl)
    shutil.copy(gate, rtl / "op_wr_sr_gate.sv")
    return rtl


# ── the kernel option ────────────────────────────────────────────────────────────────────


def test_a_writer_with_soft_reset_has_the_gate():
    u = ["op_passthrough", "op_kv_strb"]
    wr = kernel.write_port("op_kv_strb", [STRB_SRC])
    top = kernel.generate_top("op_krnl", u, P, soft_reset=True, writer=("op_kv_strb", wr))
    assert "op_wr_sr_gate u_res_wr_gate" in top and ".hold(!unit_rst_n)" in top
    assert ".feed_idle(feed_idle && wr_quiet)" in top
    assert ".wr_valid(g_wr_valid)" in top and ".u_wr_valid(wr_valid)" in top
    plain = kernel.generate_top("op_krnl", u, P, writer=("op_kv_strb", wr))
    assert "op_wr_sr_gate" not in plain and "wr_quiet" not in plain
    no_wr = kernel.generate_top("op_krnl", ["op_passthrough", "op_dense_small"], P,
                                soft_reset=True)
    assert "op_wr_sr_gate" not in no_wr and "wr_quiet" not in no_wr
    s = engines.spec_for(u, {"op_kv_strb": 2}, wr_units=["op_kv_strb"],
                         strb_units=["op_kv_strb"])
    top = kernel.generate_top("op_krnl", u, P, soft_reset=True, engines=s)
    assert top.count("op_wr_sr_gate u_e") == 2 and "e0_quiet, e0_wquiet" in top
    names = {Path(x).name for x in kernel.sim_props([STRB_SRC], True)}
    assert "op_wr_sr_gate_props.sv" in names and "op_wr_adapter_props.sv" in names
    assert "op_wr_sr_gate_props.sv" not in {Path(x).name for x in kernel.sim_props([STRB_SRC])}


def test_write_build_sources_with_the_gate(tmp_path):
    g = kernel.write_build(tmp_path, ["op_passthrough", "op_kv_strb"],
                           extra_sources=[STRB_SRC], soft_reset=True)
    names = [Path(s).name for s in g["sources"]]
    assert "op_wr_sr_gate.sv" in names and "asp_fifo.sv" in names
    assert names.index("asp_fifo.sv") < names.index("op_wr_sr_gate.sv")


# ── the golden ───────────────────────────────────────────────────────────────────────────


def test_golden_completes_a_cut_burst_with_fillers():
    req = {"u_wr_valid": 1, "u_wr_addr": 0x1000, "u_wr_beats": 4}
    beat = {"u_wr_dvalid": 1, "u_wr_data": 0xAB, "u_wr_dstrb": 0xF, "u_wr_dlast": 0}
    cyc = [{"rst_n": 0}, {**req, "wr_ready": 1, "wr_pending": 0},  # burst of 4 taken
           {**beat, "wr_dready": 1, "wr_pending": 1},  # beat 0 given
           {**beat, "u_wr_data": 0xCD, "wr_dready": 0, "wr_pending": 1},  # beat 1 shown
           {"hold": 1, "wr_dready": 1, "wr_pending": 1},  # the copy of beat 1 taken
           {"hold": 1, "wr_dready": 0, "wr_pending": 1},  # filler 2 waits
           {"hold": 1, "wr_dready": 1, "wr_pending": 1},  # filler 2
           {"hold": 1, "wr_dready": 1, "wr_pending": 1},  # filler 3, last
           {"hold": 1, "wr_pending": 1},  # B owed: not quiet
           {"hold": 1, "wr_pending": 0}]
    o = wr_gate(cyc)
    assert o[4]["wr_dvalid"] and o[4]["wr_data"] == 0xCD and o[4]["wr_dstrb"] == 0xF
    assert o[4]["u_wr_dready"] == 0 and not o[4]["quiet"]
    assert o[5]["wr_dvalid"] and o[5]["wr_dstrb"] == 0 and not o[5]["wr_dlast"]
    assert o[6]["wr_dstrb"] == 0 and not o[6]["wr_dlast"] and o[6]["wr_data"] == 0
    assert o[7]["wr_dlast"] and not o[8]["wr_dvalid"] and not o[8]["quiet"]
    assert o[9]["quiet"]


def test_golden_keeps_a_shown_request_and_drops_a_beat_with_no_burst():
    cyc = [{"rst_n": 0},
           {"u_wr_valid": 1, "u_wr_addr": 0x40, "u_wr_beats": 2, "wr_ready": 0},
           {"hold": 1, "wr_ready": 0}, {"hold": 1, "wr_ready": 1},  # the copy taken
           {"hold": 1, "wr_dready": 1, "wr_pending": 1},
           {"hold": 1, "wr_dready": 1, "wr_pending": 1}, {"hold": 1, "wr_pending": 0}]
    o = wr_gate(cyc)
    assert o[2]["wr_valid"] and o[2]["wr_addr"] == 0x40 and o[3]["wr_valid"]
    assert not o[4]["wr_valid"] and o[4]["wr_dvalid"] and o[4]["wr_dstrb"] == 0
    assert o[5]["wr_dlast"] and o[6]["quiet"]
    # a beat shown before its burst was requested: never on the AXI channel, dropped
    cyc = [{"rst_n": 0}, {"u_wr_dvalid": 1, "u_wr_data": 5, "wr_dready": 0},
           {"hold": 1}, {"hold": 1}]
    o = wr_gate(cyc)
    assert not o[2]["wr_dvalid"] and not o[3]["wr_dvalid"] and o[3]["quiet"]


# ── the unit bench and the proof ─────────────────────────────────────────────────────────


@needs_cocotb
@pytest.mark.sim
def test_gate_bench_against_the_golden(tmp_path):
    r = op_tb.run_module_tb("op_wr_sr_gate", tmp_path)
    assert r["ok"], r.get("log_tail")


BENCH_ONLY = {  # mutant M-SV-1a: the burst FIFO smaller than the adapter's pending
    "fifo_too_small": ("localparam int unsigned DEPTH = `OP_WR_MAX_PEND;",
                       "localparam int unsigned DEPTH = 4;"),
}


@needs_cocotb
@pytest.mark.sim
@pytest.mark.parametrize("name", ["filler_writes", "lost_request", "lost_beat",
                                  "beat_withdrawn", "fifo_too_small"])
def test_gate_bench_catches_a_mutation(tmp_path, name, monkeypatch):
    old, new = {**MUTATIONS, **BENCH_ONLY}[name]
    bad = _mutated(tmp_path, {old: new})
    monkeypatch.setattr(op_tb, "_source", lambda n: bad if n == "op_wr_sr_gate"
                        else (kernel.RTL_DIR / f"{n}.sv"))
    r = op_tb.run_module_tb("op_wr_sr_gate", tmp_path / "b")
    assert r["ok"] is False, name


def _prove(tmp: Path, rtl: Path) -> prove.Proof:
    gen = tmp / "gen"
    config.emit(gen)
    pf = prove.parse(PROPS)  # the file's budget: k-induction (engine=smtbmc)
    return prove.prove_one("op_wr_sr_gate", pf, lib.with_library([rtl]), [gen], {},
                           tmp / "run", budget=prove.Budget(timeout=900).over(pf.budget))


@needs_sby
def test_gate_proves(tmp_path):
    r = _prove(tmp_path, GATE)
    assert r.status == "proven", r


@needs_sby
@pytest.mark.parametrize("name", sorted(MUTATIONS))
def test_gate_proof_catches_a_mutation(tmp_path, name):
    old, new = MUTATIONS[name]
    r = _prove(tmp_path, _mutated(tmp_path, {old: new}))
    assert r.status == "counterexample", (name, r)


# ── the kernel aborted mid-burst (fastsim) ───────────────────────────────────────────────


def _burst_unit() -> units.OperatorUnit:
    sig = {"unit": "op_wr_burst", "golden": "wr_burst_model:golden",
           "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "uint8",
                         "shape": ["frames", BB], "layout": "row"},
                        {"name": "img", "role": "resident", "opnd": 1, "dtype": "uint8",
                         "shape": ["n"], "layout": "row"}],
           "out": {"name": "y", "role": "out", "dtype": "uint8", "shape": ["frames", BB],
                   "layout": "row"}}
    u = units.OperatorUnit(name="op_wr_burst", signature=sig, golden=wbm.golden,
                           param_defaults={}, cfg_user=lambda up, sp, present: 0,
                           sources=[BURST_SRC], golden_resident=wbm.golden_resident)
    units.register(u)
    return u


IMG_BASE, IMG_BEATS, OUT_BASE = 0x0400_0000, 1024, 0x2000_0000


def _abort_job():
    """Three calls of op_wr_burst on one image: the first (four 16-beat bursts, seven
    cycles a beat) aborted 230 cycles after START, mid-way through its second or third
    burst; the next two write other beats and run to the end."""
    img = np.random.default_rng(1).integers(0, 256, IMG_BEATS * BB, dtype=np.uint8)
    xs = [np.stack([wbm.frame(16 * k, 16, gap=6, seed=k) for k in range(4)]),
          np.stack([wbm.frame(256 + 8 * k, 1 + 3 * k, gap=k, seed=10 + k) for k in range(5)]),
          np.stack([wbm.frame(512, 16, gap=0, seed=20), wbm.frame(40, 4, gap=2, seed=21)])]
    mem = [(IMG_BASE, img.tobytes()), (OUT_BASE, bytes(1 << 12))]
    calls = []
    for k, x in enumerate(xs):
        at = 0x0100_0000 + k * 0x1_0000
        mem.append((at, x.tobytes()))
        c = {"regs": csr.call_registers(
            unit_index=1, frames=len(x), frame_bytes=BB, cfg_user=0, out_base=OUT_BASE,
            out_bytes=1 << 12, operands=[(at, x.nbytes), (IMG_BASE, img.nbytes), (0, 0),
                                         (0, 0)]),
            "out_base": OUT_BASE, "out_bytes": 1 << 12,
            "readback": [(IMG_BASE, img.nbytes)]}
        if k == 0:
            c["abort_after"] = 230
        calls.append(c)
    return img, xs, mem, calls


def _sources(gate_props: bool = True):
    """The unit and the live assertions (the gate's own left out for a kernel whose gate
    is a wire: such a kernel has no gate to check)."""
    props = kernel.sim_props([BURST_SRC], True)
    return [BURST_SRC, *(x for x in props if gate_props or "op_wr_sr_gate" not in str(x))]


@needs_fast
@pytest.mark.sim
def test_abort_mid_burst_then_correct(tmp_path):
    _burst_unit()
    img, xs, mem, calls = _abort_job()
    out = fastsim.simulate(
        write=WRITE_STRESS, units=["op_passthrough", "op_wr_burst"], mem=mem, calls=calls,
                           extra_sources=_sources(), build_dir=tmp_path, soft_reset=True)
    assert out["ok"], out.get("error") or out.get("log_tail")
    r = out["results"]
    assert r[0]["aborted"] and [x["status"] >> csr.CALLS_SHIFT for x in r] == [1, 2, 3]
    after0 = np.frombuffer(r[0]["readback"][0], dtype=np.uint8)
    # every beat of the aborted call's range is the old beat or the unit's new one: the
    # fillers that completed its cut burst wrote no byte
    _, full = wbm.run(xs[0], img)
    beats = (after0.reshape(-1, BB), img.reshape(-1, BB), full.reshape(-1, BB))
    new = [i for i in range(64) if not np.array_equal(beats[0][i], beats[1][i])]
    assert all(np.array_equal(beats[0][i], beats[2][i]) for i in new)
    assert 16 <= len(new) < 64 and len(new) % 16, len(new)  # cut inside a burst
    assert np.array_equal(beats[0][64:], beats[1][64:])
    state = after0
    for k in (1, 2):
        assert r[k]["written"] == xs[k].tobytes(), k
        _, state = wbm.run(xs[k], state)
        assert r[k]["readback"][0] == state.tobytes(), k


@needs_fast
@pytest.mark.sim
def test_without_the_gate_a_cut_burst_is_caught(tmp_path, monkeypatch):
    """The gate reduced to a wire (the kernel with the refusal lifted and nothing else):
    the unit's reset cuts its burst short of beats. Before STATUS waited for the writes
    the call ended with an AW owed its beats and the memory refused it;
    now the burst never completes, so STATUS stays busy and the call never ends."""
    _burst_unit()
    rtl = _rtl_dir_with(tmp_path, _mutated(tmp_path, WIRE))
    monkeypatch.setattr(kernel, "RTL_DIR", rtl)
    img, xs, mem, calls = _abort_job()
    out = fastsim.simulate(
        write=WRITE_STRESS, units=["op_passthrough", "op_wr_burst"],
                           mem=mem, calls=calls, extra_sources=_sources(gate_props=False),
                           build_dir=tmp_path / "b", soft_reset=True, max_cycles=100_000)
    assert not out["ok"]
    why = out.get("error") or out.get("log_tail") or ""
    # the call hangs (or ends) with the cut burst itself owed: the res port's AW taken and
    # its burst short of beats; an unrelated hang reports settled writes and fails here
    import re

    owed = re.search(r"port res's writes unsettled: (\d+) AW without beats, ([a-z ]+),", why)
    assert owed and (int(owed[1]) > 0 or owed[2] == "a burst short of beats"), why


@needs_fast
@pytest.mark.sim
def test_a_gate_quiet_with_b_owed_is_caught(tmp_path, monkeypatch):
    _burst_unit()
    old, new = MUTATIONS["quiet_with_b_owed"]
    rtl = _rtl_dir_with(tmp_path, _mutated(tmp_path, {old: new}))
    monkeypatch.setattr(kernel, "RTL_DIR", rtl)
    img, xs, mem, calls = _abort_job()
    out = fastsim.simulate(
        write=WRITE_STRESS, units=["op_passthrough", "op_wr_burst"], mem=mem, calls=calls,
                           extra_sources=_sources(), build_dir=tmp_path / "b",
                           soft_reset=True)
    assert not out["ok"], "the mutated gate passed"
    # which check: the gate's own live property (measured 2026-11-25: "Assertion failed in
    # TOP.op_krnl.u_res_wr_gate.u_props.a_quiet_means"), not another failure later on
    assert "u_res_wr_gate.u_props.a_quiet_means" in (out.get("log_tail") or ""), out


@needs_fast
@pytest.mark.sim
def test_engine_writers_aborted_mid_burst_then_correct(tmp_path):
    """Two op_wr_burst engines, each writing its own image through its own master and its
    own gate: the call aborted with both mid-burst ends settled, then the array is
    bit-exact (frames rotate: engine k takes frames k, k + 2, ...)."""
    from agentsparse.harness.operator import memory_plan

    _burst_unit()
    n, pcs = 2, [8, 9]
    rng = np.random.default_rng(2)
    imgs = [rng.integers(0, 256, IMG_BEATS * BB, dtype=np.uint8) for _ in range(n)]
    bases = [memory_plan.sim_base(c) for c in pcs]
    tables = engines.table_registers([[(b, im.nbytes), (0, 0), (0, 0)]
                                      for b, im in zip(bases, imgs, strict=True)])
    xs = [np.stack([wbm.frame(16 * (k // 2), 16, gap=6, seed=k) for k in range(8)]),
          np.stack([wbm.frame(256 + 8 * k, 1 + 3 * k, gap=k, seed=10 + k) for k in range(5)]),
          np.stack([wbm.frame(512 + 16 * k, 16, seed=20 + k) for k in range(4)])]
    mem = [*((b, im.tobytes()) for b, im in zip(bases, imgs, strict=True)),
           (OUT_BASE, bytes(1 << 12))]
    calls = []
    for k, x in enumerate(xs):
        at = 0x0100_0000 + k * 0x1_0000
        mem.append((at, x.tobytes()))
        regs = csr.call_registers(unit_index=1, frames=len(x), frame_bytes=BB, cfg_user=0,
                                  out_base=OUT_BASE, out_bytes=1 << 12,
                                  operands=[(at, x.nbytes), (0, 0), (0, 0), (0, 0)])
        regs.update(tables)
        c = {"regs": regs, "out_base": OUT_BASE, "out_bytes": 1 << 12,
             "readback": [(b, im.nbytes) for b, im in zip(bases, imgs, strict=True)]}
        if k == 0:
            c["abort_after"] = 230
        calls.append(c)
    out = fastsim.simulate(
        write=WRITE_STRESS, units=["op_passthrough", "op_wr_burst"], mem=mem, calls=calls,
                           extra_sources=_sources(), build_dir=tmp_path, soft_reset=True,
                           engines={"op_wr_burst": {"n": n, "pcs": pcs}})
    assert out["ok"], out.get("error") or out.get("log_tail")
    r = out["results"]
    assert r[0]["aborted"] and [x["status"] >> csr.CALLS_SHIFT for x in r] == [1, 2, 3]
    state = []
    for e in range(n):
        got = np.frombuffer(r[0]["readback"][e], dtype=np.uint8)
        _, full = wbm.run(xs[0][e::n], imgs[e])
        b0, b1, b2 = got.reshape(-1, BB), imgs[e].reshape(-1, BB), full.reshape(-1, BB)
        new = [i for i in range(64) if not np.array_equal(b0[i], b1[i])]
        assert all(np.array_equal(b0[i], b2[i]) for i in new), e
        assert 0 < len(new) < 64 and len(new) % 16, (e, len(new))  # cut inside a burst
        state.append(got)
    for k in (1, 2):
        assert r[k]["written"] == xs[k].tobytes(), k
        for e in range(n):
            _, state[e] = wbm.run(xs[k][e::n], state[e])
            assert r[k]["readback"][e] == state[e].tobytes(), (k, e)


# ── a writer under the sequencer (fastsim program mode) ──────────────────────────────────


def _strb_unit() -> units.OperatorUnit:
    sig = {"unit": "op_kv_strb", "golden": "kv_strb_model:golden",
           "operands": [{"name": "x", "role": "stream", "opnd": 0, "dtype": "uint8",
                         "shape": ["frames", 2 * BB], "layout": "row"},
                        {"name": "img", "role": "resident", "opnd": 1, "dtype": "uint8",
                         "shape": ["n"], "layout": "row"}],
           "out": {"name": "y", "role": "out", "dtype": "uint8", "shape": ["frames", BB],
                   "layout": "row"}}
    u = units.OperatorUnit(name="op_kv_strb", signature=sig, golden=ksm.golden,
                           param_defaults={}, cfg_user=lambda up, sp, present: 0,
                           sources=[STRB_SRC], golden_resident=ksm.golden_resident)
    units.register(u)
    return u


@needs_fast
@pytest.mark.sim
def test_writer_then_reader_under_the_sequencer(tmp_path):
    """One program on the kernel with the sequencer and soft reset: op_kv_strb appends
    three tokens (two masked) into its image, then a second call reads them back; the
    sequencer-driven and host-driven runs give the golden program's bytes and hashes, and
    the reader's sums are those of the written beats."""
    u = _strb_unit()
    rng = np.random.default_rng(4)
    full = (1 << BB) - 1
    img0 = rng.integers(0, 256, 64 * BB, dtype=np.uint8)
    toks = [rng.integers(0, 256, BB, dtype=np.uint8).tobytes() for _ in range(3)]
    w = np.stack([ksm.frame(0, 40 + k, data=t, strb=None if k == 0 else
                            (0x0000FFFF << (8 * k)) & full) for k, t in enumerate(toks)])
    r = np.stack([ksm.frame(1, 40, 3), ksm.frame(1, 41, 1)])
    kunits = ["op_passthrough", "op_dense_small", "op_kv_strb"]
    s = runtime.open("golden", u)
    img = s.to(img0, name="img")
    with s.program() as prog:
        s.call(w, img)
        s.call(r, img)
    prog.compile(units=kunits)
    g = prog.golden()
    _, after = ksm.run(w, img0)
    assert g["regions"][1] == ksm.golden(r, after).tobytes()  # the reader saw the writes
    assert g["regions"][1] != ksm.golden(r, img0).tobytes()
    for mode in ("seq", "host"):
        out = prog.run_fastsim(mode, build_dir=tmp_path, soft_reset=True)
        assert out["ok"], (mode, out.get("error"), out.get("log_tail"))
        assert out["regions"] == g["regions"], mode
        assert out["hash_list"] == g["hashes"], mode
    s.close()


# ── the gate and the adapter together, both property files live ─────────────────────────

PAIR = DATA / "op_wr_pair"


def _pair(tmp: Path, gate: Path = GATE, gate_props: bool = True) -> dict:
    srcs = [*lib.with_library([gate, kernel.RTL_DIR / "op_wr_adapter.sv"]), *prove.checkers(),
            *([PROPS] if gate_props else []), kernel.FV_DIR / "op_wr_adapter_props.sv",
            PAIR / "op_wr_pair.sv"]
    return cocotb_run.run(top="op_wr_pair", sources=srcs, test_module="test_op_wr_pair",
                          test_dir=PAIR, build_dir=tmp, include_dirs=[op_tb.GEN_DIR])


@needs_cocotb
@pytest.mark.sim
def test_gate_and_adapter_keep_the_beat_stream_legal(tmp_path):
    """A beat shown before its burst's request is taken, then a hold: the adapter's own
    stream check (op_wr_adapter_props, live) holds as well as the gate's."""
    r = _pair(tmp_path)
    assert r["ok"], r.get("log_tail") or r.get("error")


@needs_cocotb
@pytest.mark.sim
def test_gate_and_adapter_catch_a_withdrawn_beat(tmp_path):
    """The gate before the fix, its own properties left out: the adapter's live stream
    check alone fails on the beat the hold withdraws."""
    old, new = MUTATIONS["beat_withdrawn"]
    r = _pair(tmp_path / "b", _mutated(tmp_path, {old: new}), gate_props=False)
    log = (Path(r["build_dir"]) / "run.log").read_text()
    assert r["ok"] is False and "u_adapter.u_props.u_wd_chk.m_valid_held" in log, r


# ── an early beat in the kernel: a beat shown before its request ──────────────────────────


def _early_beat_unit(tmp: Path) -> Path:
    """op_wr_burst reordered so each frame's first beat is shown ``gap`` cycles before its
    burst's request and stays shown until taken (legal: the adapter takes a beat only once
    its burst's AW was accepted); then the request, then the beats back to back. A soft
    reset landing in those ``gap`` cycles holds the unit with a beat shown and no burst
    requested: the case the gate before 2026-11-24 evening withdrew from the adapter."""
    text = BURST_SRC.read_text()
    edits = {
        "        k_d     = '0;\n        state_d = WREQ;":
        "        k_d     = '0;\n        gap_d   = in_data[40+:8];\n"
        "        state_d = (in_data[40+:8] == '0) ? WREQ : GAP;  // beat 0 shown early",
        "        gap_d   = frame_q[40+:8];\n        state_d = (frame_q[40+:8] == '0) ? WDAT : GAP;":
        "        state_d = WDAT;",
        "        if (gap_q == 8'd1) state_d = WDAT;": "        if (gap_q == 8'd1) state_d = WREQ;",
        "        gap_d   = frame_q[40+:8];\n"
        "        state_d = wr_dlast ? OUT : (frame_q[40+:8] == '0) ? WDAT : GAP;":
        "        state_d = wr_dlast ? OUT : WDAT;",
        "  assign wr_dvalid = (state_q == WDAT);":
        "  assign wr_dvalid = (state_q == WDAT) || state_q == GAP || state_q == WREQ;",
    }
    for a, b in edits.items():
        assert a in text, a
        text = text.replace(a, b)
    path = tmp / "op_wr_burst.sv"
    path.write_text(text)
    return path


def _early_beat_job(aborts: range):
    """Calls of four frames (4 beats, 6 cycles of early beat each), one aborted at each
    cycle count of ``aborts``, then one run to the end on beats none of them touches."""
    img = np.random.default_rng(6).integers(0, 256, IMG_BEATS * BB, dtype=np.uint8)
    mem = [(IMG_BASE, img.tobytes()), (OUT_BASE, bytes(1 << 12))]
    calls, xs = [], []
    for k, a in enumerate([*aborts, None]):
        base = 512 if a is None else 16 * (k % 16)
        x = np.stack([wbm.frame(base + 4 * j, 4, gap=6, seed=100 + 4 * k + j)
                      for j in range(4)])
        at = 0x0100_0000 + k * 0x1000
        mem.append((at, x.tobytes()))
        c = {"regs": csr.call_registers(
            unit_index=1, frames=len(x), frame_bytes=BB, cfg_user=0, out_base=OUT_BASE,
            out_bytes=1 << 12, operands=[(at, x.nbytes), (IMG_BASE, img.nbytes), (0, 0),
                                         (0, 0)]),
            "out_base": OUT_BASE, "out_bytes": 1 << 12, "readback": [(IMG_BASE, img.nbytes)]}
        if a is not None:
            c["abort_after"] = a
        calls.append(c)
        xs.append(x)
    return img, xs, mem, calls


@needs_fast
@pytest.mark.sim
@pytest.mark.parametrize("fixed", [True, False], ids=["gate", "gate_before_fix"])
def test_aborts_landing_on_an_early_beat(tmp_path, monkeypatch, fixed):
    """Aborts at 50 cycle counts (90..188 after START), some landing while a beat is shown
    before its request, under write stress, with the adapter's and the gate's property
    files live: the gate keeps the beat stream legal and the last call is bit-exact; the
    gate before the fix (beat withdrawn when the hold begins) trips the adapter's live
    stream check."""
    _burst_unit()
    if not fixed:
        old, new = MUTATIONS["beat_withdrawn"]
        monkeypatch.setattr(kernel, "RTL_DIR",
                            _rtl_dir_with(tmp_path, _mutated(tmp_path, {old: new})))
    unit = _early_beat_unit(tmp_path)
    img, xs, mem, calls = _early_beat_job(range(90, 190, 2))
    props = kernel.sim_props([unit], True)
    srcs = [unit, *(x for x in props if fixed or "op_wr_sr_gate" not in str(x))]
    out = fastsim.simulate(write=WRITE_STRESS, units=["op_passthrough", "op_wr_burst"],
                           mem=mem, calls=calls, extra_sources=srcs,
                           build_dir=tmp_path / "b", soft_reset=True, max_cycles=200_000)
    if not fixed:
        assert not out["ok"]
        assert "u_wd_chk.m_valid_held" in (out.get("log_tail") or out.get("error") or ""), out
        return
    assert out["ok"], out.get("error") or out.get("log_tail")
    r = out["results"]
    assert all(x["aborted"] for x in r[:-1]) and not r[-1]["aborted"]
    assert r[-1]["written"] == xs[-1].tobytes()
    got = np.frombuffer(r[-1]["readback"][0], dtype=np.uint8).reshape(-1, BB)
    _, want = wbm.run(xs[-1], np.zeros(IMG_BEATS * BB, dtype=np.uint8))
    want = want.reshape(-1, BB)
    assert np.array_equal(got[512:528], want[512:528])  # the last call's beats
