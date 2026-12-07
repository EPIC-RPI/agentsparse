"""The simulators' write side made closer to the card, and the shell
fix it exposes.

The memory model used to be kinder than the card: AWREADY/WREADY always high, B one cycle
after WLAST, written bytes visible at once, unwritten bytes zero, no reach check on writes
or on an engine array without binds, and a call's writes checked settled only after an
abort. Now ``fastsim.simulate(..., write={...})`` (and the cocotb ``sim``) give seeded
AW/W back-pressure, B latency and jitter and bytes that land only with their B; every call
must end settled; unwritten bytes read ``POISON``; a master that writes or (engine, no
bind) reads outside its memory fails.

The shell bug this exposed: STATUS.BUSY fell with writes in flight when a writing unit
raised done before its last acknowledgement (the README asks units not to; nothing made
them). The kernel now keeps busy until every burst is acknowledged (``wr_idle``), and an
engine's ``wr_acks`` counts acknowledgements after its done. Expected values here come
from the test unit's own model (``wr_burst_model``) and from the call's definition (one
burst per frame), never from the shell."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from agentsparse.harness.operator import engines, fastsim, memory_plan
from agentsparse.harness.operator.model import config, csr

DATA = Path(__file__).parent / "data"
BURST_SRC = DATA / "op_wr_burst" / "op_wr_burst.sv"
STRB_SRC = DATA / "op_kv_strb" / "op_kv_strb.sv"
sys.path.insert(0, str(DATA / "op_wr_burst"))
sys.path.insert(0, str(DATA / "op_kv_strb"))
import kv_strb_model as ksm  # noqa: E402
import wr_burst_model as wbm  # noqa: E402

P = config.params()
BB = P["BEAT_BYTES"]
FAST, WHY = fastsim.available()
needs_fast = pytest.mark.skipif(not FAST, reason=f"verilator absent: {WHY}")
# the card's write side, roughly: half the cycles not ready, B 20..60 cycles after WLAST
STRESS = {"aw_ready_p": 0.5, "w_ready_p": 0.6, "b_latency": 20, "b_jitter": 40, "seed": 7}
IMG, OUT = 0x0400_0000, 0x2000_0000


def _early_done(tmp: Path) -> Path:
    """op_wr_burst raising done after its last beat, not after its last B (a unit that
    ignores wr_pending: the README forbids it, the shell must still not report idle). It
    also returns each frame before writing it, so the call's last write comes well after
    its last output beat (the drain's own B cannot cover it)."""
    text = BURST_SRC.read_text()
    edits = {"      if (wr_pending == '0) begin": "      if (1'b1) begin  // B not awaited",
             "        k_d     = '0;\n        state_d = WREQ;":
             "        k_d     = '0;\n        state_d = OUT;  // the frame first",
             "        state_d = (left_q == `OP_FRAMES_W'(1)) ? BWAIT : DESC;":
             "        state_d = WREQ;  // then its burst",
             "        state_d = wr_dlast ? OUT : (frame_q[40+:8] == '0) ? WDAT : GAP;":
             "        state_d = wr_dlast ? ((left_q == '0) ? BWAIT : DESC)"
             " : (frame_q[40+:8] == '0) ? WDAT : GAP;",
             "in_last, req_ready, rsp_valid, rsp_data, rsp_tag, rsp_last};":
             "in_last, req_ready, rsp_valid, rsp_data, rsp_tag, rsp_last, wr_pending};"}
    for a, b in edits.items():
        assert a in text, a
        text = text.replace(a, b)
    path = tmp / "op_wr_burst.sv"
    path.write_text(text)
    return path


def _calls(xs, img, base=IMG):
    mem = [(base, img.tobytes()), (OUT, bytes(1 << 12))]
    calls = []
    for k, x in enumerate(xs):
        at = 0x0100_0000 + k * 0x1_0000
        mem.append((at, x.tobytes()))
        calls.append({"regs": csr.call_registers(
            unit_index=1, frames=len(x), frame_bytes=x.shape[1], cfg_user=0, out_base=OUT,
            out_bytes=1 << 12, operands=[(at, x.nbytes), (base, img.nbytes), (0, 0), (0, 0)]),
            "out_base": OUT, "out_bytes": 1 << 12, "readback": [(base, img.nbytes)]})
    return mem, calls


def _job():
    img = np.random.default_rng(3).integers(0, 256, 256 * BB, dtype=np.uint8)
    # each call's last frame: 16 beats, 4 idle cycles before each (its write ends some
    # 80 cycles after the frame's output: more than the B latency's spread)
    xs = [np.stack([wbm.frame(16 * k, 1 + 5 * k, gap=k % 2, seed=k) for k in range(3)]
                   + [wbm.frame(64, 16, gap=4, seed=3)]),
          np.stack([wbm.frame(128 + 4 * k, 4, seed=10 + k) for k in range(4)]
                   + [wbm.frame(192, 16, gap=4, seed=14)])]
    return img, xs


@needs_fast
@pytest.mark.sim
def test_a_conforming_writer_under_write_stress(tmp_path):
    """op_wr_burst (waits for its acknowledgements): bit-exact in its image after each
    call under the ideal and the stressed write side; the stress costs cycles."""
    img, xs = _job()
    mem, calls = _calls(xs, img)
    cycles = []
    for write in (None, STRESS):
        out = fastsim.simulate(units=["op_passthrough", "op_wr_burst"], mem=mem, calls=calls,
                               extra_sources=[BURST_SRC], build_dir=tmp_path, write=write)
        assert out["ok"], (write, out.get("error") or out.get("log_tail"))
        state = img
        for k, r in enumerate(out["results"]):
            y, state = wbm.run(xs[k], state)
            assert r["written"] == y.tobytes() and r["readback"][0] == state.tobytes(), k
        cycles.append(sum(r["sim_cycles"] for r in out["results"]))
    assert cycles[1] > cycles[0], cycles  # the stressed write side is slower


@needs_fast
@pytest.mark.sim
def test_busy_until_every_write_is_acknowledged(tmp_path):
    """A writer that raises done before its last B: with the B latency of the stressed
    model the host would see STATUS idle with bursts in flight (and the next call or the
    host read memory still being written); the call must end settled and every call's
    image be the unit's."""
    img, xs = _job()
    mem, calls = _calls(xs, img)
    out = fastsim.simulate(units=["op_passthrough", "op_wr_burst"], mem=mem, calls=calls,
                           extra_sources=[_early_done(tmp_path)], build_dir=tmp_path / "b",
                           write=STRESS)
    assert out["ok"], out.get("error") or out.get("log_tail")
    state = img
    for k, r in enumerate(out["results"]):
        _, state = wbm.run(xs[k], state)
        assert r["readback"][0] == state.tobytes(), k
        assert r["status"] & csr.DRAIN_IDLE  # idle again: drain and writes done


@needs_fast
@pytest.mark.sim
def test_engine_wr_acks_count_every_burst(tmp_path):
    """Two engines of the early-done writer under write stress: each call ends settled and
    each engine's wr_acks is its number of bursts (one per frame; frame f on engine
    f mod 2), the ones acknowledged after its done included."""
    n, pcs = 2, [8, 9]
    rng = np.random.default_rng(5)
    imgs = [rng.integers(0, 256, 256 * BB, dtype=np.uint8) for _ in range(n)]
    bases = [memory_plan.sim_base(c) for c in pcs]
    tables = engines.table_registers([[(b, im.nbytes), (0, 0), (0, 0)]
                                      for b, im in zip(bases, imgs, strict=True)])
    xs = [np.stack([wbm.frame(16 * (k // 2), 1 + 3 * k, seed=k) for k in range(4)]
                   + [wbm.frame(64, 16, gap=4, seed=4), wbm.frame(64, 16, gap=4, seed=5)]),
          np.stack([wbm.frame(96 + 8 * (k // 2), 8, gap=4, seed=20 + k) for k in range(4)])]
    mem = [*((b, im.tobytes()) for b, im in zip(bases, imgs, strict=True)),
           (OUT, bytes(1 << 12))]
    calls = []
    for k, x in enumerate(xs):
        at = 0x0100_0000 + k * 0x1_0000
        mem.append((at, x.tobytes()))
        regs = csr.call_registers(unit_index=1, frames=len(x), frame_bytes=BB, cfg_user=0,
                                  out_base=OUT, out_bytes=1 << 12,
                                  operands=[(at, x.nbytes), (0, 0), (0, 0), (0, 0)])
        regs.update(tables)
        calls.append({"regs": regs, "out_base": OUT, "out_bytes": 1 << 12,
                      "readback": [(b, im.nbytes) for b, im in zip(bases, imgs, strict=True)]})
    out = fastsim.simulate(units=["op_passthrough", "op_wr_burst"], mem=mem, calls=calls,
                           extra_sources=[_early_done(tmp_path)], build_dir=tmp_path / "b",
                           engines={"op_wr_burst": {"n": n, "pcs": pcs}}, write=STRESS)
    assert out["ok"], out.get("error") or out.get("log_tail")
    state = list(imgs)
    for k, r in enumerate(out["results"]):
        per = engines.decode_counters(r["counters"], n)
        for e in range(n):
            _, state[e] = wbm.run(xs[k][e::n], state[e])
            assert r["readback"][e] == state[e].tobytes(), (k, e)
            assert per[e]["wr_acks"] == len(xs[k][e::n]), (k, e, per[e])


@needs_fast
@pytest.mark.sim
def test_a_write_outside_the_bound_memory_fails(tmp_path):
    """--bind res=DDR[0]: the writer's image (and so its writes) sit in HBM; the memory
    refuses the first AW there, as it refuses a read."""
    img, xs = _job()
    mem, calls = _calls(xs[:1], img)
    for c in calls:
        c.pop("readback")
    out = fastsim.simulate(units=["op_passthrough", "op_wr_burst"], mem=mem, calls=calls,
                           extra_sources=[BURST_SRC], build_dir=tmp_path,
                           memory={"res": "DDR[0]"})
    assert not out["ok"]
    assert "AW addr" in (out.get("error") or "") and "outside" in out["error"], out


@needs_fast
@pytest.mark.sim
def test_an_engine_without_a_bind_reads_only_its_channel(tmp_path):
    """An engine array, no --bind: engine 0 is on HBM[8]; its operand table points into
    HBM[0], which only the shell's masters reach. Before, nothing checked it."""
    n, pcs = 1, [8]
    img = np.random.default_rng(1).integers(0, 256, 64 * BB, dtype=np.uint8)
    tables = engines.table_registers([[(IMG, img.nbytes), (0, 0), (0, 0)]])
    x = np.stack([wbm.frame(0, 4, seed=1)])
    at = 0x0100_0000
    regs = csr.call_registers(unit_index=1, frames=1, frame_bytes=BB, cfg_user=0,
                              out_base=OUT, out_bytes=1 << 12,
                              operands=[(at, x.nbytes), (0, 0), (0, 0), (0, 0)])
    regs.update(tables)
    out = fastsim.simulate(units=["op_passthrough", "op_wr_burst"],
                           mem=[(IMG, img.tobytes()), (OUT, bytes(1 << 12)), (at, x.tobytes())],
                           calls=[{"regs": regs, "out_base": OUT, "out_bytes": 1 << 12}],
                           extra_sources=[BURST_SRC], build_dir=tmp_path,
                           engines={"op_wr_burst": {"n": n, "pcs": pcs}})
    assert not out["ok"]
    assert "outside the memory" in (out.get("error") or ""), out


def test_reach_ranges_cover_an_engine_array_without_binds():
    s = engines.spec_for(["op_passthrough", "op_wr_burst"], {"op_wr_burst": 2},
                         wr_units=["op_wr_burst"])
    r = fastsim.reach_ranges(s, None, P)
    assert {k for k, _, _ in r} == {0, 1, 2, 3, 4}  # in, res, out, e0, e1
    e0 = [(lo, hi) for k, lo, hi in r if k == 3]
    assert e0 == [(memory_plan.sim_base(8), memory_plan.sim_base(8) + memory_plan.capacity(8))]
    assert fastsim.reach_ranges(None, None, P) == []  # the plain kernel: as before


@needs_fast
@pytest.mark.sim
def test_bytes_nobody_wrote_are_not_zero(tmp_path):
    """A masked append into a beat outside the host's image: the bytes the strobe leaves
    are POISON (card memory is not zeroed), not 0."""
    # here, not at the top: sim.env imports cocotb, and the file's ci-tier test runs where
    # there is none
    from agentsparse.harness.memory_path.sim.env import POISON

    full = (1 << BB) - 1
    img = np.zeros(4 * BB, dtype=np.uint8)
    tok = bytes(range(1, BB + 1))
    strb = 0x0000FFFF & full  # the low half of the beat
    x = np.stack([ksm.frame(0, 8, data=tok, strb=strb)])  # beat 8: past the 4-beat image
    mem, calls = _calls([x], img)
    calls[0]["readback"] = [(IMG + 8 * BB, BB)]
    out = fastsim.simulate(units=["op_passthrough", "op_kv_strb"], mem=mem, calls=calls,
                           extra_sources=[STRB_SRC], build_dir=tmp_path)
    assert out["ok"], out.get("error") or out.get("log_tail")
    got = out["results"][0]["readback"][0]
    assert got[:16] == tok[:16] and got[16:] == bytes([POISON]) * (BB - 16), got.hex()


@pytest.mark.slow_sim  # the cocotb kernel simulation: nightly (as `hardware` beside a
@needs_fast            # Verilator gate it read as eda and ran in the merge tier)
def test_write_stress_equals_sim(tmp_path):
    """The stressed write side is the same in both simulators: every counter, cycle count
    and written byte of the conforming writer agree (the draws are made in one order)."""
    from agentsparse.harness.lib import cocotb_run
    from agentsparse.harness.operator.sim.run import simulate

    if not cocotb_run.available()[0]:
        pytest.skip("cocotb absent")
    img, xs = _job()
    mem, calls = _calls(xs, img)
    kw = {"units": ["op_passthrough", "op_wr_burst"], "mem": mem, "calls": calls,
          "extra_sources": [BURST_SRC], "write": STRESS}
    f = fastsim.simulate(build_dir=tmp_path / "f", **kw)
    s = simulate(build_dir=tmp_path / "s", **kw)
    assert f["ok"] and s["ok"], (f.get("error"), s.get("verdict"))
    for a, b in zip(f["results"], s["results"], strict=True):
        assert a["sim_cycles"] == b["sim_cycles"] and a["counters"] == b["counters"]
        assert a["written"] == b["written"] and a["readback"] == b["readback"]
