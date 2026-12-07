"""The operator shell's soft reset (``rtl/op_soft_reset.sv``, ``model/soft_reset.py``):
additive (absent from the kernel top unless asked for) and, in simulation of the whole
kernel on the calibrated HBM model with the protocol monitors on, a call aborted mid-way is
ended by a SOFT_RESET write and the next calls are bit-exact."""

import numpy as np
import pytest

from agentsparse.harness.lib import cocotb_run
from agentsparse.harness.operator import kernel
from agentsparse.harness.operator.model import config, csr, shell
from agentsparse.harness.operator.model import dense_small as ds
from agentsparse.harness.operator.model.soft_reset import FLUSH, IDLE, QUIESCE, soft_reset
from agentsparse.harness.operator.sim.run import simulate

P = config.params()
# 2026-11-23: no longer pinned to bitstream opk3's generated top (sha256
# 1c159103a0747feb..., compared byte for byte on 2026-11-22). The project does not keep
# development bitstreams alive (2026-11-22): the shell RTL behind opk3 now uses library
# modules and hands each unit a registered cell reset (harness/reset.py), and the next
# operator bitstream is built from that RTL. What stays tested: soft reset is additive.
OPK3_UNITS = ["op_passthrough", "op_dense_small", "op_topk_matvec"]


def test_soft_reset_is_additive():
    top = kernel.generate_top("op_krnl", OPK3_UNITS, P)
    assert "soft_reset" not in top and "unit_rst_n" not in top
    assert all("op_soft_reset" not in str(s) for s in kernel.shell_sources())
    sr = kernel.generate_top("op_krnl", OPK3_UNITS, P, soft_reset=True)
    assert "op_soft_reset u_soft_reset" in sr and sr.count(".rst_n(unit_rst_n)") == 3
    assert any(s.name == "op_soft_reset.sv" for s in kernel.shell_sources(soft_reset=True))
    assert csr.SOFT_RESET == 0x018 and csr.SOFT_RESET not in csr.rw_offsets()


def test_golden_walks_the_states():
    write = {"s_awvalid": 1, "s_awready": 1, "s_awaddr": csr.SOFT_RESET, "s_wvalid": 1,
             "s_wready": 1, "s_wdata": 1}
    take = {"s_awready": 0, "s_wready": 0}  # op_csr holds both: the write happens
    busy = {"u_req_valid": 1, "req_ready": 0, "feed_idle": 1, "frames": 3}
    cyc = [{"rst_n": 0}, {"start": 1, **busy}, {**busy, **write}, {**busy, **take},
           {**busy, "req_ready": 1, "out_ready": 1}, {"out_ready": 1, "frames": 3},
           {"out_ready": 1, "frames": 3}, {"out_ready": 1, "frames": 3},
           {"frames": 3}, {"frames": 3}, {"frames": 3}]
    o = soft_reset(cyc)
    states = [x["state"] for x in o]
    assert states[3] == IDLE and states[4] == QUIESCE and FLUSH in states
    assert o[4]["req_valid"] == 1  # a stalled request is not cut ...
    flush = [x for x in o if x["state"] == FLUSH]
    assert sum(x["out_valid"] for x in flush) == 3  # ... three filler frames
    assert sum(x.get("done", 0) for x in o) == 1 and o[-1]["state"] == IDLE
    assert all(x["drain_idle_sr"] == 0 for x in o if x["state"] != IDLE)


AVAILABLE, WHY = cocotb_run.available()


@pytest.mark.hardware
@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
def test_abort_mid_call_then_correct(tmp_path):
    rng = np.random.default_rng(7)
    out_base, mem, calls, checks = 0x2000_0000, [(0x2000_0000, bytes(1 << 16))], [], []
    nxt = [0x0100_0000]

    def add(blob):
        addr = nxt[0]
        nxt[0] += (len(blob) // 4096 + 2) * 4096
        mem.append((addr, blob))
        return addr

    n = 256
    w = rng.integers(-128, 128, (32, n), dtype=np.int8)
    wa = 0x4000_0000
    mem.append((wa, w.T.copy().tobytes()))

    def call(ui, frames, fbytes, user, x, ops, expected, abort=None):
        s = add(x) if x else 0
        c = {"regs": csr.call_registers(
            unit_index=ui, frames=frames, frame_bytes=fbytes, cfg_user=user, out_base=out_base,
            out_bytes=1 << 16, operands=[(s, len(x))] + ops + [(0, 0)] * (3 - len(ops))),
            "out_base": out_base, "out_bytes": 1 << 16}
        if abort is not None:
            c["abort_after"] = abort
        calls.append(c)
        checks.append(shell.Call("u", frames, fbytes, user, x, expected, 1 << 16))

    x0 = rng.integers(-128, 128, (24, n), dtype=np.int8)  # aborted after 150 cycles
    call(1, 24, n, ds.cfg_user(n, False, P), x0.tobytes(), [(wa, w.nbytes)], b"", abort=150)
    x1 = rng.integers(-128, 128, (5, n), dtype=np.int8)
    call(1, 5, n, ds.cfg_user(n, False, P), x1.tobytes(), [(wa, w.nbytes)],
         ds.dense_small(x1, w).astype("<i4").tobytes())
    x2 = rng.integers(-128, 128, (3, 64), dtype=np.int8)  # soft reset long after it ended
    call(0, 3, 64, 0, x2.tobytes(), [], x2.tobytes(), abort=4000)
    x3 = rng.integers(-128, 128, (4, n), dtype=np.int8)
    call(1, 4, n, ds.cfg_user(n, False, P), x3.tobytes(), [(wa, w.nbytes)],
         ds.dense_small(x3, w).astype("<i4").tobytes())
    out = simulate(units=["op_passthrough", "op_dense_small"], mem=mem, calls=calls,
                   build_dir=tmp_path, soft_reset=True)
    assert out["ok"], out.get("verdict")
    r = out["results"]
    assert r[0]["aborted"] and r[0]["status"] & csr.FEED_IDLE
    # the aborted call ended early: some, not all, of its 24 x 4 output beats are the unit's
    assert 0 < r[0]["counters"]["res_beats_delivered"] < 24 * n * 32 // P["BEAT_BYTES"]
    calls_seen = [x["status"] >> csr.CALLS_SHIFT for x in r]
    assert calls_seen == [1, 2, 3, 4]  # every call, the aborted one too, ended once
    for k in (1, 2, 3):
        j = shell.judge(checks[k], r[k], P, r[k]["written"])
        assert j["bit_exact"], (k, j["mismatches"])


def test_golden_gives_up_on_a_hung_unit():
    """A request the memory never takes holds the cut for QUIESCE_MAX cycles at most; then
    the unit is cut and held in reset, and the request stays on the adapter's input, its
    payload unchanged, until taken (before 2026-11-24 evening it was withdrawn: a stream
    violation into the read adapter)."""
    from agentsparse.harness.operator.model.soft_reset import QUIESCE_MAX

    write = {"s_awvalid": 1, "s_awready": 1, "s_awaddr": csr.SOFT_RESET, "s_wvalid": 1,
             "s_wready": 1, "s_wdata": 1}
    hung = {"u_req_valid": 1, "u_req_addr": 0x4000, "u_req_beats": 3, "u_req_tag": 2,
            "req_ready": 0, "u_in_ready": 0, "in_valid": 1}
    cyc = [{"rst_n": 0}, {**hung, **write}, {**hung, "s_awready": 0, "s_wready": 0}]
    cyc += [dict(hung) for _ in range(QUIESCE_MAX + 8)]
    o = soft_reset(cyc)
    q = [i for i, x in enumerate(o) if x["state"] == QUIESCE]
    assert len(q) == QUIESCE_MAX and o[q[-1] + 1]["state"] == FLUSH
    assert all(o[i]["req_valid"] == 1 and o[i]["u_in_valid"] == 1 for i in q)  # passes
    after = o[q[-1] + 1]
    assert after["in_ready"] == 1 and after["unit_rst_n"] == 0  # then cut, in reset
    assert after["req_valid"] == 1 and after["u_req_ready"] == 0  # the request kept
    assert (after["req_addr"], after["req_beats"], after["req_tag"]) == (0x4000, 3, 2)


# ── how many filler frames an abort writes ──────────────────────────────────────────────
# The expected count comes from the call, not from the RTL or its golden: a call of F
# frames whose unit gave k of them before the cut ends with max(F, k) output frames (the
# missing F - k are fillers; a unit that gave more than F gets none) and one done.

def _abort_trace(frames: int, given: int, boundary: bool, tail: int = 40,
                 done_at_cut: bool = False) -> list[dict]:
    """A call of ``frames`` frames; the unit gives ``given`` one-beat frames (taken as
    offered), the host writes SOFT_RESET; ``boundary``: the last of them ends in the very
    cycle the cut happens (QUIESCE -> FLUSH); ``done_at_cut``: the unit's done pulses in
    that cycle too (the done race)."""
    on = {"frames": frames, "out_ready": 1}
    beat = {"u_out_valid": 1, "u_out_last": 1}
    cyc = [{"rst_n": 0}, {"rst_n": 0}, {"start": 1, **on}]
    before = given - 1 if boundary else given
    cyc += [{**on, **beat, "u_out_data": k + 1} for k in range(before)]
    cyc += [{**on, "s_awvalid": 1, "s_awaddr": csr.SOFT_RESET, "s_wvalid": 1, "s_wdata": 1},
            {**on, "s_awready": 0, "s_wready": 0}]  # op_csr holds both: the write happens
    if boundary:  # QUIESCE: this frame's last beat is taken, so both cuts happen now
        cyc.append({**on, **beat, "u_out_data": given, "u_done": int(done_at_cut)})
    return cyc + [dict(on) for _ in range(tail)]


ABORTS = [(3, 3, True), (3, 1, True), (2, 2, True), (3, 2, False), (1, 3, False),
          (4, 6, True)]


def _frames_out(trace: list[dict], outs: list[dict]) -> tuple[int, int, int]:
    """Output frames taken (out_last fired), done pulses, the cycle of the last done."""
    n = d = last = 0
    for k, (i, o) in enumerate(zip(trace, outs, strict=True)):
        if not i.get("rst_n", 1):
            continue
        n += int(bool(o["out_valid"] and i.get("out_ready", 0) and o["out_last"]))
        if o["done"]:
            d, last = d + 1, k
    return n, d, last


def _check_abort(case, trace, outs):
    frames, given, _ = case
    n, d, last = _frames_out(trace, outs)
    assert d == 1, (case, "done pulses", d)
    assert n == max(frames, given), (case, "output frames", n)
    assert last < len(trace) - 5, (case, "the soft reset did not end")


@pytest.mark.parametrize("case", ABORTS)
def test_golden_fills_exactly_the_frames_owed(case):
    trace = _abort_trace(*case)
    _check_abort(case, trace, soft_reset(trace))


def _replay(tmp_path, traces: list[list[dict]]) -> list[list[dict]]:
    """Every trace through rtl/op_soft_reset.sv (one simulation, traces back to back)."""
    import json

    from agentsparse.harness.operator import tb as op_tb

    flat = [c for t in traces for c in t]
    (tmp_path / "trace.json").write_text(json.dumps(flat))
    r = cocotb_run.run(top="op_soft_reset", sources=[kernel.RTL_DIR / "op_soft_reset.sv"],
                       test_module="test_op_soft_reset_replay",
                       test_dir=op_tb.TB_DIR / "op_soft_reset", build_dir=tmp_path / "b",
                       include_dirs=[op_tb.GEN_DIR],
                       env={"ASP_SR_TRACE": str(tmp_path / "trace.json"),
                            "ASP_SR_OUT": str(tmp_path / "out.json")})
    assert r["ok"], r.get("log_tail") or r.get("error")
    got = json.loads((tmp_path / "out.json").read_text())
    out, k = [], 0
    for t in traces:
        out.append(got[k:k + len(t)])
        k += len(t)
    return out


@pytest.mark.sim
@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
def test_rtl_fills_exactly_the_frames_owed(tmp_path):
    traces = [_abort_trace(*c) for c in ABORTS]
    for case, t, o in zip(ABORTS, traces, _replay(tmp_path, traces), strict=True):
        _check_abort(case, t, o)


# The done race: the unit's done pulses in the cycle of the cut. Its done ended the call,
# so nothing belongs to the call after it: no filler, and no second done.
DONE_RACE = [(3, 1), (4, 2), (2, 1)]  # (frames, frames the unit gave)


def _check_done_race(case, trace, outs):
    frames, given = case
    n, d, last = _frames_out(trace, outs)
    assert d == 1, (case, "done pulses", d)
    assert n == given, (case, "output frames (fillers after the unit's done?)", n)
    late = [k for k, (i, o) in enumerate(zip(trace, outs, strict=True))
            if k > last and o["out_valid"] and i.get("out_ready", 0)]
    assert not late, (case, "output after the call's done", late[:3])


@pytest.mark.parametrize("case", DONE_RACE)
def test_golden_adds_nothing_after_the_units_done(case):
    trace = _abort_trace(*case, boundary=True, done_at_cut=True)
    _check_done_race(case, trace, soft_reset(trace))


@pytest.mark.sim
@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
def test_rtl_adds_nothing_after_the_units_done(tmp_path):
    traces = [_abort_trace(*c, boundary=True, done_at_cut=True) for c in DONE_RACE]
    for case, t, o in zip(DONE_RACE, traces, _replay(tmp_path, traces), strict=True):
        _check_done_race(case, t, o)


# ── give up on a hung unit without breaking a stream ───────────────────────────────────
# What must hold comes from the stream contract, not from the RTL or its golden: a request
# or output beat shown and not taken stays shown, payload unchanged, until taken.

def _stall_trace(stall: int, frames: int = 2, tail: int = 60) -> list[dict]:
    """The unit shows request R and output beat D (not a frame's last) with both stalled
    for ``stall`` cycles after a SOFT_RESET write, then the memory and the drain take
    again; the unit (hung) never takes its input."""
    req = {"u_req_valid": 1, "u_req_addr": 0x7000, "u_req_beats": 5, "u_req_tag": 1}
    out = {"u_out_valid": 1, "u_out_data": 0xD, "u_out_last": 0}
    on = {"frames": frames, "in_valid": 1, **req, **out}
    cyc = [{"rst_n": 0}, {"rst_n": 0}, {"start": 1, **on}]
    cyc += [{**on, "s_awvalid": 1, "s_awaddr": csr.SOFT_RESET, "s_wvalid": 1, "s_wdata": 1},
            {**on, "s_awready": 0, "s_wready": 0}]
    cyc += [dict(on) for _ in range(stall)]
    # the memory and the drain take R and D; the unit, cut and in reset from then on,
    # shows nothing more
    go = {"req_ready": 1, "out_ready": 1, "frames": frames}
    return cyc + [{**on, **go}] + [dict(go) for _ in range(tail)]


STALLS = (10, 300)  # within QUIESCE_MAX, and past it (the give-up)


def _late_take_trace(take: int = 420, frames: int = 2, tail: int = 60) -> list[dict]:
    """The give-up with nothing else pending: the unit shows request R (hung: it takes no
    input and shows no output), the read adapter takes nothing until ``take`` cycles after
    the SOFT_RESET write, well after the cut and the fillers; the resident port is idle
    meanwhile. The call may end only once R is taken."""
    req = {"u_req_valid": 1, "u_req_addr": 0x7000, "u_req_beats": 5, "u_req_tag": 1}
    on = {"frames": frames, "in_valid": 1, "out_ready": 1, **req}
    cyc = [{"rst_n": 0}, {"rst_n": 0}, {"start": 1, **on}]
    cyc += [{**on, "s_awvalid": 1, "s_awaddr": csr.SOFT_RESET, "s_wvalid": 1, "s_wdata": 1},
            {**on, "s_awready": 0, "s_wready": 0}]
    # from 20 cycles past the give-up the unit, in reset, shows junk: ignored, the copy kept
    junk = {**on, "u_req_addr": 0xBAD0, "u_req_beats": 2, "u_req_tag": 3}
    cyc += [dict(on) if k < 280 else dict(junk) for k in range(take)]
    go = {"req_ready": 1, "out_ready": 1, "frames": frames}
    return cyc + [{**junk, **go}] + [dict(go) for _ in range(tail)]


def _check_give_up_time(trace, outs):
    """The cut (the unit's reset) comes exactly QUIESCE_MAX cycles after QUIESCE began: the
    write is seen the cycle after its handshakes, QUIESCE starts the cycle after that."""
    from agentsparse.harness.operator.model.soft_reset import QUIESCE_MAX

    w = next(k for k, i in enumerate(trace) if i.get("s_awvalid"))
    cut = next(k for k, o in enumerate(outs) if k > w and not o["unit_rst_n"])
    assert cut == w + 2 + QUIESCE_MAX, (cut, w)


def _check_streams(trace, outs, frames):
    """V1/V2/V3 on the request and output streams the module drives; the request taken
    once with the unit's payload; the call's frames all given; one done."""
    prev = None
    taken = []
    for k, (i, o) in enumerate(zip(trace, outs, strict=True)):
        if not i.get("rst_n", 1):
            prev = None
            continue
        if prev is not None:
            pi, po = prev
            if po["req_valid"] and not pi.get("req_ready", 0):
                assert o["req_valid"], (k, "request withdrawn")
                assert all(o.get(n) == po.get(n) for n in ("req_addr", "req_beats", "req_tag")), \
                    (k, "request payload changed while stalled")
            if po["out_valid"] and not pi.get("out_ready", 0):
                assert o["out_valid"], (k, "output beat withdrawn")
                assert o["out_last"] == po["out_last"], (k, "out_last changed while stalled")
                assert o.get("out_data", o.get("out_zero")) == \
                    po.get("out_data", po.get("out_zero")), (k, "out_data changed")
        if o["req_valid"] and i.get("req_ready", 0):
            taken.append((o.get("req_addr"), o.get("req_beats"), o.get("req_tag")))
        prev = (i, o)
    assert taken == [(0x7000, 5, 1)], taken
    n, d, last = _frames_out(trace, outs)
    assert d == 1 and n == frames, (n, d)
    took = next(k for k, (i, o) in enumerate(zip(trace, outs, strict=True))
                if o.get("req_valid") and i.get("req_ready", 0))
    assert last > took, ("done before the kept request was taken", last, took)


def _stall_traces():
    return [_stall_trace(s) for s in STALLS] + [_late_take_trace()]


@pytest.mark.parametrize("k", range(len(STALLS) + 1))
def test_golden_keeps_the_streams_legal_when_it_gives_up(k):
    trace = _stall_traces()[k]
    outs = soft_reset(trace)
    for o in outs:  # the golden reports whether out_data is zero, not the data
        o["out_data"] = 0 if o.get("out_zero", 1) else -1
    _check_streams(trace, outs, 2)
    if k == len(STALLS):
        _check_give_up_time(trace, outs)


@pytest.mark.sim
@pytest.mark.skipif(not AVAILABLE, reason=f"simulator absent: {WHY}")
def test_rtl_keeps_the_streams_legal_when_it_gives_up(tmp_path):
    traces = _stall_traces()
    outs = _replay(tmp_path, traces)
    for t, o in zip(traces, outs, strict=True):
        _check_streams(t, o, 2)
    _check_give_up_time(traces[-1], outs[-1])
