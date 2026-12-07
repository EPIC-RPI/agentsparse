"""What every runtime backend refuses, and refuses alike (since 2026-11-25): channels
that are not memory channels, timeouts that are not a positive number of seconds, a soft
reset on a kernel built without one, output tensors of a session on other memory; the
output region every backend programs; ``checked="first"`` per session; the shared session
layer's own guards (row padding, the plan key's dtype, a golden output that does not fit
its dtype, ``load`` under a reused name). No simulator runs here: the sim and fastsim
backends are opened (that compiles nothing) and their call preparation is run in Python.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from agentsparse import runtime
from agentsparse.harness.operator import units as op_units
from agentsparse.harness.operator.model import csr, shell
from agentsparse.runtime import fastsim as rt_fastsim
from agentsparse.runtime import layout as lay
from agentsparse.runtime import sim as rt_sim
from agentsparse.runtime.session import RuntimeCallError

PT = {"N": 32}


def _sim_sessions(tmp_path: Path, **kw):
    return [runtime.open(b, "op_passthrough", params=PT, build_dir=str(tmp_path / b), **kw)
            for b in ("sim", "fastsim")]


# -- channels --------------------------------------------------------------------------


@pytest.mark.parametrize("channel", [-1, 34, 40, 256])
def test_a_channel_that_is_no_memory_is_refused_on_every_host_backend(tmp_path, channel):
    """Before: accepted on golden, sim and fastsim (channel -1 gave a negative address,
    256 aliased DDR[0]); the card refused it with its own message. Now one message, from
    the session layer, on every backend (the card's test is in test_runtime_card_fake)."""
    x = np.zeros((2, 32), np.int8)
    for s in [runtime.open("golden", "op_passthrough", params=PT), *_sim_sessions(tmp_path)]:
        with s:
            with pytest.raises(RuntimeCallError, match="is not a memory channel"):
                s.to(x, channel=channel)
            with pytest.raises(RuntimeCallError, match="is not a memory channel"):
                s.empty((2, 32), np.int8, channel=channel)


def test_memory_channels_and_ddr_banks_are_accepted():
    from agentsparse.harness.operator import memory_plan as mp

    with runtime.open("golden", "op_passthrough", params=PT) as s:
        for ch in (0, 31, mp.DDR_CHANNEL, mp.DDR_CHANNEL + mp.DDR_BANKS - 1):
            assert s.to(np.zeros((2, 32), np.int8), channel=ch).channel == ch


# -- timeouts ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0, -1, "soon", float("nan")])
def test_a_timeout_that_is_no_positive_number_is_refused(bad):
    with runtime.open("golden", "op_passthrough", params=PT) as s, \
            pytest.raises(ValueError, match="positive number of seconds"):
        s.call(np.zeros((2, 32), np.int8), cfg={"timeout_s": bad})


def _job(sess, x, **call):
    """The SimJob the session's next call would simulate (``prepare`` only)."""
    jobs = []

    def run(plan):
        jobs.append(sess.backend.prepare(plan))
        raise _Stop

    sess.backend.run = run
    with pytest.raises(_Stop):
        sess.call(x, **call)
    return jobs[0]


class _Stop(Exception):
    pass


def test_a_fractional_timeout_stays_a_fraction(tmp_path):
    """Before: ``int(timeout_s)``: 0.5 became 0 on sim and fastsim and the call failed at
    once (the card took 0.5 as it is). Also the option's name: ``timeout_s`` as on the
    card, ``timeout`` the same option."""
    x = np.zeros((2, 32), np.int8)
    for s in _sim_sessions(tmp_path):
        with s:
            assert _job(s, x, cfg={"timeout_s": 0.5}).timeout == 0.5
    for s in _sim_sessions(tmp_path, timeout_s=2.5):
        with s:
            assert _job(s, x).timeout == 2.5


def test_fastsim_has_no_poll_limit_unless_asked():
    """No default bound on a fastsim call but its wall clock: real calls run millions of
    cycles (3.6 to 11 M measured), past the cocotb test's 400,000 polls; ``max_cycles=N``
    is the opt-in bound, and the runner is built with exactly what was asked."""
    unit = op_units.get("op_passthrough")
    built = []

    class Runner:
        def __init__(self, **kw):
            built.append(kw)

    import agentsparse.harness.operator.fastsim as drv

    for kw, want in (({}, (None, None)), ({"max_cycles": 5_000_000}, (None, 5_000_000))):
        b = rt_fastsim.FastsimBackend(unit, **kw)
        job = SimpleNamespace(sources=[], include_dirs=[], timeout=1.0)
        orig, drv.Runner = drv.Runner, Runner
        try:
            b._runner(job, 1)
        finally:
            drv.Runner = orig
        assert (built[-1]["max_polls"], built[-1]["max_cycles"]) == want


def test_a_simulation_without_results_says_why():
    """Before: the message was the log tail only, and a timed-out run has none: the error
    read 'simulation of op_passthrough failed:' and nothing after."""
    assert "timed out after 0.5 s" in rt_sim.failure(
        {"ok": False, "error": "fastsim timed out after 0.5 s", "results": []})
    assert "simulation timed out after 2s" in rt_sim.failure(
        {"ok": False, "verdict": {"ok": False, "error": "simulation timed out after 2s"}})
    assert rt_sim.failure({"ok": False}).startswith("no results and no message")


# -- soft reset -------------------------------------------------------------------------


def test_soft_reset_without_it_raises_on_the_simulators_as_on_the_card(tmp_path):
    """Before: 'nothing to clear' on sim and fastsim opened without soft reset, while a
    card bitstream without op_soft_reset raises: a host program passing in simulation
    failed on the card."""
    for s in _sim_sessions(tmp_path):
        with s, pytest.raises(RuntimeCallError, match="has no soft reset"):
            s.soft_reset()
    for s in _sim_sessions(tmp_path, soft_reset=True):
        with s:
            assert "nothing to clear" in s.soft_reset()["soft_reset"]


# -- the output region ------------------------------------------------------------------


def test_the_simulators_program_the_calls_output_bytes(tmp_path):
    """OUT_BYTES is the call's output exactly (the card's is checked in
    test_runtime_card_fake): 4 frames of 32 int8 bytes, one 32-byte beat each."""
    x = np.zeros((4, 32), np.int8)
    for s in _sim_sessions(tmp_path):
        with s:
            assert _job(s, x).call["regs"][csr.OUT_BYTES] == 4 * 32
    with runtime.open("fastsim", "op_passthrough", params=PT, sample_frames=2,
                      build_dir=str(tmp_path / "f")) as s:
        assert _job(s, x).call["regs"][csr.OUT_BYTES] == 2 * 32  # the frames simulated


# -- checked="first" --------------------------------------------------------------------


def _passing_result(job):
    """What a clean simulation of ``job`` returns (the shell model's counters)."""
    call = shell.Call(unit=job.plan.unit.name, frames=len(job.sel),
                      frame_bytes=job.plan.frame_bytes, cfg_user=job.plan.cfg_user,
                      stream=job.stream, expected=job.want, out_bytes=job.cap)
    want = shell.expected_counters(call, job.plan.p)
    counters = {k: v for k, v in want.items() if k not in ("result", "checksum")}
    counters.update(busy_cycles=10, in_busy_cycles=10)
    return {"ok": True, "results": [{"counters": counters, "result": want["result"],
                                     "checksum": want["checksum"],
                                     "status": csr.FEED_IDLE | csr.DRAIN_IDLE,
                                     "written": job.want, "sim_cycles": 10}]}


def test_checked_first_checks_each_sessions_first_call(tmp_path, monkeypatch):
    """Before: the kernel's first call only (``index`` counted every session's calls of
    an ``open_kernel``), so the second unit's protocol was never checked; and a first call
    that failed used the check up. Now: each session's first call, and the next one when
    that call failed. The simulation is replaced by its clean result (shell model)."""
    seen = []
    fail = {"next": False}

    def simulate(self, job):
        seen.append((self.unit.name, job.extra["protocol_checked"]))
        if fail["next"]:
            fail["next"] = False
            return {"ok": False, "results": [], "error": "a planted failure"}
        return _passing_result(job)

    monkeypatch.setattr(rt_fastsim.FastsimBackend, "simulate", simulate)
    with runtime.open_kernel("fastsim", ["op_passthrough", "op_rd_probe"],
                             params={"op_passthrough": PT}, build_dir=str(tmp_path / "k"),
                             checked="first") as k:
        img = k.to(np.zeros(4096, np.uint8))
        x8 = np.zeros((2, 32), np.int8)
        xu = np.zeros((2, 32), np.uint8)
        k.call("op_passthrough", x8)
        k.call("op_passthrough", x8)
        fail["next"] = True
        with pytest.raises(RuntimeCallError, match="a planted failure"):
            k.call("op_rd_probe", xu, img)
        k.call("op_rd_probe", xu, img)
        assert k["op_rd_probe"].counters()["protocol_checked"] is True
        k.call("op_rd_probe", xu, img)
        assert k["op_rd_probe"].counters()["protocol_checked"] is False
    assert seen == [("op_passthrough", True), ("op_passthrough", False),
                    ("op_rd_probe", True), ("op_rd_probe", True), ("op_rd_probe", False)]


def test_checked_first_checks_only_the_first_call_of_a_batch(tmp_path, monkeypatch):
    seen = []

    fail = {"next": False}

    class Done:
        def __init__(self, job):
            self.job, self.fail = job, fail["next"]
            fail["next"] = False

        def result(self):
            if self.fail:
                return {"ok": False, "results": [], "error": "a planted failure"}
            return _passing_result(self.job)

    class Runner:
        def submit(self, mem, calls, checked, timeout=None):
            raise AssertionError("not used")

        def close(self):
            pass

    monkeypatch.setattr(rt_fastsim.FastsimBackend, "_runner", lambda self, job, procs: Runner())

    def submit(self, runner, job):
        seen.append(job.extra["protocol_checked"])
        return Done(job)

    monkeypatch.setattr(rt_fastsim.FastsimBackend, "_submit", submit)
    monkeypatch.setattr("agentsparse.harness.operator.fastsim.available", lambda: (True, ""))
    with runtime.open("fastsim", "op_passthrough", params=PT, checked="first",
                      build_dir=str(tmp_path / "b")) as s:
        fail["next"] = True  # the first batch's checked call fails: the next batch checks
        with pytest.raises(RuntimeCallError, match="a planted failure"):
            s.call_many([(np.zeros((2, 32), np.int8),)] * 2)
        s.call_many([(np.zeros((2, 32), np.int8),)] * 3)
        s.call_many([(np.zeros((2, 32), np.int8),)] * 2)
    assert seen == [True, False, True, False, False, False, False]


# -- the shared session layer --------------------------------------------------------------


def test_row_padding_is_zeroed_over_old_bytes():
    """A pooled or card buffer is not zeroed between uses: ``pack_into`` zeroes every row's
    padding itself (expected bytes written out by hand: two rows of 3 int8, 32-byte
    beats)."""
    dst = np.full(64, 0xEE, np.uint8)
    lay.pack_into(dst, np.array([[1, 2, 3], [4, 5, 6]], np.int8), "row", 32)
    want = bytes([1, 2, 3] + [0] * 29 + [4, 5, 6] + [0] * 29)
    assert dst.tobytes() == want


def test_a_cached_plan_still_checks_the_dtype():
    """The plan key holds each host operand's dtype: a same-shape call of another dtype
    is refused as the first one of that dtype would be (it would reuse the int8 plan
    and stage int16 bytes into it otherwise)."""
    with runtime.open("golden", "op_passthrough", params=PT) as s:
        s.call(np.zeros((2, 32), np.int8))
        with pytest.raises(RuntimeCallError, match="expected int8"):
            s.call(np.zeros((2, 32), np.int16))


def test_a_golden_output_that_does_not_fit_its_dtype_is_refused():
    pt = op_units.get("op_passthrough")
    loud = op_units.OperatorUnit("op_loud", pt.signature,
                                 lambda x, **kw: x.astype(np.int32) * 1000, dict(pt.param_defaults),
                                 pt.cfg_user)
    with runtime.open("golden", loud, params=PT) as s, \
            pytest.raises(RuntimeCallError, match="does not fit int8"):
        s.call(np.ones((2, 32), np.int8))


def test_load_under_a_reused_name_refuses_other_contents():
    """Before: the same name, shape and dtype returned the earlier tensor with its old
    contents (a loop reusing a name kept the first weights)."""
    with runtime.open("golden", "op_dense_small", params={"N_IN": 64}) as s:
        w1 = np.ones((32, 64), np.int8)
        t = s.load("w", w1)
        assert s.load("w", w1.copy()) is t  # the same contents: the same handle
        with pytest.raises(ValueError, match="other contents"):
            s.load("w", np.full((32, 64), 2, np.int8))
        assert np.array_equal(t.cpu(), w1)
        t.free()
        assert np.array_equal(s.load("w", np.full((32, 64), 2, np.int8)).cpu(),
                              np.full((32, 64), 2, np.int8))


def test_load_after_a_write_never_returns_the_written_contents_as_the_loaded_ones():
    """load(w1), write(w2) into it, load(w1) again: before, the same handle came back
    holding w2 (the hash was still w1's)."""
    with runtime.open("golden", "op_dense_small", params={"N_IN": 64}) as s:
        w1, w2 = np.ones((32, 64), np.int8), np.full((32, 64), 2, np.int8)
        t = s.load("w", w1)
        t.write(w2)
        for w in (w1, w2):
            with pytest.raises(ValueError, match="changed by write"):
                s.load("w", w)
        t.free()
        assert np.array_equal(s.load("w", w1).cpu(), w1)


def test_an_out_tensor_of_a_sim_session_is_refused_by_no_other_host_backend(tmp_path):
    """Host-memory backends share the process's arena (the same device): an out tensor of
    a golden session is an out tensor of a fastsim session, as an operand is."""
    with runtime.open("golden", "op_passthrough", params=PT) as g, \
            runtime.open("fastsim", "op_passthrough", params=PT,
                         build_dir=str(tmp_path / "f")) as f:
        job = _job(f, np.zeros((2, 32), np.int8), out=g.empty((2, 32), np.int8))
        assert job.call["out_base"] >= 0


def test_a_simulation_with_results_but_not_ok_raises(tmp_path, monkeypatch):
    """A run that wrote its results and then failed (a protocol rule, an assertion after
    the call) is a failed call, though every result matches the golden model."""
    def simulate(self, job):
        return {**_passing_result(job), "ok": False}

    monkeypatch.setattr(rt_sim.SimBackend, "simulate", simulate)
    with runtime.open("sim", "op_passthrough", params=PT, build_dir=str(tmp_path / "s")) as s:
        with pytest.raises(RuntimeCallError, match="simulation reported a failure"):
            s.call(np.zeros((2, 32), np.int8))
        monkeypatch.setattr(rt_sim.SimBackend, "simulate",
                            lambda self, job: _passing_result(job))
        assert np.array_equal(s.call(np.ones((2, 32), np.int8)), np.ones((2, 32), np.int8))
