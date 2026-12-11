"""cocotb test of hw/rtl/ak_fill.sv: the output frames are model/attn_k.py::fill_stream of
the unit's frames and the flags (a flag of 0: the unit's next frame beat for beat; 1: one
zero beat with last); a unit beat is taken only while a flag of 0 heads the queue; one
done per call, never before the last owed frame has left, even when the unit's done
comes while filler frames are still queued or being pushed. The flag queue is modelled
as asp_fifo presents it (first word visible, a push visible the cycle after), flags pushed
at random times, unit beats offered with gaps and held, output back-pressure at random;
the stream rules on u and out; a reset drops a pending done. AK_FILL = 0 (the negative control nc-no-fill) must fail
here: the expected frames are the requirement, not the planted variant."""

import random

import cocotb
import numpy as np

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, start
from attn_k import BEAT, fill_stream
from tbkit import monitor

IDLE = {"f_have": 0, "f_empty": 0, "u_valid": 0, "u_data": 0, "u_last": 0,
        "out_ready": 0, "u_done": 0}


class Feed:
    def __init__(self, unit_frames, flags, seed, p_push=0.5, p_u=0.7, p_out=0.6,
                 done_lag=0):
        self.rng = random.Random(seed)
        self.beats = [(f[i:i + BEAT], i + BEAT >= len(f)) for f in unit_frames
                      for i in range(0, len(f), BEAT)]
        self.n_beats = len(self.beats)
        self.to_push, self.q = list(flags), []
        self.p_push, self.p_u, self.p_out, self.done_lag = p_push, p_u, p_out, done_lag
        self.offered, self.pushing = False, False
        self.cur, self.got, self.lasts, self.done_cycles = bytearray(), [], [], []
        self.taken, self.cycle, self.armed, self.done_sent = 0, 0, None, False
        self.last_out = -1

    def drive(self, env):
        d = env.dut
        self.cycle += 1
        self.pushing = bool(self.to_push) and self.cycle > 1 and self.rng.random() < self.p_push
        d.f_have.value = int(bool(self.q))
        d.f_empty.value = int(self.q[0]) if self.q else 0
        if not self.offered and self.beats and self.cycle > 1 and self.rng.random() < self.p_u:
            self.offered = True
        d.u_valid.value = int(self.offered)
        if self.offered:
            data, last = self.beats[0]
            d.u_data.value, d.u_last.value = int.from_bytes(data, "little"), int(last)
        d.out_ready.value = int(self.rng.random() < self.p_out)
        # the unit's done: once all its beats were taken and every flag pushed (or with the
        # last push), after done_lag cycles; the filler frames may still be owed
        if self.armed is None and self.taken == self.n_beats and not self.to_push[1:] and \
                (not self.to_push or self.pushing):
            self.armed = self.cycle + self.done_lag
        fire = self.armed is not None and self.cycle >= self.armed and not self.done_sent
        d.u_done.value = int(fire)
        if fire:
            self.done_sent = True

    def sample(self, env):
        d = env.dut
        if self.offered and int(d.u_ready.value):
            assert self.q and self.q[0] == 0, "a unit beat taken while no unit frame is owed"
            self.beats.pop(0)
            self.offered = False
            self.taken += 1
        if int(d.out_valid.value) and int(d.out_ready.value):
            self.cur += int(d.out_data.value).to_bytes(BEAT, "little")
            self.last_out = self.cycle
            if int(d.out_last.value):
                self.got.append(bytes(self.cur))
                self.cur = bytearray()
        if int(d.f_pop.value):
            assert self.q, "a pop of an empty queue"
            self.q.pop(0)
        if self.pushing:
            self.q.append(self.to_push.pop(0))
        if int(d.done.value):
            self.done_cycles.append(self.cycle)


def call(rng, n=60):
    flags = [int(rng.random() < 0.35) for _ in range(n)]
    flags[-3:] = [0, 1, 1]  # the call ends on two filler frames (the done hold)
    frames = [rng.integers(0, 256, BEAT * int(rng.choice([1, 17, 34, 68])),
                           dtype=np.uint8).tobytes() for f in flags if not f]
    return frames, flags


@cocotb.test()
async def frames_match_golden(dut):
    await start(dut, IDLE)
    rng = np.random.default_rng(41)
    mon = None
    for k, kw in enumerate(({}, {"p_push": 1.0, "p_u": 1.0, "p_out": 1.0},
                            {"p_out": 0.15, "done_lag": 0}, {"p_push": 0.1, "done_lag": 3},
                            {"p_u": 0.2, "p_out": 1.0, "done_lag": 1})):
        frames, flags = call(rng)
        f = Feed(frames, flags, 50 + k, **kw)
        env = OperatorUnitEnv(dut, k, hooks=[f])
        if mon is None:
            mon = monitor(env, {"u": ["data", "last"], "out": ["data", "last"]})
        else:
            env.monitors.append(mon)
        want = fill_stream(frames, flags)
        await env.run(200_000, until=lambda e: len(f.done_cycles) >= 1)
        await env.run(20)
        assert f.got == want, (k, len(f.got), len(want))
        assert len(f.done_cycles) == 1, f.done_cycles
        assert f.done_cycles[0] > f.last_out, (f.done_cycles, f.last_out)
        assert not f.q and not f.to_push
    mon.check()


@cocotb.test()
async def reset_clears_a_pending_done(dut):
    """A reset while op_spa's done waits on an owed filler frame drops the call: after the
    reset, with the queue empty, done never comes (found by asp mutate: pend_q's reset
    removed survived the first bench, 2026-11-27)."""
    await start(dut, IDLE)
    quiet = OperatorUnitEnv(dut, 7)
    await quiet.run(2)  # nothing offered in the first cycle after reset (a pass-through)
    dut.f_have.value, dut.f_empty.value, dut.out_ready.value = 1, 1, 0  # a filler owed
    dut.u_done.value = 1
    await quiet.run(1)
    dut.u_done.value = 0
    await quiet.run(3)
    assert int(dut.done.value) == 0, "done while a frame is owed"
    dut.rst_n.value = 0
    dut.f_have.value, dut.f_empty.value = 0, 0  # the queue resets with it: empty
    await quiet.run(2)
    dut.rst_n.value = 1
    seen = 0
    for _ in range(20):
        await quiet.run(1)
        seen += int(dut.done.value)
    assert seen == 0, f"{seen} done pulse(s) after the reset: the pending done survived it"
