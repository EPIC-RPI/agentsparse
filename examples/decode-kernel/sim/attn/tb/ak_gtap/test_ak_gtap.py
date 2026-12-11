"""cocotb test of hw/rtl/ak_gtap.sv: every input beat passes to the u side unchanged and in
order; one flag is pushed per frame, with the frame's last beat, its value
model/attn_k.py::gtap_flags of the frame (one beat, or g = 0 in beat 1); no beat passes,
and nothing is pushed, while the queue has no room. Frames of every length class
(one beat, two, a whole D = 64 frame, longer) and g from 0 to 7, under random input gaps,
u back-pressure and room drops; then a reset in the middle of a frame (the next frame's
first beat is a first beat again); the stream rules on both streams."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, start
from attn_k import BEAT, G_BYTE, gtap_flags
from tbkit import monitor

G_MAX = PARAMS["G_MAX"]
IDLE = {"in_valid": 0, "in_data": 0, "in_last": 0, "u_ready": 0, "f_room": 0}


def frames(rng, n):
    out = []
    for i in range(n):
        beats = [1, 2, 2 + 2 * G_MAX, 3, 2 + 2 * G_MAX + 5][int(rng.integers(0, 5))]
        row = bytearray(rng.integers(0, 256, beats * BEAT, dtype=np.uint8).tobytes())
        if beats > 1 and rng.random() < 0.4:
            row[G_BYTE] = 0
        out.append(bytes(row))
    return out


class Feed:
    """Offers the frames' beats (held until taken), drives u_ready at random and f_room
    from a model of the queue (DEPTH entries, popped at random: room rises at any time and
    falls only with a push, as asp_fifo's push_ready), logs the u beats and the pushes,
    and checks the room rule each cycle."""

    DEPTH = 2

    def __init__(self, rows, seed, p_in=0.7, p_u=0.6, p_room=0.6):
        self.beats = [(r[i:i + BEAT], i + BEAT >= len(r)) for r in rows for i in
                      range(0, len(r), BEAT)]
        self.rng, self.p_in, self.p_u, self.p_room = random.Random(seed), p_in, p_u, p_room
        self.offered, self.got, self.flags, self.room, self.occ = False, [], [], 0, 0
        self.cycle = 0  # nothing offered in the first cycle after reset (a pass-through:
        # u_valid is in_valid)

    def drive(self, env):
        d = env.dut
        self.cycle += 1
        if (not self.offered and self.beats and self.cycle > 1
                and self.rng.random() < self.p_in):
            self.offered = True
        d.in_valid.value = int(self.offered)
        if self.offered:
            data, last = self.beats[0]
            d.in_data.value, d.in_last.value = int.from_bytes(data, "little"), int(last)
        d.u_ready.value = int(self.rng.random() < self.p_u)
        if self.occ and self.rng.random() < self.p_room:  # the consumer pops one flag
            self.occ -= 1
        self.room = int(self.occ < self.DEPTH)
        d.f_room.value = self.room

    def sample(self, env):
        d = env.dut
        if int(d.u_valid.value) and int(d.u_ready.value):
            self.got.append((int(d.u_data.value).to_bytes(BEAT, "little"), bool(int(d.u_last.value))))
            assert int(d.in_ready.value), "a u beat taken without the input handshake"
            assert self.room, "a beat passed while the queue had no room"
        if self.offered and int(d.in_ready.value):
            self.beats.pop(0)
            self.offered = False
        push = int(d.f_push.value)
        if push:
            assert self.room, "a flag pushed while the queue had no room"
            assert int(d.u_last.value) and int(d.u_valid.value) and int(d.u_ready.value)
            self.flags.append(int(d.f_empty.value))
            self.occ += 1


async def run_rows(dut, rows, seed, mon=None, **kw):
    f = Feed(rows, seed, **kw)
    env = OperatorUnitEnv(dut, seed, hooks=[f])
    if mon is None:
        mon = monitor(env, {"in": ["data", "last"], "u": ["data", "last"]})
    else:
        env.monitors.append(mon)
    n = sum(-(-len(r) // BEAT) for r in rows)
    await env.run(200_000, until=lambda e: len(f.got) == n and len(f.flags) == len(rows))
    await env.run(3)
    want = [(r[i:i + BEAT], i + BEAT >= len(r)) for r in rows for i in range(0, len(r), BEAT)]
    assert f.got == want
    assert f.flags == gtap_flags(rows), (f.flags, gtap_flags(rows))
    return mon


@cocotb.test()
async def flags_match_golden(dut):
    await start(dut, IDLE)
    rng = np.random.default_rng(31)
    mon = None
    for k, kw in enumerate(({}, {"p_in": 1.0, "p_u": 1.0, "p_room": 1.0},
                            {"p_in": 1.0, "p_u": 0.2, "p_room": 0.9},
                            {"p_in": 0.3, "p_u": 1.0, "p_room": 0.1})):
        mon = await run_rows(dut, frames(rng, 120), 40 + k, mon, **kw)
    mon.check()


@cocotb.test()
async def reset_mid_frame(dut):
    """A reset after a frame's first two beats (g of that frame non-zero): the next beat
    offered is a new frame's first beat, and a one-beat frame then gets the flag 1."""
    await start(dut, IDLE)
    rng = np.random.default_rng(37)
    row = bytearray(rng.integers(0, 256, (2 + 2 * G_MAX) * BEAT, dtype=np.uint8).tobytes())
    row[G_BYTE] = 3
    f = Feed([bytes(row)], 1, p_in=1.0, p_u=1.0, p_room=1.0)
    env = OperatorUnitEnv(dut, 1, hooks=[f])
    await env.run(200, until=lambda e: len(f.got) == 2)
    for n, v in IDLE.items():
        getattr(dut, n).value = v
    dut.rst_n.value = 0
    quiet = OperatorUnitEnv(dut, 2)
    await quiet.run(2)
    dut.rst_n.value = 1
    await quiet.run(1)
    rows = [bytes(rng.integers(0, 256, BEAT, dtype=np.uint8).tobytes()), bytes(row)]
    await run_rows(dut, rows, 3)
