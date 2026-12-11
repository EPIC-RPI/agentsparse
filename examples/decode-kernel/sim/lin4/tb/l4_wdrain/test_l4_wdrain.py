"""cocotb test of hw/rtl/l4_wdrain.sv against model/l4.py::wdrain: frames of 1 to 7
beats with random gaps upstream; a consumer that reads a frame to its last beat, or ends
its run after some beats (cut in the cycle of that beat's handshake; one beat for a run
of no rows) and then waits; the next frame must reach the consumer whole, every
upstream beat must be taken, and nothing may reach the consumer while a rest is dropped."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4_tb import P, l4  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

IDLE = {"u_valid": 0, "u_data": 0, "u_last": 0, "d_ready": 0, "cut": 0}
OUTS = ("u_ready", "d_valid", "d_data", "d_last")


async def _frame(bench, rng, frame, took):
    """One frame through the drain; returns (beats the consumer saw, upstream beats
    taken, cycles a beat reached the consumer while the rest was dropped). The consumer
    pulses cut as row control does: in the cycle of its run's last handshake (a run of no
    rows takes one beat); then it reads nothing more."""
    seen, taken, leaks, k, held, cut_done = [], 0, 0, 0, False, False
    for _ in range(40 * len(frame) + 40):
        offer = k < len(frame) and (held or rng.random() < 0.7)
        ready = int(not cut_done and rng.random() < 0.75)
        # while passing, d_valid is the offer: the handshake is offer and ready
        cut = int(not cut_done and took is not None and bool(offer and ready)
                  and len(seen) + 1 == took)
        drive = {"u_valid": int(offer), "u_data": frame[k] if offer else 0,
                 "u_last": int(k == len(frame) - 1) if offer else 0,
                 "d_ready": ready, "cut": cut}
        got = await bench.peek_many(drive, OUTS)
        moved = offer and got["u_ready"]
        held = offer and not moved
        if cut_done and got["d_valid"]:
            leaks += 1
        if got["d_valid"] and ready:
            seen.append((got["d_data"], got["d_last"]))
        if moved:
            taken += 1
            k += 1
        cut_done = cut_done or bool(cut)
        if k == len(frame):
            break
    await bench.peek_many(IDLE, OUTS)
    return seen, taken, leaks


@cocotb.test()
async def wdrain_matches_golden(dut):
    rng = random.Random(27)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    # the first cycle after reset offers nothing, as the module's upstream in l4_lane (the
    # port slice l4_rslice, U12) guarantees: d_valid is u_valid passed through, so its
    # reset-low rule holds by its source (a framework limitation noted by the study)
    await bench.peek_many(IDLE, OUTS)
    n = 0
    for j in range(120):
        frame = [rng.getrandbits(P["BEAT_W"]) for _ in range(rng.randint(1, 7))]
        mode = j % 3
        took = None if mode == 0 else 1 if mode == 1 else rng.randint(1, len(frame))
        if took == len(frame):
            took = None                          # a run that ends at w_last cuts nothing
        seen, taken, leaks = await _frame(bench, rng, frame, took)
        assert seen == l4.wdrain(frame, took), (j, took, len(frame))
        assert taken == len(frame), (j, taken, len(frame))
        assert leaks == 0, j
        n += 1
    report(vectors=n)
