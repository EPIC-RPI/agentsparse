"""cocotb test of the protocol monitor under ``flow.tb.Bench`` timing (falling-edge
drivers). ``ASP_BUG`` plants a bug in the stage (none, gate: payload gated by ready,
drop: valid dropped while stalled); ``ASP_MODE`` picks how the monitor is attached:
``bench`` (Bench's default), ``attach`` (one ``attach()`` line, as monitor.py documents,
with Bench's own monitor off), ``auto`` (``attach(dut, streams="auto")``: the module's
port streams with their payload from the ports, not the internal ``push_valid`` /
``push_ready`` pair). The stage is a register, so every word comes back in
order; a planted bug must fail the test through the monitor's ProtocolError."""

import os
import random

import cocotb

from agentsparse.flow.tb import Bench, pattern
from agentsparse.harness.lib.monitor import attach

BUG = {"none": 0, "gate": 1, "drop": 2}[os.environ.get("ASP_BUG", "none")]
MODE = os.environ.get("ASP_MODE", "bench")


@cocotb.test()
async def stage_under_monitor(dut):
    bench = Bench(dut, protocol=MODE == "bench")
    dut.bug.value = BUG
    await bench.start(idle={"in_valid": 0, "in_data": 0, "out_ready": 0})
    mon = attach(dut, streams=["in", "out"], fields={"out": ["data", "keep"]}) \
        if MODE == "attach" else attach(dut, streams="auto") if MODE == "auto" else None
    if MODE == "auto":
        assert sorted(r.name.rsplit(".", 1)[1] for r in mon.rules()) == ["in", "out"]
    rng = random.Random(5)
    values = [rng.getrandbits(16) for _ in range(200)]
    sender = cocotb.start_soon(bench.send("in", values, gaps=pattern(rng, 800, 0.3)))
    got, _ = await bench.receive("out", len(values), fields=("data", "keep"),
                                 stalls=pattern(rng, 1600, 0.4))
    await sender
    if BUG != 2:  # a dropped valid loses words; the monitor must have failed the test
        assert [g["data"] for g in got] == values
    mon = mon or bench.monitor
    assert mon is not None, "no protocol monitor ran"
    mon.check()
    out = next(r for r in mon.rules() if r.name.endswith(".out"))
    assert out.beats == len(values) and out.stalls > 20, mon.summary()
