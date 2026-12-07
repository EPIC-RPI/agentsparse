"""cocotb test of the protocol monitor on real signals: ``ASP_PLANT`` selects a planted
violation (none, drop, change, toggle: in the RTL stage; fifo_full: pushes into a full
credit FIFO; fifo_depth: the FIFO watched with too small a depth; rsp_last: a response with
``rsp_last`` on the wrong beat; rsp_orphan: a response without a request). The test passes
only when the first violation is the planted rule (``none``: when there is none)."""

import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.lib.monitor import attach

PLANT = os.environ.get("ASP_PLANT", "none")
WANT = {"none": None, "drop": "V1", "change": "V2", "toggle": "V3", "fifo_full": "F5",
        "fifo_depth": "F1", "rsp_last": "R2", "rsp_orphan": "R1"}[PLANT]
BUG = {"drop": 1, "change": 2, "toggle": 3}.get(PLANT, 0)


async def _drive(dut, rng, cycles):
    """The testbench keeps the protocol itself: an offered input word is held until taken."""
    offered = False
    for k in range(cycles):
        if not offered and rng.random() < 0.8:
            offered = True
            dut.in_data.value = rng.getrandbits(16)
            dut.in_last.value = int(rng.random() < 0.1)
        dut.in_valid.value = int(offered)
        dut.out_ready.value = int(rng.random() < 0.5)
        full = PLANT == "fifo_full"
        dut.push_valid.value = int(full or rng.random() < 0.5)
        dut.push_data.value = rng.getrandbits(16)
        dut.pop_ready.value = int(not full and rng.random() < 0.5)
        # one 4-beat request at cycle 10 on tag 1, its responses at cycles 20..23
        dut.req_valid.value = int(k == 10)
        dut.req_addr.value, dut.req_beats.value, dut.req_tag.value = 0x40, 4, 1
        beat = k - 20
        orphan = PLANT == "rsp_orphan" and k == 5
        dut.rsp_valid.value = int(0 <= beat < 4 or orphan)
        dut.rsp_tag.value = 2 if orphan else 1
        dut.rsp_data.value = beat & 0xFFFF
        dut.rsp_last.value = int(beat == (2 if PLANT == "rsp_last" else 3))
        await ReadOnly()
        if offered and int(dut.in_ready.value):
            offered = False
        await RisingEdge(dut.clk)


@cocotb.test()
async def monitor_catches_the_plant(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.bug.value = BUG
    for name in ("in_valid", "out_ready", "push_valid", "pop_ready", "req_valid", "rsp_valid"):
        getattr(dut, name).value = 0
    dut.rst_n.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    depth = 2 if PLANT == "fifo_depth" else 4
    mon = attach(dut, streams=["in", "out"], reqrsp={"max_burst": 16},
                 fifos=[(dut.u_fifo, depth, PLANT == "fifo_full")], strict=False)
    await _drive(dut, random.Random(7), 400)
    await ReadOnly()
    rules = sorted({v.rule for v in mon.violations})
    if WANT is None:
        mon.check()  # raises on any violation
        assert mon.rules()[0].beats > 50, "the stage moved too few words to mean anything"
    else:
        # the planted rule fires first; it may cascade (a misplaced rsp_last leaves the
        # request's last beat an orphan, R1)
        first = mon.violations[0].rule if mon.violations else None
        assert first == WANT and set(rules) <= {WANT, "R1"}, (
            f"plant {PLANT}: wanted {WANT}, monitor found {rules}")
