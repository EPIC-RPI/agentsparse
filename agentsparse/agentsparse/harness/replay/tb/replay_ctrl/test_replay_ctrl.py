"""cocotb test of rtl/replay_ctrl.sv against model/replay.py::schedule and ::job_cycles.

Several jobs of different shapes, back to back: the addresses issued, the tags one cycle
later and the done cycle all come from the golden functions. Parameters from
``ASP_REPLAY_PARAMS`` (JSON file, cell sidecar in ``CELL``).
"""

from __future__ import annotations

import json
import os

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from agentsparse.harness import cells
from agentsparse.harness.replay.model import replay as golden

with open(os.environ["ASP_REPLAY_PARAMS"]) as _fh:
    P = json.load(_fh)
CELL = cells.load(P["CELL"], P.get("CELL_PARAMS"))  # the cell at the run's point


@cocotb.test()
async def ctrl_matches_schedule(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    dut.rst_n.value = 0
    dut.start.value = 0
    dut.cfg_chunks.value = 1
    dut.cfg_rows.value = 1
    for _ in range(3):
        await RisingEdge(dut.clk)
    await Timer(1, unit="ns")
    dut.rst_n.value = 1
    for rows, n_chunks in ((1, 1), (3, 2), (2, 5), (4, 1 << int(P["ACT_AW"]))):
        want = golden.schedule(rows, n_chunks)
        want_done = golden.job_cycles(rows, n_chunks, CELL.latency)
        dut.cfg_chunks.value = n_chunks
        dut.cfg_rows.value = rows
        dut.start.value = 1
        issued, tags, cycle = [], [], 0
        while True:
            await RisingEdge(dut.clk)
            cycle += 1
            await Timer(1, unit="ns")
            dut.start.value = 0
            await ReadOnly()
            if int(dut.tag_valid.value):
                tags.append((bool(dut.tag_first.value), bool(dut.tag_last.value),
                             int(dut.tag_row.value)))
            if int(dut.done.value):
                break
            if int(dut.busy.value) and len(issued) < len(want) and cycle <= len(want):
                issued.append((int(dut.act_addr.value), int(dut.wt_addr.value)))
            assert cycle < want_done + 5, "no done"
        assert cycle == want_done, f"{rows}x{n_chunks}: done after {cycle}, want {want_done}"
        assert issued == [(a, w) for a, w, *_ in want], f"{rows}x{n_chunks}: addresses"
        assert tags == [(f, la, r) for _, _, f, la, r in want], f"{rows}x{n_chunks}: tags"
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
