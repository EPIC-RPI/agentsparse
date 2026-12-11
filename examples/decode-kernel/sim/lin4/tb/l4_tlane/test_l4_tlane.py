"""cocotb test of hw/rtl/l4_tlane.sv (a lane group as a task) against
model/l4.py::lane_session: every lane's tagged stream of the engine session (from
model/l4c.py::tfork: activation words, and run words carrying the port, layer and rows)
with its weight frames, random gaps and stalls; lane 0 and the last lane, one after the
other without reset between sessions; one done for each of a session's four calls
(start held high), never before the rows of the runs before its END have left."""

import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4c_tb import P, l4c, session  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

NP = P["NP"]
IDLE = {"start": 1, "lx_valid": 0, "lx_data": 0, "lx_last": 0, "w_valid": 0, "w_data": 0, "w_last": 0,
        "o_ready": 0}


async def _watch_done(dut, log, stop):
    """At each done: the output frames (words with last) taken so far."""
    frames = 0
    while not stop[0]:
        await ReadOnly()
        if int(dut.done.value):
            log.append(frames)
        frames += int(dut.o_valid.value) and int(dut.o_ready.value) and int(dut.o_last.value)
        await FallingEdge(dut.clk)


@cocotb.test()
async def lane_task_matches_golden(dut):
    rng = random.Random(93)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    cmds, xs, ws = session(NP)
    d = l4c.decode(cmds, xs, ws)
    lanes, _ = l4c.tfork(l4c.tagged(d), NP)
    n = 0
    # the runs before each END: the call is done only when their last rows have left
    runs_at_end, r = [], 0
    for c in cmds:
        r += c & 0xFF == 2
        if c & 0xFF == 0xFF:
            runs_at_end.append(r)
    for i, k in enumerate(sorted({0, NP - 1})):
        want = l4c.lane_words(d, ws, k, NP)
        log, stop = [], [False]
        cocotb.start_soon(_watch_done(dut, log, stop))
        recv = cocotb.start_soon(bench.receive("o", len(want), fields=("data", "last"),
                                               stall_p=0.3, rng=random.Random(k)))
        wsend = cocotb.start_soon(bench.send(
            "w", [{"data": w, "last": la} for run in ws for w, la in run[k]], idle_p=0.2,
            rng=random.Random(k + 7)))
        await bench.send("lx", [{"data": w, "last": la} for w, la in lanes[k]], idle_p=0.2,
                         rng=rng)
        await wsend
        got, _ = await recv
        assert [(g["data"], g["last"]) for g in got] == want, k
        for _ in range(8):                             # the last END's done
            await FallingEdge(dut.clk)
        stop[0] = True
        await FallingEdge(dut.clk)
        assert log == runs_at_end and len(log) == 4, (log, runs_at_end)
        n += len(want)
    report(vectors=n)
