"""Testbench of the wrapper d_hadq (hw/rtl/d_hadq.sv): the generated RTL on every case of the
task through FIFO models with stalls, and the case list twice with no reset between calls
(tb/dk_fifo_bench.py, one file shared by the seven tasks' testbenches, so that a top switch
changes no file a record consumed); expected values from model/dk_elem.py (via
model/dk_cases.py)."""

import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import dk_fifo_bench  # noqa: E402


@cocotb.test()
async def every_case_under_stalls(dut):
    await dk_fifo_bench.run_task(dut, "d_hadq", stall=0.3, seed=1)


@cocotb.test()
async def back_to_back_without_reset(dut):
    """The case list twice, one reset before the first call only (calls of one kernel run)."""
    await dk_fifo_bench.run_task(dut, "d_hadq", stall=0.3, seed=11, rounds=2)


async def _paced(dut, case, gap: int) -> tuple[int, int, int]:
    """One call of ``case`` with mq words offered every ``gap`` cycles (other inputs at
    once), every output taken at once; returns (cycle of the last mq read, of the last xq
    write, of done). Outputs checked against the golden words (rule G5)."""
    from cocotb.triggers import FallingEdge, ReadOnly
    import dk_elem as D

    ins = {s: list(case.inputs.get(s, [])) for s, d in D.PORTS["d_hadq"] if d == "in"}
    ins["cmd"] = list(case.cmds)
    pos = {s: 0 for s in ins}
    outs = {s: [] for s, d in D.PORTS["d_hadq"] if d == "out"}
    for s in outs:
        getattr(dut, f"{s}_full_n").value = 1
    dut.rst_n.value = 0
    for _ in range(4):
        await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    await FallingEdge(dut.clk)
    dut.blk_start.value = 1
    last_in = last_xq = 0
    nxt = 0
    for cycle in range(40 * 8192):
        for s in ins:
            ok = pos[s] < len(ins[s]) and (s != "mq" or cycle >= nxt)
            getattr(dut, f"{s}_empty_n").value = int(ok)
            getattr(dut, f"{s}_dout").value = ins[s][pos[s]] if ok else 0
        await ReadOnly()
        for s in ins:
            if getattr(dut, f"{s}_empty_n").value == 1 and getattr(dut, f"{s}_read").value == 1:
                pos[s] += 1
                if s == "mq":
                    last_in, nxt = cycle, cycle + gap
        for s in outs:
            if getattr(dut, f"{s}_write").value == 1:
                outs[s].append(int(getattr(dut, f"{s}_din").value))
                if s == "xq":
                    last_xq = cycle
        accepted, finished = dut.blk_accept.value == 1, dut.blk_done.value == 1
        await FallingEdge(dut.clk)
        if accepted:
            dut.blk_start.value = 0
        if finished:
            break
    for s, got in outs.items():
        want = case.run.done if s == "done" else case.run.outputs[s]
        assert got == want, f"rate bench {s}: {len(got)} words, mismatch"
    return last_in, last_xq, cycle


@cocotb.test()
async def rate_of_one_l1b_frame(dut):
    """One fused QUANT of 8,192 elements (the bench case) with mq every 51 cycles (the
    kernel's rate) and back to back: cycles from the first word to the last xq word, and
    the tail after the last mq word (the study's design log, the d_hadq cycle table)."""
    from cocotb.clock import Clock
    import dk_cases
    from config import PARAMS

    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    case = dk_cases.bench_case("d_hadq", PARAMS)["bench"]
    for gap in (51, 1):
        li, lx, done = await _paced(dut, case, gap)
        dut._log.info(f"RATE HQ_SHARE={PARAMS['HQ_SHARE']} gap={gap}: last mq read {li}, "
                      f"last xq {lx}, done {done}, tail {lx - li}")
