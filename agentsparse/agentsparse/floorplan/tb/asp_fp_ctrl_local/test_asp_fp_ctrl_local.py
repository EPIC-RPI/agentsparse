"""cocotb bench of rtl/asp_fp_ctrl_local.sv against model/asp_fp_ctrl_local.py.

Two phases, every output checked every cycle: a task that behaves (the kernel holds
start until the done pulse comes back, the task accepts after a random wait and finishes
after another, sometimes in the same cycle), then random inputs (any order of start,
accept and done, and resets mid-job), which visit every state's every exit."""

import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly

from agentsparse.floorplan.model.asp_fp_ctrl_local import ctrl_local
from agentsparse.flow.tb import value_of


def behaved(r: random.Random, jobs: int) -> list[tuple[int, int, int, int]]:
    """Inputs of a well-behaved kernel and task, open loop: the timing of each job is
    drawn in advance and long enough for the handshake (start held until the done pulse,
    which comes 2 cycles after done; released for a random gap)."""
    seq = [(0, 0, 0, 0)] * 3
    for _ in range(jobs):
        gap = r.randint(0, 3)
        seq += [(1, 0, 0, 0)] * gap
        wait_acc = r.randint(1, 4)  # START is entered one cycle after fsm_start
        same = r.random() < 0.3
        run = 0 if same else r.randint(1, 5)
        seq += [(1, 1, 0, 0)] * wait_acc
        if same:
            seq += [(1, 1, 1, 1)]
        else:
            seq += [(1, 1, 1, 0)] + [(1, 1, 0, 0)] * (run - 1) + [(1, 1, 0, 1)]
        seq += [(1, 1, 0, 0)] * 2  # DONE (the pulse), then WAIT_FALL
        seq += [(1, 0, 0, 0)] * r.randint(1, 3)  # start falls: back to IDLE
    return seq


def random_inputs(r: random.Random, n: int) -> list[tuple[int, int, int, int]]:
    return [(int(r.random() > 0.03), int(r.random() > 0.4), int(r.random() > 0.5),
             int(r.random() > 0.6)) for _ in range(n)]


@cocotb.test()
async def outputs_follow_the_model(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    r = random.Random(11)
    seq = behaved(r, 40) + random_inputs(r, 1500)
    rst, start, acc, done = (list(c) for c in zip(*seq, strict=True))
    want = ctrl_local(rst, start, acc, done)
    pulses = sum(1 for w in want if w and w[1])
    assert pulses > 40, f"the stimulus completes too few jobs ({pulses})"
    await FallingEdge(dut.clk)
    for cyc, (a, b, c, d) in enumerate(seq):
        dut.rst_n.value, dut.fsm_start.value = a, b
        dut.task_accept.value, dut.task_done.value = c, d
        await ReadOnly()
        if want[cyc] is not None:
            got = (value_of(dut.task_start), value_of(dut.done_pulse))
            assert got == want[cyc], f"cycle {cyc}: {got} != {want[cyc]}"
        await FallingEdge(dut.clk)
