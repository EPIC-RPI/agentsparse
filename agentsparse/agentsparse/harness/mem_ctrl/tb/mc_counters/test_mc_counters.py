"""cocotb test of rtl/mc_counters.sv against model/counters.py::counters_trace (random
command events, occupancy and handshakes, one clear in the middle)."""

import random

import cocotb

from agentsparse.harness.mem_ctrl.model.counters import counters_trace
from agentsparse.harness.mem_ctrl.tb.common import P, clocked, reset

NAMES = ("col_first", "row_first", "req_valid", "req_ready", "rsp_valid", "rsp_ready")


@cocotb.test()
async def counters_match_golden(dut):
    idle = dict.fromkeys(("clear", "occ", "cmd_ev", *NAMES), 0)
    await reset(dut, idle)
    rng = random.Random(16)
    inputs = [dict({n: rng.getrandbits(1) for n in NAMES}, clear=int(k == 700),
                   cmd_ev=rng.getrandbits(P["EV_N"]), occ=rng.randrange(P["QUEUE_DEPTH"] + 1))
              for k in range(1500)]
    want = [{"cnt": c} for c in counters_trace(inputs, P)]
    await clocked(dut, inputs, want, {"cnt": P["CNT_W"]})
