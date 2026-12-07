"""cocotb bench of the vendored PULP `fifo_v3` (fixture rtl/tbw_fifo_v3.sv) against a cycle
model: random pushes (never when full) and pops (never when empty), checking data, full,
empty and usage every cycle, fall-through mode included."""

from collections import deque

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly
from tbx import P, rng

from agentsparse.flow.tb import Bench, value_of

W = int(P.get("W", 8))
D = int(P.get("DEPTH", 4))
FT = bool(P.get("FALL_THROUGH", 0))
AD = max(1, (D - 1).bit_length()) if D > 1 else 1


@cocotb.test()
async def matches_cycle_model(dut):
    bench = Bench(dut)
    await bench.start(idle={"push": 0, "pop": 0, "push_data": 0})
    r = rng()
    q: deque[int] = deque()
    saw_full = saw_empty = False
    for phase in range(4):
        p_push, p_pop = [(0.9, 0.2), (0.2, 0.9), (0.5, 0.5), (0.8, 0.8)][phase]
        for cyc in range(400):
            data = r.getrandbits(W)
            full = len(q) == D
            push = (r.random() < p_push) and not full
            empty = len(q) == 0 and not (FT and push)
            pop = (r.random() < p_pop) and not empty
            dut.push.value, dut.push_data.value, dut.pop.value = int(push), data, int(pop)
            await ReadOnly()
            assert value_of(dut.full) == int(full), f"phase {phase} cycle {cyc}: full"
            assert value_of(dut.empty) == int(empty), f"phase {phase} cycle {cyc}: empty"
            assert value_of(dut.usage) == len(q) % (1 << AD), f"cycle {cyc}: usage"
            if not empty:
                head = data if (FT and not q and push) else q[0]
                assert value_of(dut.pop_data) == head, f"phase {phase} cycle {cyc}: data"
            if FT and not q and push and pop:
                pass  # passes straight through
            else:
                if push:
                    q.append(data)
                if pop:
                    q.popleft()
            saw_full |= full
            saw_empty |= len(q) == 0
            await FallingEdge(dut.clk)
    assert saw_full and saw_empty, "stimulus did not reach both corners"
