"""cocotb bench of the vendored fable5_llm `fx_silu` (fixture rtl/tbw_fx_silu.sv): a
pipeline taking one Q12 input a cycle under `in_valid` (no ready), out_valid and out_y
LATENCY cycles later. Expected values from model/fable5_fx.py::silu_q only.

`ASP_TB_PARAMS` `RANGE`: `table` (default) feeds every input of the interpolated table
range and 1024 beyond each end, [-16 - 0.25, 16 + 0.25) in Q12 (133,120 inputs, the
rail at +8.0 included), plus both ends of the 21-bit range and 2,000 random inputs
outside it; `full` feeds all 2**21 inputs. `IDLE` is the probability of a cycle without
input (junk on in_x then). Checked every cycle: out_valid is in_valid delayed by LATENCY,
out_y the golden value of that input; after LATENCY idle cycles out_valid is low (the
pipeline flushes itself; its valid registers have no reset, so the cell's outputs
are not defined for the first LATENCY cycles after power-up, reset or not).
"""

from collections import deque

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly
from tbx import P, rng

from agentsparse.flow.tb import Bench, report, value_of
from agentsparse.harness.lib.model.fable5_fx import SILU_LATENCY, silu_q

LATENCY = SILU_LATENCY
X_MIN, X_MAX = -(1 << 20), (1 << 20) - 1


def inputs(r) -> list[int]:
    if P.get("RANGE", "table") == "full":
        xs = list(range(X_MIN, X_MAX + 1))
        r.shuffle(xs)
        return xs
    edge = (16 << 12) + 1024
    xs = list(range(-edge, edge))
    xs += [X_MIN, X_MIN + 1, X_MAX - 1, X_MAX]
    xs += [r.choice((-1, 1)) * r.randrange(edge, 1 << 20) for _ in range(2000)]
    return [x for x in xs if X_MIN <= x <= X_MAX]


@cocotb.test()
async def every_input_in_range_bit_exact(dut):
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "in_x": 0})
    r = rng()
    idle_p = float(P.get("IDLE", 0.2))
    xs = inputs(r)
    sent: deque = deque([None] * LATENCY)  # what entered LATENCY cycles ago (None: unknown)
    i = checked = cycles = 0
    while i < len(xs) or any(s is not None and s is not False for s in sent):
        if i < len(xs) and r.random() >= idle_p:
            dut.in_valid.value = 1
            dut.in_x.value = xs[i] & ((1 << 21) - 1)
            sent.append(xs[i])
            i += 1
        else:
            dut.in_valid.value = 0
            dut.in_x.value = r.getrandbits(21)
            sent.append(False)
        await ReadOnly()
        want = sent.popleft()
        ov = value_of(dut.out_valid)
        if want is not None:  # the first LATENCY cycles after start are not defined
            if want is False:
                assert ov == 0, f"cycle {cycles}: out_valid high with no input {LATENCY} back"
            else:
                assert ov == 1, f"cycle {cycles}: out_valid low for x={want}"
                got = value_of(dut.out_y, signed=True)
                assert got == silu_q(want), f"x={want}: got {got}, want {silu_q(want)}"
                checked += 1
        await FallingEdge(dut.clk)
        cycles += 1
    assert checked == len(xs)
    report(cycles=cycles, elems=len(xs), vectors=len(xs), latency_cycles=LATENCY)


@cocotb.test()
async def back_to_back_and_flush(dut):
    """Every cycle an input (no gap), then LATENCY idle cycles: out_valid falls exactly
    LATENCY cycles after the last input and stays low."""
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "in_x": 0})
    for _ in range(LATENCY):
        await FallingEdge(dut.clk)
    r = rng(2)
    xs = [r.randrange(X_MIN, X_MAX + 1) for _ in range(300)]
    got = []
    for cyc in range(len(xs) + 3 * LATENCY):
        if cyc < len(xs):
            dut.in_valid.value = 1
            dut.in_x.value = xs[cyc] & ((1 << 21) - 1)
        else:
            dut.in_valid.value = 0
            dut.in_x.value = r.getrandbits(21)
        await ReadOnly()
        if value_of(dut.out_valid):
            got.append((cyc, value_of(dut.out_y, signed=True)))
        await FallingEdge(dut.clk)
    assert [c for c, _ in got] == [k + LATENCY for k in range(len(xs))]
    assert [y for _, y in got] == [silu_q(x) for x in xs]
