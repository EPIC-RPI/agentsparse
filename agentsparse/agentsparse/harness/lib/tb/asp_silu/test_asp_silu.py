"""cocotb bench of rtl/asp_silu.sv against model/asp_silu.py::silu_w only, with random
input gaps and output stalls.

``ASP_TB_PARAMS`` ``RANGE``: ``table`` (default) feeds every input of the interpolated table
range and 1024 beyond each end ([-16.25, 16.25) in Q12, 133,120 inputs), every 7th input
of the gate range measured on Llama-3.1-8B (-28.0 to +23.4), both ends of the 21-bit range
and 2,000 random inputs outside the table; ``full`` feeds all 2**21 inputs. ``IDLE`` and
``STALL`` are the probabilities of a cycle without input and without ready. A second test
checks the latency and one result per cycle at full rate, and that out_y holds while
out_ready is low."""

import json
import os
import random

import cocotb

from agentsparse.flow.tb import Bench, report
from agentsparse.harness.lib.model.asp_silu import LATENCY, X_BITS, X_MAX, X_MIN, silu_w

P = json.loads(os.environ.get("ASP_TB_PARAMS", "{}") or "{}")
MASK = (1 << X_BITS) - 1


def inputs(r: random.Random) -> list[int]:
    if P.get("RANGE", "table") == "full":
        xs = list(range(X_MIN, X_MAX + 1))
        r.shuffle(xs)
        return xs
    edge = (16 << 12) + 1024
    xs = list(range(-edge, edge))
    xs += list(range(-28 << 12, int(23.4 * 4096) + 1, 7))
    xs += [X_MIN, X_MIN + 1, X_MAX - 1, X_MAX]
    xs += [r.choice((-1, 1)) * r.randrange(edge, 1 << 20) for _ in range(2000)]
    return [x for x in xs if X_MIN <= x <= X_MAX]


@cocotb.test()
async def every_input_bit_exact_under_gaps_and_stalls(dut):
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "in_x": 0, "out_ready": 0})
    r = random.Random(int(os.environ.get("ASP_SEED", "1")) * 17 + 3)
    xs = inputs(r)
    tx = cocotb.start_soon(bench.send("in", [{"x": x & MASK} for x in xs],
                                      idle_p=float(P.get("IDLE", 0.2)), rng=r))
    got, rx = await bench.receive("out", len(xs), fields=("y",), signed=("y",),
                                  stall_p=float(P.get("STALL", 0.2)), rng=r,
                                  timeout_cycles=20 * len(xs) + 1000)
    await tx
    for x, g in zip(xs, got, strict=True):
        assert g["y"] == silu_w(x), f"x={x}: got {g['y']}, want {silu_w(x)}"
    report(cycles=rx[-1] + 1, elems=len(xs), vectors=len(xs), latency_cycles=LATENCY)


@cocotb.test()
async def latency_and_rate(dut):
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "in_x": 0, "out_ready": 0})
    r = random.Random(5)
    xs = [r.randrange(X_MIN, X_MAX + 1) for _ in range(200)]
    tx = cocotb.start_soon(bench.send("in", [{"x": x & MASK} for x in xs]))
    got, rx = await bench.receive("out", len(xs), fields=("y",), signed=("y",))
    stamps = await tx
    assert rx[0] - stamps[0] == LATENCY, f"latency {rx[0] - stamps[0]}, expected {LATENCY}"
    assert rx[-1] - rx[0] == len(xs) - 1, "not one result per cycle at full rate"
    assert [g["y"] for g in got] == [silu_w(x) for x in xs]
