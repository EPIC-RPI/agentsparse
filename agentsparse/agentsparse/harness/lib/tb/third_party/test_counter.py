"""cocotb bench of the vendored PULP `counter` (fixture rtl/tbw_counter.sv) against a cycle
model: random clear, load, enable and direction; wrap-around and the overflow flag
(sticky or not) every cycle."""

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly
from tbx import P, rng

from agentsparse.flow.tb import Bench, value_of

WIDTH = int(P.get("WIDTH", 4))
STICKY = bool(P.get("STICKY", 0))
MASK = (1 << WIDTH) - 1


@cocotb.test()
async def matches_cycle_model(dut):
    bench = Bench(dut)
    await bench.start(idle={"clear": 0, "en": 0, "load": 0, "down": 0, "d": 0})
    r = rng()
    c, sticky = 0, 0  # the cell counts on WIDTH + 1 bits; q is the low WIDTH bits
    for cyc in range(3000):
        clear, load = r.random() < 0.02, r.random() < 0.03
        en, down = r.random() < 0.8, r.random() < (0.5 if cyc % 600 < 300 else 0.1)
        d = r.getrandbits(WIDTH)
        for name, v in (("clear", clear), ("load", load), ("en", en), ("down", down),
                        ("d", d)):
            getattr(dut, name).value = int(v)
        await ReadOnly()
        q = c & MASK
        ovf = sticky if STICKY else c >> WIDTH
        assert value_of(dut.q) == q, f"cycle {cyc}: q {value_of(dut.q)} want {q}"
        assert value_of(dut.overflow) == ovf, f"cycle {cyc}: overflow"
        # delta_counter: clear > load > enable. Not sticky: overflow is the counter's
        # extra top bit (it stays set after a wrap until the next wrap, clear or load).
        # Sticky: set by the step that wraps, held until clear or load.
        if clear or load:
            sticky = 0
        elif not sticky and en:
            sticky = int(q == 0) if down else int(q == MASK)
        if clear:
            c = 0
        elif load:
            c = d
        elif en:
            c = (c + (-1 if down else 1)) & ((MASK << 1) | 1)
        await FallingEdge(dut.clk)
