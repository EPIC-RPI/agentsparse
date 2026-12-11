"""cocotb test of hw/rtl/l4_split.sv (the engine as separate tasks joined by FIFOs)
against model/l4c.py::engine: the bench of l4_eng, word for word (tb/l4c_tb.py::
engine_session): the same commands, frames, gaps and stalls, two sessions without reset;
every S11 word and every token equal the golden's, as l4_eng's do, so the split form and
the joined top write the same words."""

import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4c_tb import engine_session, l4c  # noqa: E402

from agentsparse.flow.tb import report  # noqa: E402


@cocotb.test()
async def split_engine_matches_golden(dut):
    n, cycles = await engine_session(dut, l4c.engine, seed=71)
    report(vectors=n)


@cocotb.test()
async def split_engine_at_full_rate(dut):
    """Nothing stalled, everything on offer: the session's cycles (compare l4_eng's)."""
    n, cycles = await engine_session(dut, l4c.engine, seed=72, gap=0.0, stall_p=0.0)
    report(vectors=n, cycles=cycles, elems=n)
