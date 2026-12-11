"""cocotb test of hw/rtl/l4_eng.sv (the decoder and the engine) against model/l4c.py::engine
and so against the kernel emulator's accumulation: a token's lin4 commands in the kernel's
order and what only a defect sends after them (session in tb/l4c_tb.py), the activation
frames and the NP weight frames on offer all the time with random gaps, random stalls on
S11 and on the tokens, two sessions back to back without reset; every S11 word and every
token (tb/l4c_tb.py::engine_session, shared with the split form's bench); then the same
session with nothing stalled, for its cycle count."""

import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4c_tb import engine_session, l4c  # noqa: E402

from agentsparse.flow.tb import report  # noqa: E402


@cocotb.test()
async def engine_with_commands_matches_golden(dut):
    n, _ = await engine_session(dut, l4c.engine, seed=71)
    report(vectors=n)


@cocotb.test()
async def engine_at_full_rate(dut):
    """Nothing stalled, everything on offer: the session's cycles (compare l4_split's)."""
    n, cycles = await engine_session(dut, l4c.engine, seed=72, gap=0.0, stall_p=0.0)
    report(vectors=n, cycles=cycles, elems=n)
