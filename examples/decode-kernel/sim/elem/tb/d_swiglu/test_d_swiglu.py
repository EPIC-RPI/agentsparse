"""Testbench of the wrapper d_swiglu (hw/rtl/d_swiglu.sv): the generated RTL on every case of the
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
    await dk_fifo_bench.run_task(dut, "d_swiglu", stall=0.3, seed=1)


@cocotb.test()
async def back_to_back_without_reset(dut):
    """The case list twice, one reset before the first call only (calls of one kernel run)."""
    await dk_fifo_bench.run_task(dut, "d_swiglu", stall=0.3, seed=11, rounds=2)
