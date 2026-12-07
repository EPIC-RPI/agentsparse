"""cocotb bench of the vendored fable5_llm `fx_recip` (fixture rtl/tbw_fx_recip.sv); the cases
and checks are in fx_serial.py, the expected values from model/fable5_fx.py::recip_q."""

import cocotb
from fx_serial import back_to_back, bench_cell, zero_and_reset

from agentsparse.harness.lib.model.fable5_fx import recip_q


@cocotb.test()
async def values_latency_and_dropped_starts(dut):
    await bench_cell(dut, "fx_recip", recip_q)


@cocotb.test()
async def start_in_the_done_cycle_is_taken(dut):
    await back_to_back(dut, "fx_recip", recip_q)


@cocotb.test()
async def zero_input_and_reset_mid_job(dut):
    await zero_and_reset(dut, "fx_recip", recip_q)
