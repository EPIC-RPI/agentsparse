"""cocotb test of rtl/op_ds_fetch.sv: the request sequence equals
model/dense_small.py::requests (bias first, then the fence, then the columns per frame
cut at page ends), with random request ready; the bias fence holds the weights back
until bias_loaded."""

import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.operator.model import dense_small as ds
from agentsparse.harness.operator.tb.common import P, start_clock_and_reset


@cocotb.test()
async def fetch_matches_golden(dut):
    await start_clock_and_reset(dut, low=("start", "req_ready", "bias_loaded"))
    for k, (frames, n_in, bias, wb) in enumerate([(2, 64, True, 0x4000_0000 + 4096 - 128),
                                                  (3, 32, False, 0x4000_2000),
                                                  (1, 1024, True, 0x7000_0FE0)]):
        dut.frames.value, dut.nb.value, dut.bias.value = frames, n_in // 32, int(bias)
        dut.w_base.value, dut.b_base.value = wb, 0x5000_0000
        dut.bias_loaded.value = 0
        dut.start.value = 1
        await RisingEdge(dut.clk)
        dut.start.value = 0
        want = ds.requests(n_in, frames, bias, wb, 0x5000_0000, P)
        r, got, cycle, loaded_at = random.Random(k), [], 0, None
        while len(got) < len(want) and cycle < 20_000:
            dut.req_ready.value = int(r.random() < 0.7)
            if got and loaded_at is None and bias:
                loaded_at = cycle + 20  # the bias beats "arrive" 20 cycles later
            dut.bias_loaded.value = int(not bias or (loaded_at is not None
                                                     and cycle >= loaded_at))
            await ReadOnly()
            if int(dut.req_valid.value) and int(dut.req_ready.value):
                if bias and len(got) == 1:
                    assert cycle >= loaded_at, "a weight request passed the bias fence"
                got.append((int(dut.req_addr.value), int(dut.req_beats.value)))
            cycle += 1
            await RisingEdge(dut.clk)
        assert got == want, f"case {k}"
        for _ in range(4):
            await ReadOnly()
            assert not int(dut.req_valid.value), "requests after the last frame"
            await RisingEdge(dut.clk)
