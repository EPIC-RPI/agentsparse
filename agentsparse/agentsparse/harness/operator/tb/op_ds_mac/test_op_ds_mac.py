"""cocotb test of rtl/op_ds_mac.sv: activations and weight columns (bias first when set)
in, the frames' int32 sums out, equal to model/dense_small.py::dense_small, under random
gaps and back-pressure; protocol monitor on the input and output streams."""

import random

import cocotb
import numpy as np
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.operator.model import dense_small as ds
from agentsparse.harness.operator.model import feed
from agentsparse.harness.operator.tb.common import P, start_clock_and_reset


@cocotb.test()
async def mac_matches_golden(dut):
    await start_clock_and_reset(dut, low=("start", "in_valid", "rsp_valid", "out_ready"))
    mon = attach(dut, streams=["in", "out"])
    bb = P["BEAT_BYTES"]
    rng = np.random.default_rng(4)
    for k, (frames, n_in, bias) in enumerate([(2, 64, True), (3, 32, False), (1, 128, True)]):
        x = rng.integers(-128, 128, (frames, n_in), dtype=np.int8)
        w = rng.integers(-128, 128, (32, n_in), dtype=np.int8)
        b = rng.integers(-2**31, 2**31, 32).astype(np.int32)
        rsp = ([b.tobytes()[i:i + bb] for i in range(0, 128, bb)] if bias else [])
        cols = [w[:, i].tobytes() for i in range(n_in)]
        rsp += cols * frames  # the fetch re-reads the columns for every frame
        ins = feed.frames(x.tobytes(), n_in, bb)
        dut.bias.value = int(bias)
        dut.start.value = 1
        await RisingEdge(dut.clk)
        dut.start.value = 0
        r = random.Random(k)
        out, cur_in, cur_rsp = [], None, None
        for _ in range(50_000):
            if cur_in is None and ins and r.random() < 0.6:
                cur_in = ins.pop(0)
            if cur_rsp is None and rsp and r.random() < 0.6:
                cur_rsp = rsp.pop(0)
            dut.in_valid.value = int(cur_in is not None)
            if cur_in is not None:
                dut.in_data.value = int.from_bytes(cur_in[0], "little")
                dut.in_last.value = int(cur_in[1])
            dut.rsp_valid.value = int(cur_rsp is not None)
            if cur_rsp is not None:
                dut.rsp_data.value = int.from_bytes(cur_rsp, "little")
            dut.out_ready.value = int(r.random() < 0.6)
            await ReadOnly()
            if cur_in is not None and int(dut.in_ready.value):
                cur_in = None
            if cur_rsp is not None and int(dut.rsp_ready.value):
                cur_rsp = None
            if int(dut.out_valid.value) and int(dut.out_ready.value):
                out.append(int(dut.out_data.value).to_bytes(bb, "little"))
            await RisingEdge(dut.clk)
            if len(out) == 4 * frames:
                break
        want = ds.dense_small(x, w, b if bias else None).astype("<i4").tobytes()
        assert b"".join(out) == want, f"case {k}"
        dut.in_valid.value = 0
        dut.rsp_valid.value = 0
        for _ in range(4):
            await RisingEdge(dut.clk)
    mon.check()
