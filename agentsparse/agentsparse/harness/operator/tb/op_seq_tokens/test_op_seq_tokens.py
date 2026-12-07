"""cocotb test of rtl/op_seq_tokens.sv against model/seq.py::token_values: random loads
and steps (64-bit wrap included); t and every V[i] equal the golden after each."""

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly

from agentsparse.harness.operator.model import seq as S
from agentsparse.harness.operator.tb.seqkit import reset, rng


@cocotb.test()
async def values_follow_the_golden(dut):
    r = rng(13)
    await reset(dut, low=("load", "step", "v_init", "v_stride"))
    for _ in range(20):
        init = [r.getrandbits(64) for _ in range(S.N_V)]
        stride = [r.choice([0, 1, 64, S.MASK64, r.getrandbits(64)]) for _ in range(S.N_V)]
        await FallingEdge(dut.clk)
        dut.v_init.value = sum(v << (64 * i) for i, v in enumerate(init))
        dut.v_stride.value = sum(v << (64 * i) for i, v in enumerate(stride))
        dut.load.value = 1
        await FallingEdge(dut.clk)
        dut.load.value = 0
        t = 0
        for _ in range(r.randint(0, 12)):
            step = int(r.random() < 0.7)
            dut.step.value = step
            t += step
            await FallingEdge(dut.clk)
            dut.step.value = 0
            await ReadOnly()
            v = int(dut.v.value)
            assert int(dut.t.value) == t
            assert [(v >> (64 * i)) & S.MASK64 for i in range(S.N_V)] == \
                S.token_values(init, stride, t)
            await FallingEdge(dut.clk)
