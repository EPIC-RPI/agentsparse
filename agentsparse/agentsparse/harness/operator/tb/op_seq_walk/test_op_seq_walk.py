"""cocotb test of rtl/op_seq_walk.sv against model/seq.py::config_walk: for random entry
indices, with and without an engine block, every word of the walk (register offset,
shadow index, the operand-table entry and word it reads, its kind, last) equals the
golden's, advancing with random gaps."""

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly

from agentsparse.harness.operator.model import seq as S
from agentsparse.harness.operator.tb.seqkit import CFG, reset, rng

N_ENG = int(CFG.get("N_ENG", 0))


@cocotb.test()
async def walk_follows_the_golden(dut):
    r = rng(15)
    await reset(dut, low=("restart", "next", "out_idx", "opnd_idx", "eng_idx", "eng_on"))
    for _ in range(4):
        out, eng = r.randrange(4095), r.randrange(4000)
        ops = [r.randrange(4096) for _ in range(4)]
        on = bool(N_ENG) and r.random() < 0.7
        walk = S.config_walk(N_ENG if on else 0)
        await FallingEdge(dut.clk)
        dut.out_idx.value, dut.eng_idx.value, dut.eng_on.value = out, eng, int(on)
        dut.opnd_idx.value = sum(v << (12 * k) for k, v in enumerate(ops))
        dut.restart.value = 1
        await FallingEdge(dut.clk)
        dut.restart.value = 0
        for i, w in enumerate(walk):
            e = w["entry"]
            idx = (S.NONE if e is None else out if e[0] == "out" else ops[e[1]]
                   if e[0] == "opnd" else (eng + 3 * e[1] + e[2]) & 0xFFF)
            await ReadOnly()
            assert int(dut.off.value) == w["off"], (i, w)
            assert int(dut.sh_idx.value) == w["sh_idx"]
            assert int(dut.idx.value) == idx, (i, w)
            if e is not None:
                assert int(dut.word.value) == w["word"], (i, w)
            assert int(dut.kind.value) == S.WALK_KINDS.index(w["kind"]), (i, w)
            assert int(dut.last.value) == (i == len(walk) - 1)
            await FallingEdge(dut.clk)
            while r.random() < 0.3:
                await FallingEdge(dut.clk)
            dut.next.value = 1
            await FallingEdge(dut.clk)
            dut.next.value = 0
