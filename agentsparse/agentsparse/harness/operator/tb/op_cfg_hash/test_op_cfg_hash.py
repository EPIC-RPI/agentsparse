"""cocotb test of rtl/op_cfg_hash.sv against model/seq.py::cfg_hash (crc32_words) and
hash_chain: random configurations, each captured at a start pulse while the next one is
already on the inputs; after each, the hash, the chained hash and the count equal the
golden's; a start while hashing sets the sticky overrun."""

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly

from agentsparse.harness.operator.model import seq as S
from agentsparse.harness.operator.tb.seqkit import CFG, reset, rng

N = int(CFG.get("N_WORDS", 19))


@cocotb.test()
async def hashes_follow_the_golden(dut):
    r = rng(14)
    await reset(dut, low=("start", "cfg"))
    hashes = []
    for k in range(12):
        words = [r.getrandbits(32) for _ in range(N)]
        await FallingEdge(dut.clk)
        dut.cfg.value = sum(w << (32 * i) for i, w in enumerate(words))
        dut.start.value = 1
        await FallingEdge(dut.clk)
        dut.start.value = 0
        dut.cfg.value = r.getrandbits(32 * N)  # the next call's words: ignored
        for _ in range(N + 1):
            await ReadOnly()
            assert int(dut.busy.value) == 1
            await FallingEdge(dut.clk)
        await ReadOnly()
        hashes.append(S.crc32_words(words))
        assert int(dut.busy.value) == 0 and int(dut.overrun.value) == 0
        assert int(dut.hash.value) == hashes[-1], k
        assert int(dut.acc.value) == S.hash_chain(hashes)
        assert int(dut.count.value) == len(hashes)
    await FallingEdge(dut.clk)
    dut.start.value = 1
    await FallingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.start.value = 0
    await ReadOnly()
    assert int(dut.overrun.value) == 1
