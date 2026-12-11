"""cocotb test of hw/rtl/l4_rslice.sv against model/l4.py::rslice: framed words in order
under input gaps and output stalls, one word a cycle with neither, in_ready low in reset
and in the first cycle after it (a reset in the middle of a stream)."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4_tb import P, l4  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

IDLE = {"in_valid": 0, "in_data": 0, "in_last": 0, "out_ready": 0}


async def _pass(bench, rng, n, gap, stall):
    words = [{"data": rng.getrandbits(P["BEAT_W"]), "last": int(rng.random() < 0.1)}
             for _ in range(n)]
    recv = cocotb.start_soon(bench.receive("out", n, fields=("data", "last"),
                                           stall_p=stall, rng=random.Random(rng.random())))
    st = await bench.send("in", words, idle_p=gap, rng=rng)
    got, ost = await recv
    assert [(g["data"], g["last"]) for g in got] == \
        [(w["data"], w["last"]) for w in l4.rslice(words)]
    return st, ost


@cocotb.test()
async def rslice_matches_golden(dut):
    rng = random.Random(40)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    await _pass(bench, rng, 300, 0.3, 0.4)
    st, ost = await _pass(bench, rng, 100, 0.0, 0.0)
    assert st[-1] - st[0] == 99 and ost[0] - st[0] == 1      # one a cycle, latency 1
    await bench.reset_mid_activity(lambda: _pass(bench, rng, 60, 0.1, 0.7), after_cycles=30,
                                   idle={"in_ready": 0, "out_valid": 0}, inputs=IDLE)
    report(vectors=460, cycles=st[-1] - st[0] + 1, elems=100, latency_cycles=1)
