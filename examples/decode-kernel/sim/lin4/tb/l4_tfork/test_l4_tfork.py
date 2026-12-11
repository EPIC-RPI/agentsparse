"""cocotb test of hw/rtl/l4_tfork.sv against model/l4c.py::tfork: the decoder task's
tagged stream of the engine session (activation words and run words in command order)
with random gaps, every lane output and the collector's run output stalled on its own;
each lane must get every word once, in order, a run word with its own port index, and the
collector each run's void flag and code and each end-of-call word; one done per call
(start held high), after every output has taken the call's end-of-call word."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4c_tb import P, Source, l4, l4c, session, stall  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

NP = P["NP"]
IDLE = {"start": 1, "q_valid": 0, "q_data": 0, "q_last": 0, "lx_ready": 0, "cr_ready": 0}
OUTS = ("q_ready", "lx_valid", "lx_data", "lx_last", "cr_valid", "cr_void", "cr_code",
        "cr_end", "done")


@cocotb.test()
async def tfork_matches_golden(dut):
    rng = random.Random(91)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    await bench.peek_many(IDLE, OUTS)
    cmds, xs, ws = session(NP)
    words = l4c.tagged(l4c.decode(cmds, xs, ws))
    want_l, want_r = l4c.tfork(words, NP)
    src = Source(words, rng, 0.8)
    got_l, got_r, dones = [[] for _ in range(NP)], [], []
    slow = rng.randrange(NP)                           # one lane much slower than the rest
    for _ in range(60 * len(words) + 500):
        on = src.offer()
        w, la = src.item() if on else (0, 0)
        rdy = sum(stall(rng, 0.85 if k == slow else 0.3) << k for k in range(NP))
        cr = stall(rng, 0.5)
        g = await bench.peek_many({"q_valid": int(on), "q_data": w, "q_last": la,
                                   "lx_ready": rdy, "cr_ready": cr}, OUTS)
        for k in range(NP):
            if (g["lx_valid"] >> k) & 1 and (rdy >> k) & 1:
                got_l[k].append(((g["lx_data"] >> (k * P["LX_W"])) & l4.mask(P["LX_W"]),
                                 (g["lx_last"] >> k) & 1))
        if g["cr_valid"] and cr:
            got_r.append((g["cr_void"], g["cr_code"], g["cr_end"]))
        if g["done"]:                                  # every output has the end word
            dones.append((min(len(x) for x in got_l), len(got_r)))
        if on and g["q_ready"]:
            src.took()
        if src.done and all(len(g_) == len(words) for g_ in got_l) and \
                len(got_r) == len(want_r) and len(dones) == 4:
            break                                      # every word has left the task
    assert got_l == want_l, [len(x) for x in got_l]
    assert got_r == want_r and len(want_r) > 20
    # one done per end-of-call word, once every lane and the collector have taken it
    at = [i + 1 for i, (w, _) in enumerate(words) if w == l4c.TAG_END]
    ends = [i + 1 for i, r in enumerate(want_r) if r[2]]
    assert dones == list(zip(at, ends)) and len(at) == 4, (dones, at, ends)
    report(vectors=len(words))
