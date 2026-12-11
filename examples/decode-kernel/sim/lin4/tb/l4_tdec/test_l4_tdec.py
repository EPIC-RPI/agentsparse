"""cocotb test of hw/rtl/l4_tdec.sv (the decoder as a task) against model/l4c.py::decode
and ::tagged: the engine session's commands with the activation frames on offer all the
time and the collector's done words as one packed word, random gaps and stalls; the one
tagged output stream (activation words, run words and an end-of-call word for each END, in
command order), every token, and one done for each of the session's four calls, after its
END's token and end-of-call word."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4c_tb import P, Source, l4c, session, stall  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

IDLE = {"start": 1, "c_valid": 0, "c_data": 0, "t_ready": 0, "x_valid": 0, "x_data": 0, "x_last": 0,
        "q_ready": 0, "d_valid": 0, "d_data": 0}
OUTS = ("c_ready", "t_valid", "t_data", "x_ready", "q_valid", "q_data", "q_last", "d_ready",
        "done")


@cocotb.test()
async def decoder_task_matches_golden(dut):
    rng = random.Random(92)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    cmds, xs, ws = session(P["NP"])
    g = l4c.decode(cmds, xs, ws)
    want_q = l4c.tagged(g)
    cs = Source(cmds, rng, 0.7)
    xsrc = Source([(w, int(i == len(f) - 1)) for f in xs for i, w in enumerate(f)], rng, 0.8)
    ds = Source([st | (rows << P["ST_W"]) for st, rows in g["done"]], rng, 0.7)
    got_q, got_t, dones = [], [], []                   # dones: tokens and q words at each done
    ends = [i + 1 for i, c in enumerate(cmds) if c & 0xFF == 0xFF]
    for _ in range(100 * (len(want_q) + len(cmds)) + 500):
        on_c, on_x, on_d = cs.offer(), xsrc.offer(), ds.offer()
        xw, xl = xsrc.item() if on_x else (0, 0)
        qr, tr = stall(rng, 0.3), stall(rng, 0.3)
        o = await bench.peek_many({"c_valid": int(on_c), "c_data": cs.item() if on_c else 0,
                                   "x_valid": int(on_x), "x_data": xw, "x_last": xl,
                                   "d_valid": int(on_d), "d_data": ds.item() if on_d else 0,
                                   "q_ready": qr, "t_ready": tr}, OUTS)
        if on_c and o["c_ready"]:
            cs.took()
        if on_x and o["x_ready"]:
            xsrc.took()
        if on_d and o["d_ready"]:
            ds.took()
        if o["q_valid"] and qr:
            item = (o["q_data"], o["q_last"])
            if item[0] & l4c.TAG_RUN:                  # a run word: last is not read
                item = (item[0], 1)
            got_q.append(item)
        if o["t_valid"] and tr:
            got_t.append(o["t_data"])
        if o["done"]:                                  # the call's END has answered and
            dones.append((len(got_t), got_q[-1][0]))   # its end-of-call word has left
        if len(dones) == len(ends):
            break
    assert got_q == want_q, (len(got_q), len(want_q))
    assert got_t == g["tokens"]
    # one done a call (start is held high: the next call starts at once): after exactly
    # the call's tokens, the last word on q its end-of-call word
    assert dones == [(n, l4c.TAG_END) for n in ends], (dones, ends)
    report(vectors=len(cmds))
