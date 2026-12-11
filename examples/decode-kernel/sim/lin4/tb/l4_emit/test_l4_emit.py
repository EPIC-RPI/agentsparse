"""cocotb test of hw/rtl/l4_emit.sv against model/l4.py::row_word: headers queued ahead
of their sums (up to ROWQ rows in flight), every flag, sums at the 48-bit extremes, and a
stalled output; o_pop on every output handshake."""

import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4_tb import P, l4  # noqa: E402

import dk_vendor as V  # noqa: E402
from agentsparse.flow.tb import Bench, report  # noqa: E402

IDLE = {"hdr_take": 0, "hdr_word": 0, "hdr_err": 0, "x_err": 0, "r_valid": 0, "r_acc": 0,
        "r_frm": 0, "r_end": 0, "r_cnt": 0}


async def _pops(dut, log, popped, stop):
    while not stop[0]:
        await ReadOnly()
        hs = int(dut.o_valid.value) & int(dut.o_ready.value)
        log.append(int(dut.o_pop.value) == hs)
        popped[0] += hs
        await FallingEdge(dut.clk)


@cocotb.test()
async def emit_matches_golden(dut):
    rng = random.Random(10)
    bench = Bench(dut)
    await bench.start(idle={**IDLE, "o_ready": 0})
    n = 60
    rows = []
    for i in range(n):
        h = {"row": rng.getrandbits(32), "e": rng.getrandbits(8), "matrix": rng.randrange(5),
             "pad": rng.getrandbits(1), "head": rng.getrandbits(1)}
        word = int.from_bytes(V.header(h["row"], h["e"], h["matrix"], 1,
                                       d_in=rng.getrandbits(16), pad=bool(h["pad"]),
                                       head=bool(h["head"]), m_row=rng.getrandbits(16)),
                              "little") | (rng.getrandbits(100) << 156)  # junk above the header
        acc = [-(1 << 47), (1 << 47) - 1, 0][i % 3] if i < 9 else \
            rng.randint(-(1 << (P["ACC_W"] - 1)), (1 << (P["ACC_W"] - 1)) - 1)
        rows.append((h, word, acc, rng.getrandbits(1), rng.getrandbits(1), rng.getrandbits(1),
                     int(i == n - 1 or rng.random() < 0.1), rng.getrandbits(1)))
    want = [(l4.row_word(l4.sext(a, 48), h, bool(he), bool(fr), bool(xe), bool(cn)), en)
            for h, _, a, he, fr, xe, en, cn in rows]
    pops, popped, stop = [], [0], [False]
    cocotb.start_soon(_pops(dut, pops, popped, stop))
    recv = cocotb.start_soon(bench.receive("o", n, fields=("data", "last"), stall_p=0.4,
                                           rng=random.Random(11)))
    hdr = res = 0                                      # headers queued, sums delivered
    while res < n:
        d = dict(IDLE)
        # rows in flight, header to output handshake, stay below ROWQ (the credit's job)
        if hdr < n and hdr - popped[0] < P["ROWQ"] and rng.random() < 0.6:
            h, word, _, he, _, xe, _, _ = rows[hdr]
            d.update(hdr_take=1, hdr_word=word, hdr_err=he, x_err=xe)
            hdr += 1
        if res < hdr - 1 and rng.random() < 0.5:       # a sum comes after its header
            _, _, a, _, fr, _, en, cn = rows[res]
            d.update(r_valid=1, r_acc=a & l4.mask(P["ACC_W"]), r_frm=fr, r_end=en, r_cnt=cn)
            res += 1
        elif hdr == n and res == n - 1:
            _, _, a, _, fr, _, en, cn = rows[res]
            d.update(r_valid=1, r_acc=a & l4.mask(P["ACC_W"]), r_frm=fr, r_end=en, r_cnt=cn)
            res += 1
        for k, v in d.items():
            getattr(dut, k).value = v
        await FallingEdge(dut.clk)
    for k, v in IDLE.items():
        getattr(dut, k).value = v
    got, _ = await recv
    stop[0] = True
    assert [(g["data"], g["last"]) for g in got] == want
    assert all(pops)
    report(vectors=n)
