"""cocotb test of hw/rtl/l4_demux.sv against model/l4.py::demux: the harness frames of
every test point, back to back, with gaps on in and stalls on x and w."""

import random
import sys
from pathlib import Path

import cocotb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4_tb import frames, items, l4  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402


@cocotb.test()
async def demux_matches_golden(dut):
    bench = Bench(dut)
    await bench.start(idle={"in_valid": 0, "in_data": 0, "in_last": 0, "x_ready": 0,
                            "w_ready": 0})
    fr = frames()
    # a header with n = 0 (U7 flags it downstream): the header alone goes to x
    zero = l4.xq_words([], 0, site=0, n=0)
    fr.append((zero, fr[0][1][:5], None))
    # n = 33, not a multiple of 32: ceil(n / 32) = 2 code words
    fr.append((l4.xq_words(list(range(64)), 0, site=1, n=33)[:3], fr[1][1][:4], None))
    # frames with no weight part (S1): w gets one zero word with last; then a good frame
    fr.append((fr[2][0], [], None))
    fr.append((fr[2][0][:1], [], None))
    fr.append(fr[3])
    sent = []
    for xw, ww, _ in fr:
        sent += items(xw + ww)
    want_x, want_w = [], []
    for xw, ww, _ in fr:
        x, w = l4.demux(xw + ww)
        want_x += [(v, int(i == len(x) - 1)) for i, v in enumerate(x)]
        want_w += [(v, int(i == len(w) - 1)) for i, v in enumerate(w)]
    rx = cocotb.start_soon(bench.receive("x", len(want_x), fields=("data", "last"),
                                         stall_p=0.3, rng=random.Random(12)))
    rw = cocotb.start_soon(bench.receive("w", len(want_w), fields=("data", "last"),
                                         stall_p=0.3, rng=random.Random(13)))
    await bench.send("in", sent, idle_p=0.2, rng=random.Random(14))
    gx, _ = await rx
    gw, _ = await rw
    assert [(g["data"], g["last"]) for g in gx] == want_x
    assert [(g["data"], g["last"]) for g in gw] == want_w
    report(vectors=len(fr))
