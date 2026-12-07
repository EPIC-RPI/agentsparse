"""cocotb bench of rtl/asp_mac_lanes.sv against model/asp_mac_lanes.py: rows of random
length (first ... last) with operands at the signed extremes, random input gaps and output
stalls; every lane of every output word checked; at full rate one beat per cycle and the
latency of model.latency(PIPE); with the output held, every registered stage fills (1 +
PIPE rows taken); a reset in the middle of a row, then the rows again (nothing of the
abandoned row may leak). Parameters from ASP_TB_PARAMS."""

import json
import os
import random

import cocotb

from agentsparse.flow.tb import Bench, report
from agentsparse.harness.lib.model.asp_mac_lanes import latency, mac_lanes, pack, unpack

P = json.loads(os.environ.get("ASP_TB_PARAMS", '{"N": 8, "AW": 8, "BW": 8, "ACC_W": 32}'))
N, AW, BW, ACC_W = (int(P[k]) for k in ("N", "AW", "BW", "ACC_W"))
PIPE = int(P.get("PIPE", 0))


def _rows(r, rows):
    beats = []
    for _ in range(rows):
        n = r.randint(1, 6)
        for k in range(n):
            a = [r.choice((0, 1, (1 << AW) - 1, 1 << (AW - 1), r.getrandbits(AW)))
                 for _ in range(N)]
            b = [r.choice((1, 1 << (BW - 1), r.getrandbits(BW))) for _ in range(N)]
            beats.append((a, b, k == 0, k == n - 1))
    return beats


async def _run(dut, bench, beats, idle_p, stall_p, r, *, gaps=None, stalls=None):
    items = [{"a": pack(a, AW), "b": pack(b, BW), "first": int(f), "last": int(la)}
             for a, b, f, la in beats]
    want = mac_lanes(beats, AW, BW, ACC_W)
    tx = cocotb.start_soon(bench.send("in", items, idle_p=idle_p, rng=r, gaps=gaps))
    got, rx = await bench.receive("out", len(want), fields=("acc",), stall_p=stall_p, rng=r,
                                  stalls=stalls)
    stamps = await tx
    for k, (g, w) in enumerate(zip(got, want, strict=True)):
        assert unpack(g["acc"], N, ACC_W) == w, f"output {k}"
    return stamps, rx


IDLE = {"in_valid": 0, "in_a": 0, "in_b": 0, "in_first": 0, "in_last": 0, "out_ready": 0}


@cocotb.test()
async def lanes_match_golden_under_stalls(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    r = random.Random(int(os.environ.get("ASP_SEED", "1")) * 17 + N)
    for idle_p, stall_p in ((0.3, 0.3), (0.0, 0.6), (0.6, 0.0)):
        await _run(dut, bench, _rows(r, 60), idle_p, stall_p, r)


@cocotb.test()
async def one_beat_per_cycle(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    r = random.Random(5)
    beats = [([r.getrandbits(AW) for _ in range(N)], [r.getrandbits(BW) for _ in range(N)],
              k % 8 == 0, k % 8 == 7) for k in range(160)]
    tx, rx = await _run(dut, bench, beats, 0.0, 0.0, r)
    assert tx[-1] - tx[0] == len(beats) - 1, "input stalled at full rate"
    lat = latency(PIPE)
    assert rx[0] - tx[7] == lat, f"latency from the last beat is not {lat} cycles"
    assert all(rx[k] - tx[8 * k + 7] == lat for k in range(len(rx))), "latency varies"
    report(cycles=rx[-1] - tx[0] + 1, elems=len(beats) * N, vectors=len(beats),
           latency_cycles=lat)


@cocotb.test()
async def stages_fill_while_a_sum_waits(dut):
    """Each registered stage is elastic (the header): it takes a beat while it is empty,
    even when the sum ahead of it waits on the output. With the output held, the cell
    therefore takes exactly 1 + PIPE single-beat rows, however the beats are spaced:
    one sum waiting and one beat in each of the PIPE stages. The first beat is followed
    by a gap long enough for its sum to reach the output, so the stages are empty when
    the next beats arrive (a stage that fills only while the output can take a word
    takes fewer: a throughput loss no value check sees)."""
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    r = random.Random(11)
    beats = [([r.getrandbits(AW) for _ in range(N)], [r.getrandbits(BW) for _ in range(N)],
              True, True) for _ in range(8)]
    gaps = [False] + [True] * (latency(PIPE) + 3) + [False, True, True, False, True] * 4
    held = 40  # cycles the output is held: every stage can fill meanwhile
    tx, rx = await _run(dut, bench, beats, 0.0, 0.0, r, gaps=gaps, stalls=[True] * held)
    inside = sum(1 for t in tx if t < rx[0])
    assert inside == 1 + PIPE, (f"{inside} rows taken while a sum waited on the output, "
                                f"not 1 + PIPE = {1 + PIPE}")


@cocotb.test()
async def reset_mid_row(dut):
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    r = random.Random(int(os.environ.get("ASP_SEED", "1")) * 31 + N)
    beats = _rows(r, 12)
    await bench.reset_mid_activity(lambda: _run(dut, bench, beats, 0.2, 0.5, r),
                                   after_cycles=9, idle={"out_valid": 0}, inputs=IDLE)
