"""cocotb tests of hw/rtl/l4_lane.sv against model/l4.py::lane_session (the kernel
emulator's arithmetic and the contract's run rules): every test point as a run of its
own, with random gaps on the activation and weight streams and random stalls on the
output; a session of refused runs (ended by count, no rows, a short frame, a malformed
vector), each reading its whole frame and followed by a good run (REVISED K1); activation
frames offered during a run; the configuration read at the run's go, not at its load
(REVISED K1); a second vector before the run's go replacing the first (a review); one
beat per cycle
with nothing stalled; a reset in the middle of a run."""

import random
import sys
from pathlib import Path

import cocotb
from cocotb.triggers import FallingEdge, ReadOnly

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from l4_tb import P, cfg_drive, frames, items, l4  # noqa: E402

from agentsparse.flow.tb import Bench, report  # noqa: E402

IDLE = {"go_valid": 1, "cfg_port": 0, "cfg_nports": 0, "cfg_layer": 0, "cfg_rows": 0, "cfg_rows_en": 0,
        "x_valid": 0, "x_data": 0, "x_last": 0, "w_valid": 0, "w_data": 0, "w_last": 0,
        "o_ready": 0}
#: cycles from a row's last weight beat at the port to its row word (contract 2.1)
LATENCY = 1 + P["SB_DLY"] + 5


def _set_cfg(dut, rc):
    for k, v in cfg_drive(rc).items():
        getattr(dut, k).value = v


async def _cfg_follow(dut, cfgs, stop):
    """Hold run i's configuration until run i has started (the loader's done), then put
    run i + 1's: the configuration is read at a run's start (contract 2.1)."""
    i = 0
    _set_cfg(dut, cfgs[0])
    while not stop[0]:
        await ReadOnly()
        started = int(dut.u_xload.done.value)
        await FallingEdge(dut.clk)
        if started and i + 1 < len(cfgs):
            i += 1
            _set_cfg(dut, cfgs[i])


async def _count_starts(dut, stop, gone):
    """With go held high a run starts when its vector is loaded: ``gone[0]`` counts the
    runs started, so that the next run's vector is offered only then (a vector that waits
    before a go is loaded first and replaces the one held)."""
    while not stop[0]:
        await ReadOnly()
        gone[0] += int(dut.u_rowctl.run_start.value)
        await FallingEdge(dut.clk)


async def _go_late(dut, cfgs, stop, rng, gone):
    """REVISED K1 (run_go): each run's command comes late: after the group has loaded the
    run's vector and waits (go_ready), a few cycles pass, then the run's configuration is
    put and go offered until taken; between commands the configuration is a wrong one
    (another layer, another count), which a group reading it at load end would use.
    ``gone[0]`` counts the commands taken: the next run's vector is sent only after this
    run's go (the decoder gates one frame a LOADX; a frame before the go would replace
    the vector, a review)."""
    for rc in cfgs:
        bad = l4.RunCfg(rc.port, rc.nports, (rc.layer + 1) & 0xFF, (rc.rows or 0) + 3)
        _set_cfg(dut, bad)
        dut.go_valid.value = 0
        while not stop[0]:
            await ReadOnly()
            ready = int(dut.go_ready.value)
            await FallingEdge(dut.clk)
            if ready:
                break
        for _ in range(rng.randint(1, 6)):
            await FallingEdge(dut.clk)
        _set_cfg(dut, rc)
        dut.go_valid.value = 1
        while not stop[0]:
            await ReadOnly()
            took = int(dut.go_ready.value)
            await FallingEdge(dut.clk)
            if took:
                break
        dut.go_valid.value = 0
        gone[0] += 1
    _set_cfg(dut, l4.RunCfg(0, 1, 0, 0))


async def _session(bench, runs, wbeats, rng, gap=0.25, stall=0.3, go_late=False):
    """x frames and the one weight stream sent by separate senders at once."""
    dut = bench.dut
    want = l4.lane_session(runs, wbeats)
    stop, gone = [False], [0]
    if go_late:
        cocotb.start_soon(_go_late(dut, [rc for _, rc in runs], stop, rng, gone))
    else:
        cocotb.start_soon(_cfg_follow(dut, [rc for _, rc in runs], stop))
        cocotb.start_soon(_count_starts(dut, stop, gone))
    recv = cocotb.start_soon(bench.receive("o", len(want), fields=("data", "last"),
                                           stall_p=stall, rng=random.Random(rng.random())))

    async def xs():
        for i, (xw, _) in enumerate(runs):
            while gone[0] < i:                         # after the run before has its go
                await FallingEdge(dut.clk)
            await bench.send("x", items(xw), idle_p=gap, rng=random.Random(rng.random()))

    sx = cocotb.start_soon(xs())
    wst = await bench.send("w", [{"data": w, "last": la} for w, la in wbeats], idle_p=gap,
                           rng=rng) if wbeats else []
    await sx
    got, ost = await recv
    stop[0] = True
    have = [(g["data"], g["last"]) for g in got]
    bad = [(i, hex(h[0]), h[1], hex(w[0]), w[1]) for i, (h, w) in enumerate(zip(have, want))
           if h != w]
    assert not bad, f"first mismatches (index, got, last, want, last): {bad[:3]}"
    return got, wst, ost


def _beats(ww):
    return [(w, int(i == len(ww) - 1)) for i, w in enumerate(ww)]


async def _runs(bench, fr, rng, gap=0.25, stall=0.3):
    """Each run's frames one after another (the next x frame after the run's w frame)."""
    allgot, wst, ost = [], [], []
    for xw, ww, rc in fr:
        got, w, o = await _session(bench, [(xw, rc)], _beats(ww), rng, gap, stall)
        allgot += got
        wst.append(w)
        ost.append(o)
    return allgot, wst, ost


@cocotb.test()
async def lane_matches_golden_under_gaps_and_stalls(dut):
    rng = random.Random(21)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    got, _, _ = await _runs(bench, frames(), rng)
    report(vectors=len(got))     # throughput is the no-stall test's alone (cycles, elems)


@cocotb.test()
async def refused_runs_then_good_runs(dut):
    """One weight stream for several runs, each run reading exactly its own frame
    (REVISED K1, the kernel contract's 3.9): run A declares 2 of its stripe's 3 rows (it
    ends by count, flags cnt_err and drops its third row), then a good run of the same
    frame; run B declares 0 rows (one flagged word) on a producer's one-word stub frame,
    then a good run; run C declares one row more than its frame holds (ends at w_last,
    cnt_err); run D's vector is malformed (x_err: every row flagged, acc 0); each followed
    by a good run, which must give exactly what it gives alone."""
    rng = random.Random(22)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    (xa, wa, ra), (xd, wd, rd), (xg, wg, rg), (xx, wx, rx) = frames([
        {"shape": "toyD_qkv", "rows": 7, "port": 2, "seed": 51},
        {"shape": "toyD_down", "rows": 7, "port": 2, "seed": 52},
        {"shape": "toyB_head", "rows": 5, "port": 1, "seed": 53},
        {"shape": "toyB_qkv", "rows": 6, "bad": "x_magic", "seed": 54}])
    cnt = lambda rc, n: l4.RunCfg(rc.port, rc.nports, rc.layer, n)  # noqa: E731
    runs = [(xa, cnt(ra, 2)), (xa, ra), (xa, cnt(ra, 0)), (xg, rg), (xd, cnt(rd, 4)),
            (xd, rd), (xx, rx), (xg, rg)]
    beats = (_beats(wa) + _beats(wa) + [(0, 1)] + _beats(wg) + _beats(wd) + _beats(wd)
             + _beats(wx) + _beats(wg))
    got, _, _ = await _session(bench, runs, beats, rng)
    lasts = [i for i, g in enumerate(got) if g["last"]]
    assert len(lasts) == len(runs)                         # one output frame a run
    flags = [(g["data"] >> 98) & 15 for g in got]
    assert any(f & 8 for f in flags) and any(f & 1 for f in flags) and any(f & 4 for f in flags)


@cocotb.test()
async def the_config_is_read_at_go(dut):
    """REVISED K1 (run_go): the kernel issues RUN after LOADX's done token, so a run's
    layer and count are known only at its go; runs whose command comes after their load,
    with a wrong configuration on the inputs until then, give the golden rows."""
    rng = random.Random(28)
    bench = Bench(dut)
    await bench.start(idle=dict(IDLE, go_valid=0))
    fr = frames([{"shape": s, "rows": 7, "port": 1, "nports": 3, "seed": 60 + k}
                 for k, s in enumerate(["toyD_qkv", "toyD_down", "toyD_head"])])
    beats = [b for _, ww, _ in fr for b in _beats(ww)]
    await _session(bench, [(xw, rc) for xw, _, rc in fr], beats, rng, go_late=True)


@cocotb.test()
async def a_second_vector_before_the_run_replaces_the_first(dut):
    """A review (kernel contract 2.3: a second LOADX before a RUN
    replaces the first): two and three activation frames with no run between, of other
    lengths, sites and zero points, a malformed one among them; the go comes after the
    last is loaded; the run gives the rows of the last frame alone (before the fix the
    group never took the second frame and the engine hung)."""
    rng = random.Random(29)
    bench = Bench(dut)
    await bench.start(idle=dict(IDLE, go_valid=0))
    (xa, wa, ra), (xb, wb, rb), (xc, _, _), (xbad, _, _) = frames([
        {"shape": "toyD_qkv", "rows": 7, "port": 1, "nports": 3, "seed": 71},
        {"shape": "toyB_down", "rows": 5, "seed": 72},
        {"shape": "toyD_gu", "rows": 3, "seed": 73, "a4": 1},
        {"shape": "toyB_qkv", "rows": 6, "bad": "x_magic", "seed": 74}])
    n = 0
    for loads, ww, rc in (([xb, xa], wa, ra), ([xc, xbad, xb], wb, rb), ([xa, xbad], wa, ra),
                          ([xa], wa, ra)):
        sess = [(x, None) for x in loads[:-1]] + [(loads[-1], rc)]
        want = l4.lane_session(sess, _beats(ww))
        assert want != l4.lane_session([(loads[0], rc)], _beats(ww)) or len(loads) == 1
        for x in loads:
            await bench.send("x", items(x), idle_p=0.25, rng=rng)
            for _ in range(rng.randint(0, 5)):
                await FallingEdge(dut.clk)
        while True:                                    # the last load has ended
            await ReadOnly()
            ready = int(dut.go_ready.value) and not int(dut.u_xin.out_valid.value)
            await FallingEdge(dut.clk)
            if ready:
                break
        _set_cfg(dut, rc)
        dut.go_valid.value = 1
        await FallingEdge(dut.clk)
        dut.go_valid.value = 0
        recv = cocotb.start_soon(bench.receive("o", len(want), fields=("data", "last"),
                                               stall_p=0.3, rng=random.Random(n)))
        await bench.send("w", [{"data": w, "last": la} for w, la in _beats(ww)], idle_p=0.25,
                         rng=rng)
        got, _ = await recv
        assert [(g["data"], g["last"]) for g in got] == want, len(loads)
        n += len(want)
    report(vectors=n)


@cocotb.test()
async def activation_offered_during_a_run_waits(dut):
    """x and w driven by separate senders at once over several runs, each vector offered
    as soon as the run before it has started: it waits until that run ends (x_ready low
    in a run), so every row uses its own vector."""
    rng = random.Random(23)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    fr = frames([{"shape": s, "rows": 7, "port": 2, "nports": 3, "seed": k, "a4": k % 2}
                 for k, s in enumerate(["toyD_qkv", "toyD_down", "toyD_head", "toyD_gu"])])
    beats = [b for _, ww, _ in fr for b in _beats(ww)]
    await _session(bench, [(xw, rc) for xw, _, rc in fr], beats, rng, gap=0.1, stall=0.2)


@cocotb.test()
async def one_weight_beat_per_cycle(dut):
    """Nothing stalled: every weight beat of a run is taken in consecutive cycles, rows of
    three beats (credit in use) and of 37 beats; a row's word follows its last beat at the
    port by LATENCY cycles."""
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    fr = frames([{"shape": "toyB_qkv", "rows": 64, "port": 0, "seed": 31},
                 {"shape": "l1b_qkv", "rows": 96, "port": 5, "seed": 32}])
    rng = random.Random(25)
    beats = cycles = 0
    for f in fr:
        _, wst, ost = await _runs(bench, [f], rng, gap=0.0, stall=0.0)
        # from the run's second beat: the first enters the port's slice while the vector
        # is still being handed to row control, and waits there
        st = wst[0][1:]
        assert st[-1] - st[0] + 1 == len(st), "a weight beat waited"
        beats += len(st)
        cycles += st[-1] - st[0] + 1
        assert ost[0][-1] - st[-1] == LATENCY, ost[0][-1] - st[-1]
    report(cycles=cycles, elems=beats, latency_cycles=LATENCY,
           beats_per_cycle=(beats / cycles, "beats/cycle"))


@cocotb.test()
async def reset_in_the_middle_of_a_run(dut):
    rng = random.Random(26)
    bench = Bench(dut)
    await bench.start(idle=IDLE)
    fr = frames([{"shape": "toyD_down", "rows": 7, "port": 1, "seed": 41}])

    async def job():
        return await _runs(bench, fr, rng, stall=0.6)

    await bench.reset_mid_activity(job, after_cycles=60,
                                   idle={"o_valid": 0, "w_ready": 0, "x_ready": 0},
                                   inputs=IDLE)
