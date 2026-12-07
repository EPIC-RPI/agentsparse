"""cocotb test of the controller alone (rtl/mc_bench_top.sv: mc_top and the counters)
under seeded random traffic,
against the DRAM device model and its timing checker.

Driven by ``sim/run.py::random_traffic`` through ``ASP_MC_SPEC`` (JSON): ``{"params":
{...}, "seed": n, "beats": n, "out": "result.json"}``. The traffic mixes sequential runs,
requests that revisit a few rows of one bank (row hits and conflicts) and scattered
requests, 1..MAX_BURST beats each (never across a 4 KiB page), on random tags, with
random request gaps and response back-pressure. It passes when every constraint holds
(the checker raises otherwise), every response beat equals the golden stream
(``model/split.py``, ``model/slots.py``, ``model/rd_mask.py``, ``model/rdpath.py``), and
the controller's command counters equal the device's, and the user port keeps the
valid/ready rules (the protocol monitor on ``req`` and ``rsp``).

``reset_mid_traffic`` resets the controller (and the device with it, ``env.DramDriver``)
in the middle of traffic, then runs fresh traffic with every check of ``random_traffic``:
the reset must leave no request, response or counter behind. ``idle_latency`` checks the
latencies and the row counters of three requests whose row outcome the stimulus fixes
(a closed bank, a hit, a conflict).
"""

import json
import os
import random
from pathlib import Path

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.lib.monitor import attach
from agentsparse.harness.mem_ctrl.model import config, latency, rd_mask, rdpath, sched, slots, split
from agentsparse.harness.mem_ctrl.sim.env import UserDriver, read_counters, start

USER_FIELDS = {"req": ("addr", "beats", "tag"), "rsp": ("data", "tag")}

SPEC = json.loads(Path(os.environ["ASP_MC_SPEC"]).read_text()) if "ASP_MC_SPEC" in os.environ \
    else {}


def traffic(p, rng, beats_total):
    """Seeded requests (byte address, beats, tag) of three kinds."""
    page, bb = p["PAGE_BYTES"], p["BEAT_BYTES"]
    span = 1 << p["DEV_AW"]
    reqs, beats = [], 0
    hot = [rng.randrange(0, span, page) for _ in range(3)]  # rows a few requests revisit
    while beats < beats_total:
        kind = rng.random()
        n = rng.randint(1, p["MAX_BURST"])
        if kind < 0.35:  # a sequential run
            base = rng.randrange(0, span, page)
            for k in range(rng.randint(2, 8)):
                a = base + k * n * bb
                if a % page + n * bb <= page:
                    reqs.append((a, n, rng.randrange(1 << p["TAG_W"])))
                    beats += n
            continue
        if kind < 0.7:  # one of a few rows: hits and conflicts (16 KiB apart: same bank)
            a = (rng.choice(hot) + rng.choice((0, 16384, 32768))) % span
            a += rng.randrange(0, page - n * bb + 1, bb)
        else:  # scattered
            a = rng.randrange(0, span, bb)
            a -= max(0, a % page + n * bb - page)
        reqs.append((a, n, rng.randrange(1 << p["TAG_W"])))
        beats += n
    return reqs


def beat_data(addr, bb):
    return random.Random(addr).randbytes(bb)


class OldestWatch:
    """The starvation checker: every cycle, the oldest waiting entry (the golden
    ``sched.pick_oldest`` over the queue's wait bits) and how long it has been the oldest
    without its RD issuing; the longest wait is checked against ``oldest_wait_bound``."""

    def __init__(self, dut, p):
        self.dut, self.p, self.longest, self.cur, self.since = dut, p, 0, None, 0

    async def run(self):
        q = self.dut.u_ctrl.u_front
        while True:
            await RisingEdge(self.dut.clk)
            await ReadOnly()
            wait = int(q.wait_vec.value)
            found, idx = sched.pick_oldest(wait, int(q.head.value), self.p["QUEUE_DEPTH"])
            if not found:
                self.cur = None
                continue
            if idx != self.cur:
                self.cur, self.since = idx, 0
            self.since += 1
            self.longest = max(self.longest, self.since)


@cocotb.test()
async def random_traffic(dut):
    p = config.params(SPEC.get("params"))
    rng = random.Random(SPEC.get("seed", 1))
    reqs = traffic(p, rng, int(SPEC.get("beats", 1500)))
    drv = await start(dut, p, idle={"req_valid": 0, "rsp_ready": 0, "slot_cfg": 0})
    mon = attach(dut, streams=["req", "rsp"], fields=USER_FIELDS, clk="clk", rst="rst_n",
                 strict=False)
    result = await traffic_checked(dut, p, drv, reqs, rng)
    Path(SPEC.get("out", "result.json")).write_text(json.dumps(result, indent=1))
    mon.stop()
    mon.check()  # a refused request withdrawn, a response dropped: the port rules


@cocotb.test(skip=not SPEC.get("reset_mid_traffic"))  # random_traffic(reset_mid_traffic=)
async def reset_mid_traffic(dut):
    """Reset in the middle of traffic (requests queued, reads in flight), then fresh
    traffic checked as ``random_traffic`` checks it."""
    p = config.params(SPEC.get("params"))
    rng = random.Random(SPEC.get("seed", 1) + 1000)
    drv = await start(dut, p, idle={"req_valid": 0, "rsp_ready": 0, "slot_cfg": 0})
    dut.slot_cfg.value = int(SPEC.get("slot_cfg", 0))
    first = traffic(p, rng, 400)
    txs = [t for a, n, tag in first for t in split.split(a, n, tag, p)]
    for a, _, _ in txs:
        drv.dev.load(a << p["BB_BITS"], beat_data(a << p["BB_BITS"], p["BEAT_BYTES"]))
    user = UserDriver(dut, first, seed=rng.randrange(1 << 30))
    await user.run(300, p["BEAT_BYTES"])  # stops mid-traffic
    busy = len(user.rsp) < sum(b for _, b, _ in first)
    dut.rst_n.value = 0
    dut.req_valid.value = 0  # the user side is quiet in reset
    dut.rsp_ready.value = 0
    for _ in range(4):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    await RisingEdge(dut.clk)
    assert busy and user.accepted, "the reset came after the traffic had ended"
    cnt = read_counters(dut, p)
    per_request = ("row_hits", "row_misses", "row_conflicts", "cmd_act", "cmd_rd",
                   "rsp_beats")
    assert not any(cnt[k] for k in per_request), f"counters not cleared by the reset: {cnt}"
    after = await traffic_checked(dut, p, drv, traffic(p, rng, 400), rng)
    Path(SPEC.get("out", "result.json")).with_suffix(".reset.json").write_text(json.dumps(
        {"accepted_before_reset": len(user.accepted), "beats_before_reset": len(user.rsp),
         "transactions_after": after["transactions"]}))


async def traffic_checked(dut, p, drv, reqs, rng):
    """Run ``reqs`` through the controller and check every response beat against the
    golden stream, the command counters against the device's, the row counters' sum and
    the starvation bound. Returns the result the test writes."""
    bb = p["BEAT_BYTES"]
    cfg = int(dut.slot_cfg.value)
    txs = [t for a, n, tag in reqs for t in split.split(a, n, tag, p)]
    for a, _, _ in txs:
        drv.dev.load(a << p["BB_BITS"], beat_data(a << p["BB_BITS"], bb))
    watch = OldestWatch(dut, p)
    cocotb.start_soon(watch.run())
    user = UserDriver(dut, reqs, seed=rng.randrange(1 << 30))
    cycles = await user.run(200 * len(txs) * p["T_BL"] + 20000, bb)
    for _ in range(4):
        await RisingEdge(dut.clk)
    # golden response stream: request slot, then the DRAM data, then the read slot
    slotted = (slots.req_dedup if p["REQ_SLOT"] == "mc_req_dedup" else slots.req_pass)(txs, cfg)
    xform = (lambda b: rd_mask.mask_beat(b, cfg, p)) if p["RD_SLOT"] == "mc_rd_mask" \
        else (lambda b: slots.rd_pass(b, cfg))
    want = rdpath.return_stream(
        (None if reuse else xform(beat_data(a << p["BB_BITS"], bb)), tag, last)
        for a, tag, last, reuse in slotted)
    got = [(d, t, last) for _, d, t, last in user.rsp]
    cnt = read_counters(dut, p)
    dev = drv.dev.counts
    result = {"cycles": cycles, "requests": len(reqs), "transactions": len(txs),
              "counters": cnt, "device": dev, "refreshes": drv.dev.refs,
              "fetched": sum(not r for *_, r in slotted), "oldest_wait_max": watch.longest,
              "oldest_wait_bound": sched.oldest_wait_bound(p)}
    assert len(got) == len(want), f"{len(got)} response beats, want {len(want)}"
    bad = [k for k, (g, w) in enumerate(zip(got, want, strict=True)) if g != w]
    assert not bad, f"{len(bad)} response beats differ, first at {bad[0]}"
    assert cnt["cmd_rd"] == dev["RD"] == result["fetched"], (cnt["cmd_rd"], dev["RD"])
    assert cnt["cmd_act"] == dev["ACT"] and cnt["cmd_ref"] == dev["REF"]
    assert cnt["cmd_pre"] + cnt["cmd_prea"] == dev["PRE"] + dev["PREA"]
    assert cnt["row_hits"] + cnt["row_misses"] + cnt["row_conflicts"] == result["fetched"]
    assert cnt["rsp_beats"] == len(want)
    assert cnt["sched_drops"] == 0, "a pick was illegal at issue: a prediction was wrong"
    assert watch.longest <= sched.oldest_wait_bound(p), \
        f"the oldest request waited {watch.longest} cycles (bound {sched.oldest_wait_bound(p)})"
    if p["REFRESH"]:
        assert drv.dev.refs >= cycles // p["T_REFI"] - 1, "refresh did not keep up"
    return result


@cocotb.test()
async def idle_latency(dut):
    """Single-beat requests on an idle controller, each long after the previous one: a
    closed bank, then the same row (hit), then another row of the bank (conflict), then
    that row again (a second hit). Cycles from request to response =
    model/latency.py::idle_latency; the row counters must read what the stimulus fixes."""
    p = config.params(SPEC.get("params"))
    await start(dut, p, idle={"req_valid": 0, "rsp_ready": 1, "slot_cfg": 0})
    row = 1 << p["ROW_LSB"]
    got = {}
    for kind, addr in (("closed", 0), ("hit", p["BEAT_BYTES"] * 2), ("conflict", row),
                       ("hit2", row + p["BEAT_BYTES"] * 4)):
        dut.req_valid.value, dut.req_addr.value, dut.req_beats.value = 1, addr, 1
        dut.req_tag.value = 0
        await ReadOnly()
        while not int(dut.req_ready.value):
            await RisingEdge(dut.clk)
            await ReadOnly()
        await RisingEdge(dut.clk)
        dut.req_valid.value = 0
        cyc = 1  # cycles since the handshake
        while True:
            await ReadOnly()
            if int(dut.rsp_valid.value):
                break
            await RisingEdge(dut.clk)
            cyc += 1
        got[kind] = cyc
        for _ in range(p["T_RAS"] + p["T_RC"] + 20):
            await RisingEdge(dut.clk)
    want = {k: latency.idle_latency("hit" if k == "hit2" else k, p) for k in got}
    assert got == want, f"idle latency {got}, golden {want}"
    # two hits, one miss, one conflict, fixed by the stimulus and all different from each
    # other's counts where it matters (row hits and misses swapped in mc_counters once
    # survived every merge-tier test)
    cnt = read_counters(dut, p)
    rows = {k: cnt[k] for k in ("row_hits", "row_misses", "row_conflicts")}
    assert rows == {"row_hits": 2, "row_misses": 1, "row_conflicts": 1}, rows
    assert cnt["rsp_beats"] == 4 and cnt["cmd_rd"] == 4 and cnt["cmd_act"] == 2, cnt
