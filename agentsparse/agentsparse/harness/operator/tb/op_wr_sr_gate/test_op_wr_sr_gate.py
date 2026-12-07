"""cocotb test of rtl/op_wr_sr_gate.sv against model/soft_reset.py::wr_gate, cycle by
cycle, between a random writing unit and a model of op_wr_adapter (a burst's beats pass
only after its AW, B some cycles after its last beat, at most WR_MAX_PEND bursts
pending), with holds of random length that begin at random cycles and end only once the
gate is quiet (as op_soft_reset ends them). Besides the golden, the adapter side is
checked on its own: a request or beat shown and not taken stays with its payload, every
burst the adapter took gets exactly its beats with wr_dlast on the last, no request but
the owed one in a hold, a filler enables no byte, a quiet gate leaves nothing owed. Every
phase a hold can land in is counted and must have happened: a request shown untaken, a
beat shown untaken, mid-burst, only B owed, a beat shown with no burst (dropped), a beat
shown before its burst while that burst's request is shown untaken. The run lasts at
least MIN_CYCLES and until every phase has happened (at most MAX_CYCLES): the stimulus
follows ASP_SEED, and the rarest phases occur once or twice in 60,000 cycles, so a fixed
length failed about one seed in three. In some spells the unit requests up to
WR_MAX_PEND bursts ahead of their beats, so the gate's burst FIFO holds as many as the
adapter keeps pending."""

import os
import random

import cocotb
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.operator.model.soft_reset import wr_gate
from agentsparse.harness.operator.tb.common import start_clock_and_reset

IN = ("hold", "u_wr_valid", "u_wr_addr", "u_wr_beats", "wr_ready", "u_wr_dvalid",
      "u_wr_data", "u_wr_dstrb", "u_wr_dlast", "wr_dready", "wr_pending")
OUT = ("wr_valid", "u_wr_ready", "wr_dvalid", "u_wr_dready", "quiet")
PAY = ("wr_addr", "wr_beats", "wr_data", "wr_dstrb", "wr_dlast")
MAX_PEND = 32
BB = 32


class Unit:
    """A writing unit: requests (up to three before their beats; in "ahead" spells up to
    MAX_PEND, beats slower), then their beats in order, each held until taken, in busy and
    idle spells; sometimes a beat shown before its burst is requested (computed early);
    reset drops everything (a hold)."""

    def __init__(self, rng):
        self.rng = rng
        self.busy = 1
        self.ahead = 0
        self.reset()

    def reset(self):
        self.req = None  # shown request (addr, beats)
        self.plan = None  # the next request, chosen before it is shown
        self.todo = []  # bursts requested and taken, beats still to give: [beats left, ...]
        self.beat = None  # shown beat (data, strb, last)
        self.k = 0  # beats given of todo[0]

    def show(self):
        r = self.rng
        if r.random() < 0.004:
            self.busy = 1 - self.busy
        if r.random() < 0.002:
            self.ahead = 1 - self.ahead
        if self.plan is None:
            self.plan = (r.getrandbits(20) * BB, r.randint(1, 16))
        cap = MAX_PEND if self.ahead else 3
        if self.req is None and len(self.todo) < cap and self.busy and r.random() < 0.3:
            self.req = self.plan
        if self.beat is None and r.random() < (0.1 if self.ahead else 0.5):
            if self.todo:
                n = self.todo[0]
            elif r.random() < 0.05 and (self.busy or self.req is not None):
                n = (self.req or self.plan)[1]  # early: before its burst is taken
            else:
                n = 0
            if n:
                self.beat = (r.getrandbits(256), r.getrandbits(32) or 1, int(self.k == n - 1))
        return self.req, self.beat

    def taken(self, req, beat):
        if req:
            self.todo.append(self.req[1])
            self.req = self.plan = None
        if beat:
            self.beat = None
            self.k += 1
            if self.k == self.todo[0]:
                self.todo.pop(0)
                self.k = 0


class Adapter:
    """op_wr_adapter as the gate sees it: bursts taken, their AW accepted a few cycles
    later, beats taken only for a burst whose AW was accepted, B after the last beat."""

    def __init__(self, rng):
        self.rng = rng
        self.bursts = []  # [beats, given, aw accepted]
        self.b = []  # cycles until each owed B
        self.pending = 0

    def readies(self):
        r = self.rng
        front = next((b for b in self.bursts if b[1] < b[0]), None)
        return (int(r.random() < 0.6 and self.pending < MAX_PEND),
                int(r.random() < 0.6 and front is not None and front[2]))

    def step(self, req, beat, last):
        r = self.rng
        self.b = [d - 1 for d in self.b]
        self.pending -= sum(1 for d in self.b if d == 0)
        self.b = [d for d in self.b if d > 0]
        for b in self.bursts:
            if not b[2] and r.random() < 0.5:
                b[2] = 1
                break
        if beat:
            front = next(b for b in self.bursts if b[1] < b[0])
            front[1] += 1
            assert bool(last) == (front[1] == front[0]), "wr_dlast not on the burst's last beat"
            if front[1] == front[0]:
                self.b.append(r.randint(1, 12))
                self.bursts.remove(front)
        if req is not None:
            self.bursts.append([req, 0, 0])
            self.pending += 1

    def owed(self):
        return sum(b[0] - b[1] for b in self.bursts)


MIN_CYCLES, MAX_CYCLES = 60000, 400000  # run at least the first, at most the second


@cocotb.test()
async def gate_matches_golden_and_keeps_the_channel_legal(dut):
    await start_clock_and_reset(dut, low=IN)
    rng = random.Random(int(os.environ.get("ASP_SEED", "1")) * 31 + 5)
    unit, ad = Unit(rng), Adapter(rng)
    cyc, got = [], []
    hold, held = 0, 0
    cover = dict.fromkeys(("req_owed", "beat_owed", "mid_burst", "b_only", "beat_dropped",
                           "req_and_early_beat", "filler", "bursts_over_4"), 0)
    last_out = None
    for i in range(MAX_CYCLES):
        if i >= MIN_CYCLES and all(cover.values()):
            break  # every phase seen (the stimulus is seeded: stop on coverage, not a count)
        # holds at random cycles, more often in the rare phases
        # (an early beat alone; an early beat with its burst's request shown, untaken)
        rare = unit.beat is not None and not unit.todo and not ad.bursts
        if not hold and rng.random() < (0.3 if rare else 0.006):
            hold, held = 1, 0
            unit.reset()  # the unit's reset: it shows nothing until the hold ends
            prev = last_out or {}
            ins = cyc[-1] if cyc else {}
            cover["req_owed"] += bool(ins.get("u_wr_valid") and not ins.get("wr_ready"))
            cover["beat_owed"] += bool(ins.get("u_wr_dvalid") and not ins.get("wr_dready"))
            cover["mid_burst"] += any(0 < b[1] < b[0] for b in ad.bursts)
            cover["b_only"] += bool(ad.pending and not ad.bursts)
            early = bool(ins.get("u_wr_dvalid") and not ins.get("wr_dready")
                         and not ad.bursts and not prev.get("_req_fire"))
            shown = bool(ins.get("u_wr_valid") and not ins.get("wr_ready"))
            cover["beat_dropped"] += early and not shown
            cover["req_and_early_beat"] += early and shown
        req, beat = (None, None) if hold else unit.show()
        wr_ready, wr_dready = ad.readies()
        c = {"hold": hold, "u_wr_valid": int(req is not None),
             "u_wr_addr": req[0] if req else 0, "u_wr_beats": req[1] if req else 1,
             "u_wr_dvalid": int(beat is not None), "u_wr_data": beat[0] if beat else 0,
             "u_wr_dstrb": beat[1] if beat else 0, "u_wr_dlast": beat[2] if beat else 0,
             "wr_ready": wr_ready, "wr_dready": wr_dready, "wr_pending": ad.pending}
        for k in IN:
            getattr(dut, k).value = c[k]
        await ReadOnly()
        o = {k: int(getattr(dut, k).value) for k in OUT + PAY}
        req_fire = o["wr_valid"] and wr_ready
        beat_fire = o["wr_dvalid"] and wr_dready
        o["_req_fire"] = req_fire
        # the adapter side on its own
        if last_out is not None:
            lp, lc = last_out, cyc[-1]
            if lp["wr_valid"] and not lc["wr_ready"]:
                assert o["wr_valid"] and (o["wr_addr"], o["wr_beats"]) == \
                    (lp["wr_addr"], lp["wr_beats"]), f"cycle {i}: request dropped or changed"
            if lp["wr_dvalid"] and not lc["wr_dready"]:  # always: at a hold's start too
                assert o["wr_dvalid"] and all(o[k] == lp[k] for k in PAY[2:]), \
                    f"cycle {i}: beat dropped or changed"
        if hold and o["wr_valid"]:
            assert last_out and last_out["wr_valid"] and not cyc[-1]["wr_ready"], \
                f"cycle {i}: a new request in a hold"
        if hold and beat_fire and o["wr_dstrb"] == 0:
            cover["filler"] += 1
            assert o["wr_data"] == 0
        if hold and o["quiet"]:
            assert ad.owed() == 0 and ad.pending == 0 and not o["wr_valid"], f"cycle {i}"
        cover["bursts_over_4"] += len(ad.bursts) > 4
        got.append(o)
        cyc.append(c)
        last_out = o
        await RisingEdge(dut.clk)
        if not hold:
            unit.taken(req is not None and o["u_wr_ready"], beat is not None and o["u_wr_dready"])
        ad.step(o["wr_beats"] if req_fire else None, beat_fire and bool(ad.bursts),
                o["wr_dlast"])
        if hold:
            held += 1
            if o["quiet"] and held > 3 and rng.random() < 0.3:
                hold = 0
    want = wr_gate(cyc)
    for i, (g, w) in enumerate(zip(got, want, strict=True)):
        for k in OUT:
            assert g[k] == w[k], f"cycle {i}: {k} {g[k]} (golden {w[k]}), inputs {cyc[i]}"
        if w["wr_valid"]:
            assert (g["wr_addr"], g["wr_beats"]) == (w["wr_addr"], w["wr_beats"]), i
        if w["wr_dvalid"]:
            assert all(g[k] == w[k] for k in PAY[2:]), f"cycle {i}: beat payload"
    dut._log.info(f"phases at a hold's start: {cover}")
    assert all(cover.values()), cover
