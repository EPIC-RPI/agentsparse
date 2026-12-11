"""cocotb test of hw/rtl/spa_sched.sv: two command sources (the back frames' fetches of
model/op_spa.py::page_commands, the front frames' centroid chunks of cent_fetches) offered
with random gaps, cycle by cycle the source each issue serves against issue_pick (a
command offered to the busy cutter keeps its turn), the requests (address, beats, in
order) the cut of the issued commands (spa_frame.requests), the segments the issued
commands' (kind, beats, planes, valid tokens); never more than MAX_OUT requests
outstanding; stream rules. Run at the configured CENT_EVERY and through every value of
it (0 and 3 by hand: `asp sim spa_sched --set CENT_EVERY=0`)."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, start
from op_spa import cent_fetches, frame_desc, issue_pick, page_commands, random_image
from spa_ref import frame as sf
from tbkit import monitor

IMG = 0x1_2000_0000
BEAT = 32
END = 5


class Port:
    """Sources in (offered at random, held until taken), requests out (taken at random,
    completed 5..60 cycles later), segments out (taken at random); the grant checked."""

    def __init__(self, pcmds, ccmds, seed, every):
        self.p, self.c, self.rng, self.every = list(pcmds), list(ccmds), random.Random(seed), every
        self.po = self.co = False
        self.turn, self.pending, self.issued = every, None, []
        self.reqs, self.segs, self.pend, self.out, self.max_out = [], [], [], 0, 0

    def drive(self, env):
        d = env.dut
        if not self.po and self.p and self.rng.random() < 0.4:
            self.po = True
        if not self.co and self.c and self.rng.random() < 0.4:
            self.co = True
        d.p_valid.value, d.c_valid.value = int(self.po), int(self.co)
        if self.po:
            k, a, n, np_, nt = self.p[0]
            d.p_kind.value, d.p_addr.value, d.p_beats.value = k, a, n
            d.p_np.value, d.p_ntok.value = np_, nt
        if self.co:
            d.c_addr.value, d.c_beats.value = self.c[0]
        d.req_ready.value = int(self.rng.random() < 0.7)
        d.seg_ready.value = int(self.rng.random() < 0.7)
        d.cpl.value = int(bool(self.pend) and self.pend[0] <= env.cycle)

    def sample(self, env):
        d = env.dut
        pv, cv, sv = int(d.p_valid.value), int(d.c_valid.value), int(d.seg_valid.value)
        cr = int(d.u_cut.cmd_ready.value)  # the library cutter's own handshake
        src = self.pending or issue_pick(self.turn, bool(pv), bool(cv), self.every)[0]
        end = src == "p" and self.p[0][0] == END
        go = src is not None and not sv and (end or cr)
        assert int(d.c_ready.value) == int(go and src == "c"), ("c_ready", env.cycle)
        assert int(d.p_ready.value) == int(go and src == "p"), ("p_ready", env.cycle)
        if go:
            self.turn = 0 if src == "c" else min(self.turn + 1, self.every)
            if src == "c":
                a, n = self.c.pop(0)
                self.issued.append((0, a, n, 4, PARAMS["T"]))
                self.co = False
            else:
                self.issued.append(self.p.pop(0))
                self.po = False
            self.pending = None
        else:
            self.pending = src if (src is not None and not sv and not end and not cr) else None
        if int(d.cpl.value):
            self.pend.pop(0)
            self.out -= 1
        if int(d.req_valid.value) and int(d.req_ready.value):
            self.reqs.append((int(d.req_addr.value), int(d.req_beats.value)))
            self.out += 1
            self.max_out = max(self.max_out, self.out)
            at = max(env.cycle + self.rng.randint(5, 60), self.pend[-1] + 1 if self.pend else 0)
            self.pend.append(at)
        if sv and int(d.seg_ready.value):
            self.segs.append((int(d.seg_kind.value), int(d.seg_beats.value),
                              int(d.seg_np.value), int(d.seg_ntok.value)))


def _frames(rng):
    out = []
    for levels, sink in ((True, True), (False, False)):
        img = random_image(rng, 30, 40, sink=sink, levels=levels)
        for nt, tiers in ((17, ((8, 8, 2), (4, 2, 5))), (0, ((2, 2, 3),)), (37, ((6, 4, 40),)),
                          (1, ((8, 8, 0),))):
            d = frame_desc(img, nt, tiers)
            r = sf.attend_frame(d, rng.integers(-127, 128, (d.g, PARAMS["D"])), img)
            out.append((d, r))
    return out


@cocotb.test()
async def grants_requests_segments_match_golden(dut):
    idle = {"p_valid": 0, "p_kind": 0, "p_addr": 0, "p_beats": 0, "p_np": 0, "p_ntok": 0,
            "c_valid": 0, "c_addr": 0, "c_beats": 0, "req_ready": 0, "cpl": 0, "seg_ready": 0}
    await start(dut, idle)
    rng = np.random.default_rng(10)
    fr = _frames(rng)
    every = PARAMS["CENT_EVERY"]
    mon = None
    # each run: the back frames' fetches of one half, the centroid chunks of the other's
    # ranked frames (as two frames in flight interleave them), and each source alone
    runs = [(fr[:4], fr[4:]), (fr[4:], fr[:4]), (fr, []), ([], fr)]
    for k, (back, front) in enumerate(runs):
        pcmds = [c for d, r in back for c in page_commands(d, r.selected, IMG)]
        ccmds = [(IMG + a, n // BEAT) for d, r in front if r.ranked
                 for a, n in cent_fetches(d)]
        port = Port(pcmds, ccmds, k, every)
        env = OperatorUnitEnv(dut, k, hooks=[port])
        mon = mon or monitor(env, {"p": ["kind", "addr", "beats", "np", "ntok"],
                                   "c": ["addr", "beats"], "req": ["addr", "beats"],
                                   "seg": ["kind", "beats", "np", "ntok"]})
        await env.run(1_000_000, until=lambda e, p=port: not p.p and not p.c and not p.pend
                      and len(p.segs) == len(p.issued) and not p.po and not p.co)
        assert len(port.issued) == len(pcmds) + len(ccmds), k
        cut = sf.requests([sf.Fetch(a, n * BEAT, "x", 0) for kd, a, n, _, _ in port.issued
                           if kd != END])
        assert port.reqs == [(a, n // BEAT) for a, n, _ in cut], k
        assert port.segs == [(kd, n, np_, nt) if kd != END else port.segs[i]
                             for i, (kd, _, n, np_, nt) in enumerate(port.issued)], k
        assert all(s[:2] == (END, 0) for s, c in zip(port.segs, port.issued) if c[0] == END)
        assert port.max_out <= PARAMS["MAX_OUT"]
    mon.check()
