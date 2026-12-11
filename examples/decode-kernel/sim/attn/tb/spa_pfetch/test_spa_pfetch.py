"""cocotb test of hw/rtl/spa_pfetch.sv: command by command (kind, address, beats, planes,
valid tokens) the back frame's fetches of model/op_spa.py::page_commands for frames of
every shape (ranked with tiers, unranked, dense, levels on and off, no sink, tails of 0,
1, 16, 17, 37 and 65,535 tokens, no page selected), the page stream given with gaps, the
commands taken with gaps; the sink never while cent_wait holds it back (high for a random
time at the frame's start; the pages wait for spa_rank instead); the stream rules."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, start
from op_spa import frame_desc, page_commands, random_image, rank_pages
from spa_ref import frame as sf
from tbkit import monitor

IMG = 0x1_2000_0000


class Port:
    """Pages in (offered at random), commands out (taken at random), cent_wait high for
    the first ``hold`` cycles."""

    def __init__(self, pages, seed, hold, sink):
        self.pages, self.rng, self.hold, self.sink = list(pages), random.Random(seed), hold, sink
        self.offered, self.cmds, self.early = False, [], 0

    def drive(self, env):
        d = env.dut
        if not self.offered and self.pages and self.rng.random() < 0.5:
            self.offered = True
        d.p_valid.value = int(self.offered)
        if self.offered:
            pg = self.pages[0]
            d.p_end.value, d.p_page.value = pg[0], pg[1]
            d.p_npk.value, d.p_npv.value = pg[2] // 2, pg[3] // 2
        d.cmd_ready.value = int(self.rng.random() < 0.6)
        d.cent_wait.value = int(self.hold > 0)

    def sample(self, env):
        d = env.dut
        if self.offered and int(d.p_ready.value):
            self.pages.pop(0)
            self.offered = False
        if int(d.cmd_valid.value) and int(d.cmd_ready.value):
            k = int(d.cmd_kind.value)
            self.cmds.append((k, int(d.cmd_addr.value), int(d.cmd_beats.value),
                              int(d.cmd_np.value), int(d.cmd_ntok.value)))
            self.early += int(self.hold > 0 and self.sink and len(self.cmds) == 1)
        self.hold -= 1


@cocotb.test()
async def commands_match_golden(dut):
    idle = {"start": 0, "img_base": 0, "bases": 0, "n_tail": 0, "sink": 0, "levels": 0,
            "cent_wait": 0, "p_valid": 0, "p_page": 0, "p_npk": 0, "p_npv": 0, "p_end": 0,
            "cmd_ready": 0}
    await start(dut, idle)
    rng = np.random.default_rng(10)
    frames = []
    for levels, sink in ((True, True), (False, True), (True, False)):
        img = random_image(rng, 30, 40, sink=sink, levels=levels)
        for nt, tiers, dense in ((17, ((8, 8, 2), (4, 2, 5)), False), (0, ((2, 2, 3),), False),
                                 (16, ((6, 4, 40),), False), (37, ((4, 4, 3),), True),
                                 (1, ((8, 8, 0),), False)):
            d = frame_desc(img, nt, tiers, dense=dense)
            q = rng.integers(-127, 128, (d.g, PARAMS["D"]))
            frames.append((d, sf.attend_frame(d, q, img)))
    img = random_image(rng, 1, 65535, sink=True, levels=False)  # the tail at the u16 limit
    d = frame_desc(img, 65535, ((8, 8, 1),), g=1, n_cand=0)
    frames.append((d, sf.attend_frame(d, rng.integers(-127, 128, (1, PARAMS["D"])), img)))
    mon = None
    for k, (d, r) in enumerate(frames):
        sel = r.selected
        assert sel == rank_pages(d, r.scores)
        port = Port([(0, p, kb, vb) for p, kb, vb in sel] + [(1, 0, 0, 0)], k,
                    hold=[0, 1, 37][k % 3], sink=d.sink)
        env = OperatorUnitEnv(dut, k, hooks=[port])
        mon = mon or monitor(env, {"p": ["page", "npk", "npv", "end"],
                                   "cmd": ["kind", "addr", "beats", "np", "ntok"]})
        dut.img_base.value = IMG
        names = ("cent_base", "hdr_base", "key_base", "val_base", "sink_base", "tail_base")
        dut.bases.value = sum(getattr(d, n) << (32 * i) for i, n in enumerate(names))
        dut.n_tail.value, dut.sink.value, dut.levels.value = d.n_tail, int(d.sink), int(d.levels)
        dut.start.value = 1
        await env.run(1)
        dut.start.value = 0
        await env.run(400_000, until=lambda e, p=port: p.cmds and p.cmds[-1][0] == 5)
        want = page_commands(d, sel, IMG)
        # the end segment's planes and valid tokens are not specified (not read by spa_route)
        got = [c if c[0] != 5 else (5, 0, 0, 4, PARAMS["T"]) for c in port.cmds]
        bad = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), len(want))
        assert got == want, (k, bad, len(got), len(want), got[bad:bad + 2], want[bad:bad + 2])
        assert port.early == 0, f"{k}: the sink while cent_wait was high"
    mon.check()
