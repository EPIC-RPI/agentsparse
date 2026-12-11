"""cocotb test of hw/rtl/spa_cfetch.sv: command by command (address, beats) the centroid
fetches of model/op_spa.py::cent_fetches for ranked frames of every shape (one candidate,
fewer than a chunk, page_first inside a chunk and at its start, n_cand = N_CAND_MAX, the
u16 limits of page_first), none for an unranked frame; the command stream taken with gaps;
busy until the last command is taken; the stream rules."""

import random

import cocotb
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, start
from op_spa import cent_fetches
from spa_ref import frame as sf
from tbkit import monitor

IMG = 0x1_2000_0000
BEAT = 32


def _desc(nc, pf, cb):
    return sf.FrameDesc(cent_base=cb, hdr_base=0, key_base=0, val_base=0, sink_base=0,
                        tail_base=0, page_first=pf, n_cand=nc, n_tail=0, kappa_q=1, kf=20,
                        g=1, tiers=((4, 4, 1),))


class Take:
    """Takes commands at random; logs them and whether busy matched c_valid."""

    def __init__(self, seed):
        self.rng, self.cmds, self.busy_ok = random.Random(seed), [], True

    def drive(self, env):
        env.dut.c_ready.value = int(self.rng.random() < 0.6)

    def sample(self, env):
        d = env.dut
        self.busy_ok &= int(d.busy.value) == int(d.c_valid.value)
        if int(d.c_valid.value) and int(d.c_ready.value):
            self.cmds.append((int(d.c_addr.value), int(d.c_beats.value)))


@cocotb.test()
async def chunks_match_golden(dut):
    await start(dut, {"start": 0, "img_base": 0, "cent_base": 0, "page_first": 0,
                      "n_cand": 0, "ranked": 0, "c_ready": 0})
    nmax = PARAMS["N_CAND_MAX"]
    cases = [(1, 1, 0x1000, True), (3, 1, 0x1000, True), (9, 0, 0x2000, True),
             (17, 6, 0x4000, True), (64, 3, 0, True), (nmax, 1, 0x8000, True),
             (5, 65535, 0xFFFF_F000, True), (65535, 2, 0x100, True), (7, 4, 0x40, False)]
    mon = None
    for k, (nc, pf, cb, ranked) in enumerate(cases):
        take = Take(k)
        env = OperatorUnitEnv(dut, k, hooks=[take])
        mon = mon or monitor(env, {"c": ["addr", "beats"]})
        dut.img_base.value, dut.cent_base.value = IMG, cb
        dut.page_first.value, dut.n_cand.value, dut.ranked.value = pf, nc, int(ranked)
        dut.start.value = 1
        await env.run(1)
        dut.start.value = 0
        await env.run(2_000_000, until=lambda e: not int(e.dut.busy.value))
        await env.run(3)
        want = [(IMG + a, n // BEAT) for a, n in cent_fetches(_desc(nc, pf, cb))] if ranked \
            else []
        assert take.cmds == want, (k, take.cmds[:4], want[:4])
        assert take.busy_ok, k
    mon.check()
