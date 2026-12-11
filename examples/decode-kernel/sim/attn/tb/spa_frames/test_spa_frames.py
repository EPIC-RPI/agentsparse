"""cocotb test of hw/rtl/spa_frames.sv: every output of every cycle against
model/op_spa.py::frame_stages replayed on the run's inputs, with an environment that keeps the protocol of op_spa
(spa_front holds a frame from its start until f_free and loads the next only with
load_ok; a ranked frame's selection ends at random after its start, and its centroids are
issued at random before that; the back frame's last output beat at random after k_start),
ranked and unranked frames mixed, long and short stages on either side; and the frame
fields carried from the front to the back register at each load."""

import random

import cocotb
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, start
from op_spa import frame_stages




class Front:
    """The frame spa_front holds: its number, whether it is ranked, the cycles until its
    centroids are all issued, then until its selection ends (s1_done pulses once)."""

    def __init__(self, num, ranked, c_left, s_left):
        self.num, self.ranked, self.c, self.s, self.pulsed = num, ranked, c_left, s_left, False

    def s1_done(self):
        return self.ranked and self.c == 0 and self.s == 0 and not self.pulsed

    def c_busy(self):
        return self.ranked and self.c > 0

    def tick(self):
        if self.s1_done():
            self.pulsed = True
        elif self.c > 0:
            self.c -= 1
        elif self.s > 0:
            self.s -= 1


class Env:
    """The front, the selection, the centroid fetch and the back stage around the DUT,
    driven by the DUT's own outputs; inputs and outputs logged for the golden replay."""

    OUTS = ("f_free", "k_start", "k_thr", "cent_wait", "load_ok", "idle", "fpar", "kpar")

    def __init__(self, n_frames, seed):
        self.rng, self.left = random.Random(seed), n_frames
        self.front, self.f_start, self.wait_load = None, False, 0
        self.k_left, self.loaded, self.num, self.ins, self.outs = None, [], 0, [], []

    def _ins(self):
        f = self.front
        return (f is not None, self.f_start, f is not None and f.ranked,
                f is not None and f.s1_done(), f is not None and f.c_busy(), self.k_left == 0)

    def drive(self, env):
        d = env.dut
        held, fs, rk, s1, cb, kd = self._ins()
        d.f_held.value, d.f_start.value, d.f_ranked.value = int(held), int(fs), int(rk)
        d.f_frame.value = self.front.num if held else 0
        d.s1_done.value, d.c_busy.value, d.k_done.value = int(s1), int(cb), int(kd)

    def sample(self, env):
        d = env.dut
        self.ins.append(self._ins())
        o = {k: int(getattr(d, k).value) for k in self.OUTS}
        self.outs.append(o)
        if o["k_start"]:
            self.loaded.append(int(d.k_frame.value))
            self.k_left = self.rng.choice([1, 2, 5, 40, 200])
        elif self.k_left is not None:
            self.k_left = None if self.k_left == 0 else self.k_left - 1
        self.f_start = False
        if self.front is not None:
            self.front.tick()
        if o["f_free"]:
            self.front = None
            self.wait_load = self.rng.choice([1, 1, 3, 20])
        elif self.front is None and self.left and o["load_ok"]:
            self.wait_load -= 1
            if self.wait_load <= 0:  # spa_front: load, sum, check, then the frame's start
                self.num = (self.num + 1) % 256
                self.front = Front(self.num, self.rng.random() < 0.7,
                                   self.rng.choice([1, 2, 30, 150]),
                                   self.rng.choice([1, 3, 90, 400]))
                self.f_start = True
                self.left -= 1


@cocotb.test()
async def stages_match_golden(dut):
    await start(dut, {"f_held": 0, "f_start": 0, "f_ranked": 0, "f_frame": 0, "s1_done": 0,
                      "c_busy": 0, "k_done": 0})
    for k in range(6):
        e = Env(40, k)
        env = OperatorUnitEnv(dut, k, hooks=[e])
        await env.run(200_000, until=lambda _, e=e: not e.left and e.front is None
                      and e.k_left is None and int(dut.idle.value))
        want = frame_stages(e.ins, PARAMS["FLIGHT"])
        for c, (g, w) in enumerate(zip(e.outs, want)):
            bad = {n: (g[n], int(w[n])) for n in Env.OUTS if g[n] != int(w[n])}
            assert not bad, (k, c, bad)
        assert e.loaded == [(i + 1) % 256 for i in range(40)], (k, e.loaded[:5])
        # reset between runs (no hooks: the golden model of the next run starts from reset)
        quiet = OperatorUnitEnv(dut, k)
        for n in ("f_held", "f_start", "f_ranked", "f_frame", "s1_done", "c_busy", "k_done"):
            getattr(dut, n).value = 0
        dut.rst_n.value = 0
        await quiet.run(2)
        dut.rst_n.value = 1
        await quiet.run(1)
