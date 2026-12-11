"""cocotb test of hw/rtl/spa_smax_ybuf.sv: frames of several entries (logits of real
magnitude, the extremes of a 48-bit logit, a rising and a falling maximum, a partial last
entry, an invalid token above the maximum, a single entry) written on the logit stream
with random gaps; a reader on the other side pops each entry's candidate (slowly in
every other frame), reads the
entry's logits back from the buffer half it names and frees the entry after a random
delay. Checked: every candidate against model/op_spa.py::entry_ref, every logit read back,
never more than two entries open, stream rules, and that only an entry's first logit ever
waits (for a free half): a later logit, the last one included, is taken in the cycle it is
offered, so the candidate queue's room check (counting the push still owed, revision n1)
never holds the key side back."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, start
from op_spa import entry_ref
from tbkit import monitor

G, YW, T = PARAMS["G_MAX"], PARAMS["Y_W"], PARAMS["T"]
REF_W = YW - PARAMS["FY"] + 1
MASK = (1 << YW) - 1


def _signed(v, bits):
    return v - (1 << bits) if v >> (bits - 1) else v


class Feed:
    def __init__(self, ys, seed, p_pop=0.5):
        self.ys, self.rng, self.p_pop = list(ys), random.Random(seed), p_pop
        self.yo = False
        self.armed = False
        self.refs = []  # (mb, half) as popped
        self.reads = []  # (half, token, word) read back
        self.open = 0  # entries begun on the logit stream and not yet freed
        self.max_open = 0
        self.held = None  # the entry being read: [half, next token, wait]
        self.held_back = []  # (token, last) of a logit other than an entry's first not taken
        self.rd_pending = None

    def drive(self, env):
        d, r = env.dut, self.rng
        if self.armed and not self.yo and self.ys and r.random() < 0.6:
            self.yo = True
        d.y_valid.value = int(self.yo)
        if self.yo:
            y, t, ok = self.ys[0]
            d.y_y.value = sum((int(v) & MASK) << (YW * g) for g, v in enumerate(y))
            d.y_tok.value, d.y_ok.value, d.y_last.value = t, ok, int(t == T - 1)
        d.ref_ready.value = int(self.held is None and r.random() < self.p_pop)
        d.free.value = 0
        d.rd_addr.value = 0
        if self.held is not None:
            half, tok, wait = self.held
            if tok < T:
                d.rd_addr.value = (half << (T - 1).bit_length()) | tok
            elif wait == 0:
                d.free.value = 1
        self.rd_now = None if self.held is None or self.held[1] >= T else tuple(self.held[:2])

    def sample(self, env):
        d = env.dut
        if self.rd_pending is not None:  # the word of last cycle's address
            self.reads.append((*self.rd_pending, int(d.rd_data.value)))
        self.rd_pending = self.rd_now
        if self.yo and self.ys[0][1] != 0 and not int(d.y_ready.value):
            self.held_back.append((self.ys[0][1], int(d.y_last.value)))
        if self.yo and int(d.y_ready.value):
            if self.ys[0][1] == 0:
                self.open += 1
                self.max_open = max(self.max_open, self.open)
            self.ys.pop(0)
            self.yo = False
        if self.held is not None:
            half, tok, wait = self.held
            if tok < T:
                self.held[1] += 1
            elif int(d.free.value):
                self.held, self.open = None, self.open - 1
            else:
                self.held[2] -= 1
        if int(d.ref_valid.value) and int(d.ref_ready.value):
            mb = int(d.ref_mb.value)
            self.refs.append([_signed((mb >> (REF_W * g)) & ((1 << REF_W) - 1), REF_W)
                              for g in range(G)])
            self.held = [int(d.rd_par.value), 0, self.rng.randrange(0, 6)]


def _frames(rng):
    big = (1 << (YW - 1)) - 256  # mb = ceil(y / 256) stays in the 48-bit sum
    yield [rng.integers(-20000, 20000, (G, T)) for _ in range(5)], T
    yield [np.full((G, T), -big), np.full((G, T), big)] + [
        rng.integers(-big, big, (G, T)) for _ in range(3)], 7
    yield [rng.integers(-3000, 3000, (G, T)) + 3000 * i for i in range(6)], 1   # rising
    yield [rng.integers(-3000, 3000, (G, T)) - 4000 * i for i in range(4)], 9   # falling
    yield [rng.integers(-2 ** 20, 0, (G, T))], T


@cocotb.test()
async def candidates_and_buffer_match_golden(dut):
    idle = {k: 0 for k in ("start", "y_valid", "y_y", "y_tok", "y_ok", "y_last",
                           "ref_ready", "free", "rd_addr")}
    await start(dut, idle)
    rng = np.random.default_rng(16)
    mon = None
    for k, (ents, nlast) in enumerate(_frames(rng)):
        ys, valid, written = [], [], []
        for i, y in enumerate(ents):
            y = y.copy()
            n = nlast if i == len(ents) - 1 else T
            if n < T:
                y[:, n] = y[:, :n].max(1) + 5000  # an invalid token above the maximum
            valid.append(y[:, :n])
            written.append(y)
            ys += [(y[:, t].tolist(), t, int(t < n)) for t in range(T)]
        # odd frames: a slow reader (a candidate often still queued at the next entry's last
        # logit, which must not wait for it)
        f = Feed(ys, k, p_pop=0.5 if k % 2 == 0 else 0.03)
        env = OperatorUnitEnv(dut, k, hooks=[f])
        mon = mon or monitor(env, {"y": ["y", "tok", "ok", "last"], "ref": ["mb"]})
        dut.start.value = 1
        await env.run(1)
        dut.start.value = 0
        f.armed = True
        await env.run(50_000, until=lambda e, f=f, n=len(ents): len(f.refs) == n
                      and f.held is None and not f.ys)
        assert f.max_open <= 2, (k, f.max_open)
        assert not f.held_back, (k, f.held_back[:4])
        for i, y in enumerate(valid):
            assert f.refs[i] == entry_ref(y).tolist(), (k, i)
        reads = iter(f.reads)
        for i, y in enumerate(written):  # every token is written, valid or not
            for t in range(T):
                _, tok, word = next(reads)
                assert tok == t
                got = [_signed((word >> (YW * g)) & MASK, YW) for g in range(G)]
                assert got == y[:, t].tolist(), (k, i, t)
    mon.check()
