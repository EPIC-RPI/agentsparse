"""cocotb test of hw/rtl/spa_smax_wpipe.sv: frames of several entries (logits of real
magnitude, extreme logits, a rising and a falling maximum, a partial last entry, one
entry, logits far below the reference so the weight underflows) whose logits sit in a
two-half buffer model with a registered read (the bench's Ram, the key side's role); the
reference m and the rescale request of each entry from model/op_spa.py::entry_ref and
ref_update, switched at the entry's first token as spa_smax_ref does; each entry's
reference offered after a random delay. Checked: every weight against
model/op_spa.py::token_weights, value tokens passed through, invalid tokens dropped, the
rescale on an entry's first token, the end marker last, the entry pulses, stream rules."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, Ram, start
from op_spa import entry_ref, ref_update, token_weights
from tbkit import monitor

G, YW, EW, T = PARAMS["G_MAX"], PARAMS["Y_W"], PARAMS["EXP_W"] + 1, PARAMS["T"]
REF_W = YW - PARAMS["FY"] + 1
TOK_W = (T - 1).bit_length()


def _word(vals, bits):
    return sum((int(v) & ((1 << bits) - 1)) << (bits * g) for g, v in enumerate(vals))


class Feed:
    def __init__(self, ents, vs, refs, ram, seed):
        self.ents, self.vs, self.refs, self.ram = ents, list(vs), refs, ram
        self.rng = random.Random(seed)
        self.vo, self.armed = False, False
        self.entry = 0  # the entry whose first token comes next
        self.par = 0  # the buffer half of the entry being read
        self.m = [0] * G
        self.wait = self.rng.randrange(0, 5)  # cycles until the next entry's reference
        self.out, self.firsts, self.dones = [], 0, 0
        self._load(0)
        self._load(1)

    def _load(self, i):  # the key side's write of entry i into half i % 2
        if i < len(self.ents):
            for t in range(T):
                self.ram.words[((i % 2) << TOK_W) | t] = _word(self.ents[i][:, t], YW)

    def drive(self, env):
        d, r = env.dut, self.rng
        if self.armed and not self.vo and self.vs and r.random() < 0.6:
            self.vo = True
        d.v_valid.value = int(self.vo)
        if self.vo:
            code, t, ok, sv, end = self.vs[0]
            d.v_code.value, d.v_tok.value, d.v_ok.value = code, t, ok
            d.v_last.value, d.v_raw.value, d.v_np.value = int(t == T - 1 and not end), t % 2, 1 + t % 4
            d.v_sv.value, d.v_end.value = sv, end
        nxt = self.refs[self.entry] if self.entry < len(self.refs) else None
        d.ref_ok.value = int(nxt is not None and self.wait == 0)
        if nxt is not None:
            d.up.value = _word(np.minimum(nxt["up"], 63), 6)
            d.resc.value = int(nxt["resc"])
        d.m.value = _word(self.m, REF_W)
        d.rd_par.value = self.par
        d.w_ready.value = int(r.random() < 0.6)

    def sample(self, env):
        d = env.dut
        self.wait = max(0, self.wait - 1)
        if int(d.first_take.value):
            self.m = self.refs[self.entry]["m"].tolist()
            self.entry += 1
            self.firsts += 1
            self.wait = self.rng.randrange(0, 5)
        if int(d.done.value):
            self.dones += 1
            self.par ^= 1
            self._load(self.dones)  # entry dones - 2, in that half, has left LOGIT
        if self.vo and int(d.v_ready.value):
            self.vs.pop(0)
            self.vo = False
        if int(d.w_valid.value) and int(d.w_ready.value):
            e, up = int(d.w_e.value), int(d.w_up.value)
            self.out.append((int(d.w_code.value), int(d.w_sv.value), int(d.w_end.value),
                             [(e >> (EW * g)) & ((1 << EW) - 1) for g in range(G)],
                             int(d.w_resc.value), [(up >> (6 * g)) & 63 for g in range(G)],
                             int(d.w_raw.value), int(d.w_np.value)))


def _frames(rng):
    big = 1 << (YW - 4)
    yield [rng.integers(-20000, 20000, (G, T)) for _ in range(5)], T
    yield [np.full((G, T), -big), np.full((G, T), big)] + [
        rng.integers(-big, big, (G, T)) for _ in range(3)], 7
    yield [rng.integers(-3000, 3000, (G, T)) + 3000 * i for i in range(6)], 1   # rising
    yield [rng.integers(-3000, 3000, (G, T)) - 4000 * i for i in range(4)], 9   # falling
    yield [rng.integers(-2 ** 20, 0, (G, T))], T


@cocotb.test()
async def weights_match_golden(dut):
    idle = {k: 0 for k in ("v_valid", "v_code", "v_tok", "v_ok", "v_last", "v_raw", "v_np",
                           "v_sv", "v_end", "ref_ok", "m", "up", "resc", "rd_par", "rd_data",
                           "w_ready")}
    await start(dut, idle)
    rng = np.random.default_rng(18)
    mon = None
    for k, (ents, nlast) in enumerate(_frames(rng)):
        vs, valid, refs, m = [], [], [], None
        for i, y in enumerate(ents):
            n = nlast if i == len(ents) - 1 else T
            valid.append(y[:, :n])
            m, up = ref_update(m, entry_ref(y[:, :n]))
            refs.append({"m": m, "up": up, "resc": i > 0 and bool((up > 0).any())})
            for t in range(T):
                vs.append((int(rng.integers(0, 1 << 60)), t, int(t < n), int(rng.integers(1, 65536)), 0))
        vs.append((0, 0, 0, 0, 1))
        ram = Ram({}, rd="rd")
        f = Feed(ents, vs, refs, ram, k)
        env = OperatorUnitEnv(dut, k, hooks=[f], rams=[ram])
        mon = mon or monitor(env, {
            "v": ["code", "tok", "ok", "last", "raw", "np", "sv", "end"],
            "w": ["code", "raw", "np", "sv", "e", "resc", "up", "end"]})
        f.armed = True
        await env.run(50_000, until=lambda e, f=f: f.out and f.out[-1][2] == 1)
        assert (f.firsts, f.dones) == (len(ents), len(ents)), k
        got = iter(f.out)
        kept = iter([v for v in vs if v[2] or v[4]])
        for i, (y, ref) in enumerate(zip(valid, refs, strict=True)):
            want = token_weights(y, ref["m"])
            for t in range(y.shape[1]):
                code, sv, end, e, resc, up, raw, np_ = next(got)
                v = next(kept)
                assert (code, sv, end) == (v[0], v[3], 0) and (raw, np_) == (t % 2, 1 + t % 4)
                assert e == want[:, t].tolist(), (k, i, t)
                assert up == np.minimum(ref["up"], 63).tolist(), (k, i, t)
                assert resc == int(t == 0 and ref["resc"]), (k, i, t)
        assert next(got)[2] == 1 and next(got, None) is None
    mon.check()
