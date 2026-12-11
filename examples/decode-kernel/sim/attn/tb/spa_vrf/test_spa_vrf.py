"""cocotb test of hw/rtl/spa_vrf.sv: frames of entries (raw int8, sign-magnitude and two's
complement value codes, weights from 0 to 2^16, scales at 65535, rescales by 1 to 63 bits
and none, in one-bit passes) given as the operations spa_vseq issues (model/op_spa.py::vacc_ops) with the
products of model/op_spa.py::vmul_products, random idle cycles between them; each frame
read out for g = 1 .. G_MAX and cleared, back to back. Checked: every row and den read
against model/op_spa.py::vacc_sums, and zeros after the clear."""

import random

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, signed, start
from op_spa import MODE_RAW, MODE_SIGNMAG, MODE_TWOS, deq_lane, vacc_ops, vacc_sums, vmul_products

D, G, VL, EW = PARAMS["D"], PARAMS["G_MAX"], PARAMS["VLANES"], PARAMS["EXP_W"] + 1
ACC_W = PARAMS["ACC_W"]
R = D // VL
P2_W = 16 + 8 + EW + 2
OPS = {"clear": 0, "shift": 1, "add": 2}


def _pack(a, w):
    return sum((int(v) & ((1 << w) - 1)) << (w * i) for i, v in enumerate(a))


class Feed:
    """Drives one operation or one row read per busy cycle, idle cycles at random. The next
    cycle is chosen one cycle ahead (o_soon announces an operation, as spa_vmul does); a row
    read is followed by an idle cycle (the rows rotate then, as spa_vseq leaves it)."""

    def __init__(self, items, seed):
        self.items, self.rng, self.armed = list(items), random.Random(seed), False
        self.now, self.nxt, self.k = None, None, 0
        self.rows = []

    def drive(self, env):
        d = env.dut
        self.now, self.nxt = self.nxt, None
        busy = self.k + (self.now is not None)  # items taken by the end of this cycle
        if (self.armed and busy < len(self.items) and (self.now is None or self.now[0] != "read")
                and self.rng.random() < 0.7):
            self.nxt = self.items[busy]
        d.o_valid.value, d.rd_take.value = 0, 0
        d.o_soon.value = int(self.nxt is not None and self.nxt[0] != "read")
        if self.now is not None:
            if self.now[0] == "read":
                d.rd_take.value, d.rd_query.value = 1, self.now[1]
            else:
                _, kind, first, p, e, up = self.now
                d.o_valid.value, d.o_op.value, d.o_first.value = 1, OPS[kind], first
                d.o_p.value, d.o_e.value, d.o_up.value = p, e, up

    def sample(self, env):
        d = env.dut
        if self.now is None:
            return
        if self.now[0] == "read":
            row = int(d.r_row.value)
            self.rows.append(([signed((row >> (ACC_W * l)) & ((1 << ACC_W) - 1), ACC_W)
                               for l in range(VL)], signed(int(d.r_den.value), ACC_W)))
        self.k += 1


def _frame(rng, n_ent, signmag, ext=False):
    """The entries as vacc_sums steps, and the operations spa_vseq would issue for them."""
    steps, toks = [], []
    for i in range(n_ent):
        up = np.zeros(G, dtype=np.int64) if i == 0 else rng.integers(0, 64, G) * (rng.random(G) < 0.5)
        raw = int(i % 3 == 0)
        np_ = 4 if raw else int(rng.integers(1, 5))
        mode = MODE_RAW if raw else (MODE_SIGNMAG if signmag else MODE_TWOS)
        n = int(rng.integers(1, 17))
        codes = rng.integers(0, 256, (n, D))
        if ext:
            codes[:] = 0x81 if raw else 0xFF
        sv = np.full(n, 65535) if ext else rng.integers(1, 65536, n)
        e = np.full((G, n), 65536) if ext else rng.integers(0, 65537, (G, n))
        steps.append((up, e, sv, deq_lane(codes, 2 * np_, mode)))
        for t in range(n):
            toks.append((codes[t], 2 * np_, mode, int(sv[t]), e[:, t],
                         up if t == 0 else np.zeros(G, dtype=np.int64), t == 0 and bool(up.any())))
    return steps, toks


def _items(toks, g):
    """Per operation of vacc_ops: its products (vmul_products of the token's chunk), the
    token's weights and shift, as spa_vmul hands them on."""
    owner = iter([t for t in toks for _ in range(R * (
        1 + max(1, int(np.minimum(t[5], 63).max())) if t[6] else 1))])
    items = []
    for op in vacc_ops([t[6] for t in toks], g, [t[5] for t in toks]):
        if op[0] == "read":
            items.append(op)
        elif op[0] == "clear":
            items.append(("op", "clear", int(op[1] == 0), 0, 0, 0))
        else:
            kind, c = op[0], op[1]
            code, bits, mode, sv, e, up, _ = next(owner)
            p = vmul_products(code[c * VL:(c + 1) * VL], bits, mode, sv, e).reshape(-1)
            shift = _pack(op[2], 6) if kind == "shift" else 0  # the pass's one-bit shifts
            items.append(("op", kind, int(c == 0), _pack(p, P2_W), _pack(e, EW), shift))
    return items


@cocotb.test()
async def rows_match_golden(dut):
    idle = {k: 0 for k in ("o_valid", "o_soon", "o_op", "o_first", "o_p", "o_e", "o_up", "rd_take",
                         "rd_query")}
    await start(dut, idle)
    rng = np.random.default_rng(20)
    plan = [(3, 0, G, False), (2, 1, 1, True), (4, 1, max(1, G - 1), False), (1, 0, G, True)]
    for k, (n_ent, signmag, g, ext) in enumerate(plan):
        steps, toks = _frame(rng, n_ent, signmag, ext)
        f = Feed(_items(toks, g), k)
        env = OperatorUnitEnv(dut, k, hooks=[f])
        f.armed = True
        await env.run(20_000, until=lambda e, f=f: f.k == len(f.items))
        acc, den = vacc_sums(steps)
        rows = iter(f.rows)
        for q in range(g):
            for c in range(R):
                row, d = next(rows)
                assert row == acc[q, c * VL:(c + 1) * VL].tolist(), (k, q, c)
                assert d == int(den[q]), (k, q, c)
    # after the last clear: every row and den read back as zero
    f = Feed([("read", q) for q in range(G) for _ in range(R)], 99)
    env = OperatorUnitEnv(dut, 99, hooks=[f])
    f.armed = True
    await env.run(1000, until=lambda e, f=f: f.k == len(f.items))
    assert all(r == ([0] * VL, 0) for r in f.rows)
