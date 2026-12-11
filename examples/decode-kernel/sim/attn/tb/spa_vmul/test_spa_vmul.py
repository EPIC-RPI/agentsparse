"""cocotb test of hw/rtl/spa_vmul.sv: every lane's e_g sv v' (v' from model/op_spa.py::
deq_lane) three cycles after its operation, one operation per cycle, the tags beside it,
for every mode and width and the extremes (weights 2^16, scales 65535, values +-127);
o_soon one cycle ahead of o_valid, every cycle."""

import cocotb
import numpy as np
from config import PARAMS

from agentsparse.harness.operator.tb.common import OperatorUnitEnv, signed, start
from op_spa import MODE_RAW, MODE_SIGNMAG, MODE_TWOS, vmul_products

G, VL, EW = PARAMS["G_MAX"], PARAMS["VLANES"], PARAMS["EXP_W"] + 1
P2 = 16 + 8 + EW + 2


class Ops:
    def __init__(self, ops):
        self.ops, self.out, self.n, self.soon = list(ops), [], 0, 0

    def drive(self, env):
        d = env.dut
        d.in_valid.value = int(bool(self.ops))
        if self.ops:
            o = self.ops[0]
            d.in_op.value, d.in_first.value = o["op"], o["first"]
            d.in_code.value = sum(int(c) << (8 * i) for i, c in enumerate(o["code"]))
            d.in_raw.value, d.in_np.value, d.in_sv.value = o["raw"], o["np"], o["sv"]
            d.in_e.value = sum(int(v) << (EW * i) for i, v in enumerate(o["e"]))
            d.in_up.value = sum(int(v) << (6 * i) for i, v in enumerate(o["up"]))
            d.signmag.value = o["sm"]

    def sample(self, env):
        d = env.dut
        if self.ops:
            self.ops.pop(0)
        assert int(d.o_valid.value) == self.soon  # o_soon of the last cycle announced it
        self.soon = int(d.o_soon.value)
        if int(d.o_valid.value):
            p = int(d.o_p.value)
            self.out.append((int(d.o_op.value), int(d.o_first.value),
                             [signed((p >> (P2 * i)) & ((1 << P2) - 1), P2) for i in range(G * VL)],
                             int(d.o_e.value), int(d.o_up.value)))


@cocotb.test()
async def products_match_golden(dut):
    await start(dut, {k: 0 for k in ("in_valid", "in_op", "in_first", "in_code", "in_raw",
                                     "in_np", "in_sv", "in_e", "in_up", "signmag")})
    rng = np.random.default_rng(17)
    ops = []
    for i in range(40):
        raw, sm, np_ = int(i % 5 == 0), i % 2, 1 + i % 4
        code = rng.integers(0, 256, VL) if i % 7 else np.full(VL, 0xFF if not raw else 0x81)
        ops.append({"op": i % 3, "first": i % 2, "code": code, "raw": raw, "np": np_, "sm": sm,
                    "sv": 65535 if i % 7 == 0 else int(rng.integers(1, 65536)),
                    "e": rng.integers(0, 65537, G) if i % 7 else np.full(G, 65536),
                    "up": rng.integers(0, 64, G)})
    want = list(ops)
    h = Ops(ops)
    env = OperatorUnitEnv(dut, 0, hooks=[h])
    await env.run(60)
    assert len(h.out) == len(want)
    for o, w in zip(h.out, want, strict=True):
        mode = MODE_RAW if w["raw"] else (MODE_SIGNMAG if w["sm"] else MODE_TWOS)
        exp = vmul_products(w["code"], 8 if w["raw"] else 2 * w["np"], mode, w["sv"],
                            w["e"]).reshape(-1).tolist()
        assert o[2] == exp and (o[0], o[1]) == (w["op"], w["first"])
