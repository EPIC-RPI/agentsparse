"""The test cases of the element tasks: command lists and input streams, with the golden
outputs from ``dk_elem``. ``gen_vectors.py`` writes them for the C testbench and the stall
harness; ``test_dk_elem.py`` checks them against the kernel's own results.

Each case is one call of a task (commands until END). Families, per task:

- the contract's worked examples (kernel contract 1.3 (a), P9, 6.1);
- seeded random vectors at the kernel's lengths (l1b, toy-D, toy-B);
- edge values: exact halves at the quantiser, products that underflow (flushed, signed
  zeros, the products just below 2^-126 that round up to it), non-finite inputs
  (status 3), refused commands (status 7), a framing error (status 8);
- the emulator's own tensors captured from its forward pass at toy-B and toy-D
  (``kernel_caps``), where the point's parameters fit them.

``own_case`` holds the vectors of the own float functions, tested one by one in C.
"""

from __future__ import annotations

from dataclasses import dataclass

import dk_elem as D
import dkv_fp as F
import dkv_had as H
import numpy as np

f32 = np.float32
SEED = 20261127


@dataclass
class Case:
    task: str
    cmds: list[int]
    inputs: dict[str, list[int]]
    run: D.Run
    n: int  # elements of the largest vector (cycles_per_elem of the cosim record)


def make(task: str, cmds: list[int], inputs: dict[str, list[int]], p: dict, n: int,
         drained: dict[str, list[int]] | None = None) -> Case:
    """A case; ``drained`` holds the frames the producers send for refused commands (read
    and dropped by the task, kernel contract 3.9), appended after the case's own words."""
    ports = [s for s, d in D.PORTS[task] if d == "in" and s != "cmd"]
    full = {s: list(inputs.get(s, [])) + list((drained or {}).get(s, [])) for s in ports}
    for s, words in full.items():  # no float input is subnormal (kernel contract 6.1, R1b)
        lanes = p["W_E"] if s not in D.WIDTHS else (1 if s == "xs" else 0)
        for w in words:
            for lane in range(lanes):
                u = (w >> (32 * lane)) & 0xFFFFFFFF
                if (u >> 23) & 0xFF == 0 and u & 0x7FFFFF:
                    raise ValueError(f"{task} {s}: subnormal input 0x{u:08x}")
    return Case(task, cmds, full, D.TASKS[task](cmds, full, p), n)


def u32(x) -> int:
    return int(D.bits(f32(x)))


def end() -> int:
    return D.cmd_word(D.OP_END, phase=D.PH_END)


def frame(n: int, w_e: int) -> list[int]:
    """A producer's frame of ``n`` elements (0, 1, 2, ...): what it sends for a command the
    task then refuses."""
    return D.vec_words(np.arange(n, dtype=f32), w_e)


def early(words: list[int], k: int, last_bit: int) -> list[int]:
    """The first ``k`` words of a frame with ``last`` on the k-th: a frame that ends early."""
    m = 1 << last_bit
    out = [w & ~m for w in words[:k]]
    out[-1] |= m
    return out


def late(words: list[int], extra: list[int], last_bit: int) -> list[int]:
    """A frame whose ``last`` comes ``len(extra)`` words late (``extra`` ends with it)."""
    m = 1 << last_bit
    return [w & ~m for w in words] + list(extra)


def produced(task: str, cmds: list[int], inputs: dict[str, list[int]], p: dict,
             stream: str) -> list[int]:
    """What the golden of a producer task writes on ``stream`` for ``cmds``: the frames a
    consumer's case is fed in a chain (the reviewer's R1 chains)."""
    ports = [s for s, d in D.PORTS[task] if d == "in" and s != "cmd"]
    full = {s: list(inputs.get(s, [])) for s in ports}
    return D.TASKS[task](cmds, full, p).outputs[stream]


# .. inputs that reach the edge cases ........................................................


def class_b_partner(v: int, rng, tries: int = 64) -> int | None:
    """Bits of a binary32 g with the exact product v * g in [2^-126 (1 - 2^-24),
    2^-126 (1 - 2^-25)): IEEE rounding on the subnormal grid gives 2^-126 (kept by the
    emulator), the tool's multiplier flushes it (the study's design log, R4). None if not found."""
    from fractions import Fraction as Fr

    ev, mv = (v >> 23) & 0xFF, (1 << 23) | (v & 0x7FFFFF)
    if ev in (0, 255):
        return None
    for _ in range(tries):
        delta = Fr(int(rng.integers(1, 1 << 20)), 1 << 44) + Fr(1, 1 << 25)
        for top in (47, 48):
            mg = round(Fr(1 << top) * (1 - delta) / mv)
            if not (1 << 23) <= mg < (1 << 24):
                continue
            prod = Fr(mv * mg, 1 << top)
            if not 1 - Fr(1, 1 << 24) <= prod < 1 - Fr(1, 1 << 25):
                continue
            # v * g = prod * 2^-126: g's biased exponent from v's
            eg = 174 - top - ev  # v * g = mv mg 2^(ev + eg - 300) = prod 2^-126
            if not 1 <= eg <= 254:
                continue
            g = (eg << 23) | (mg & 0x7FFFFF)
            gv = Fr(mg, 1 << 23) * Fr(2) ** (eg - 127)
            vv = Fr(mv, 1 << 23) * Fr(2) ** (ev - 127)
            if vv * gv == prod * Fr(2) ** -126:
                return g | (v & 0x80000000)
    return None


def tiny_vector(rng, n: int) -> np.ndarray:
    """Elements whose squares and products underflow: flushed, with signed zeros."""
    x = (rng.standard_normal(n) * 2.0 ** -70).astype(f32)
    x[::7] = -0.0
    x[1::11] = 0.0
    return x


# .. own functions ............................................................................


def _rand_normal(rng, n, lo=-126, hi=127, sign=True) -> np.ndarray:
    e = rng.integers(lo, hi + 1, size=n)
    m = rng.uniform(1, 2, size=n)
    v = np.ldexp(m, e).astype(np.float64)
    if sign:
        v *= rng.choice([-1.0, 1.0], size=n)
    return v.astype(f32)


def own_case(p: dict) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    """Arrays ``<fn>_a, <fn>_b, <fn>_ref, <fn>_bad`` (uint32) per own function."""
    rng = np.random.default_rng(SEED)
    arrays: dict[str, np.ndarray] = {}
    meta: dict[str, int] = {"task": 0}

    def put(name, a, b, fn):
        a = np.asarray(a, dtype=np.uint32)
        b = np.asarray(b, dtype=np.uint32)
        out = [fn(int(x), int(y)) for x, y in zip(a, b)]
        arrays[f"{name}_a"], arrays[f"{name}_b"] = a, b
        arrays[f"{name}_ref"] = np.array([o[0] & 0xFFFFFFFF for o in out], dtype=np.uint32)
        arrays[f"{name}_bad"] = np.array([int(o[1]) for o in out], dtype=np.uint32)
        meta[f"{name}_n"] = len(a)

    # multiply: random over the range, near the underflow boundary, ties, signed zeros
    a = list(D.bits(_rand_normal(rng, 600, -70, 70)))
    b = list(D.bits(_rand_normal(rng, 600, -70, 70)))
    while len(a) < 720:
        v = u32(rng.uniform(1, 2) * 2.0 ** int(rng.integers(-60, 60)))
        g = class_b_partner(v, rng)
        if g is not None:
            a.append(v | int(rng.choice([0, 0x80000000])))
            b.append(g)
    for _ in range(200):  # around 2^-126 from both sides
        x = f32(rng.uniform(1, 2) * 2.0 ** int(rng.integers(-80, -46)))
        y = f32(2.0 ** -126 / float(x) * rng.uniform(0.999, 1.001))
        a.append(u32(x))
        b.append(u32(y))
    special = [(0x3F7FFFFF, 0x00800000), (0x3F7FFFFF, 0x80800000), (0x3F7FFFFE, 0x00800000),
               (u32(-20.0), 0), (0, u32(-1.0)), (0x80000000, 0x80000000), (0x7F7FFFFF, u32(2)),
               (0x7F7FFFFF, 0x3F800001), (0x7F7FFFFF, 0x3F7FFFFF), (0, 0x7F800000),
               (0x7FC00000, u32(1.0)), (0xFF800000, u32(2.0)), (u32(2.0**-70), u32(2.0**-70))]
    a += [s[0] for s in special]
    b += [s[1] for s in special]
    put("fmul", a, b, D.fmul)
    put("fmulz", a, b, D.fmul)
    a = list(D.bits(_rand_normal(rng, 600, -40, 40)))
    b = [u32(float(D.floats(np.uint32(x))) * -rng.uniform(0.5, 2)) for x in a]
    for _ in range(600):  # independent operands: every exponent gap, both signs
        a.append(u32(rng.uniform(1, 2) * 2.0 ** int(rng.integers(-126, 128))
                     * rng.choice([-1, 1])))
        gap = int(rng.integers(-30, 31))
        eb = min(127, max(-126, int(np.frexp(D.floats(np.uint32(a[-1])))[1]) - 1 + gap))
        b.append(u32(rng.uniform(1, 2) * 2.0 ** eb * rng.choice([-1, 1])))
    for _ in range(300):  # ties: b exactly half an ulp of a (and odd multiples of it)
        x = f32(rng.uniform(1, 2) * 2.0 ** int(rng.integers(-100, 100)))
        ulp = float(np.spacing(x))
        a.append(u32(x))
        b.append(u32(f32(ulp * (int(rng.integers(0, 4)) + 0.5) * rng.choice([-1, 1]))))
    spec = [(0x00C00000, 0x80800000), (0x00800001, 0x80800000), (0, 0x80000000),
            (0x80000000, 0x80000000), (u32(3e38), u32(3e38)), (0x7F800000, 0xFF800000),
            (0x7F7FFFFF, 0x73800000), (0x7F7FFFFF, 0x73000000), (0x00800000, 0x80800000),
            (0x3F800000, 0xBF7FFFFF), (0x00800000, 0x00800000), (0x7FC00000, 0)]
    a += [s[0] for s in spec]
    b += [s[1] for s in spec]
    put("fadd", a, b, D.fadd)
    put("fsub", a, b, D.fsub)
    # recip, rsqrt
    x = list(D.bits(_rand_normal(rng, 800, -126, 127)))
    x += [u32(2.0**k) for k in range(-126, 128, 7)] + [0x7E800000, 0x7F000000, 0x7F7FFFFF,
                                                       0x00800000, 0, 0x80000000, 0x7F800000]

    def recip(v, _):
        try:
            return int(D.bits(F.recip(D.floats(np.uint32(v))))), False
        except F.NonFinite:
            return 0, True

    put("recip", x, [0] * len(x), recip)
    x = list(D.bits(_rand_normal(rng, 800, -126, 127, sign=False)))
    x += [u32(4.0**k) for k in range(-63, 64, 5)] + [0x00800000, 0x7F7FFFFF, 0x3727C5AC,
                                                     0, 0x80800000, 0x7F800000]

    def rsqrt(v, _):
        try:
            return int(D.bits(F.rsqrt(D.floats(np.uint32(v))))), False
        except F.NonFinite:
            return 0, True

    put("rsqrt", x, [0] * len(x), rsqrt)
    # ldexp of row_scale: s positive (or zero), e in the int8 range
    s = list(D.bits(_rand_normal(rng, 600, -126, 127, sign=False)))
    e = [int(v) & 0xFF for v in rng.integers(-128, 128, size=600)]
    for f in (0, -1, 1, 254, 255):  # result field f with an all-ones significand, and others
        for frac in (0x7FFFFF, 0x7FFFFE, 0):
            eb = int(rng.integers(1, 255))
            s.append(eb << 23 | frac)
            e.append((eb - f) & 0xFF if -128 <= eb - f <= 127 else 0)
    s += [0, 0x7F800000]
    e += [5, 0]
    put("ldexp", s, e, lambda a_, b_: D.ldexp_ftz(a_, (b_ ^ 0x80) - 0x80))
    # sigmoid, its index split, the key
    xs = list(D.bits(rng.uniform(-20, 20, 1500).astype(f32)))
    xs += [u32(v) for v in (-16.0, 16.0, 0.0, -0.0, np.nextafter(f32(16), f32(0)),
                            np.nextafter(f32(-16), f32(-17)), 1e-30, -1e-30, 15.99999)]
    xs += [u32(-16 + i / 32) for i in range(0, 1025, 3)] + [0x7F800000, 0xFF800000, 0x7FC00000]

    def sig(v, _):
        try:
            return int(D.bits(F.sigmoid(D.floats(np.array([v], np.uint32)))[0])), False
        except F.NonFinite:
            return 0, True

    put("sig", xs, [0] * len(xs), sig)
    inside = [v for v in xs if -16 <= float(D.floats(np.uint32(v))) < 16]
    us = [u32(F.ftz((D.floats(np.uint32(v)) + f32(16)) * f32(32))) for v in inside]
    ref = [D.sig_index(float(D.floats(np.uint32(v)))) for v in inside]
    arrays["split_a"] = np.array(us + us, dtype=np.uint32)
    arrays["split_b"] = np.array([0] * len(us) + [1] * len(us), dtype=np.uint32)
    arrays["split_ref"] = np.array([i for i, _ in ref] + [u32(t) for _, t in ref], np.uint32)
    arrays["split_bad"] = np.zeros(2 * len(us), dtype=np.uint32)
    meta["split_n"] = 2 * len(us)
    keys = list(rng.integers(0, 2**32, size=400, dtype=np.uint64).astype(np.uint32))
    keys += [0, 0x80000000, 0x7F800000, 0xFF800000]
    put("key", keys, [0] * len(keys), lambda v, _: (D.f32_key(v), False))
    # int48 to f32 and round half to even
    ints = [int(v) >> int(rng.integers(0, 40)) for v in rng.integers(-(2**47), 2**47, 600)]
    ints += [0, 1, -1, 2**24 + 1, 2**24 + 3, -(2**24 + 1), 2**47 - 1, -(2**47), 3210000]
    for _ in range(100):  # exact ties
        k = int(rng.integers(1, 23))
        ints.append(int(((int(rng.integers(2**23, 2**24)) << k) | (1 << (k - 1))) >> 1)
                    * int(rng.choice([1, -1])))
    put("i2f", [v & 0xFFFFFFFF for v in ints], [(v >> 32) & 0xFFFFFFFF for v in ints],
        lambda lo, hi: (int(D.bits(F.i2f(np.int64(_s64(lo, hi))))), False))
    vals = list(rng.uniform(-1000, 1000, 600).astype(f32))
    vals += [f32(k + 0.5) for k in range(-300, 300, 7)] + [f32(0.5), f32(-0.5), f32(1.5),
                                                           f32(-2.5), f32(0), f32(-0.0), f32(1e-20)]
    put("rne", [u32(v) for v in vals], [0] * len(vals),
        lambda v, _: (int(F.rne(D.floats(np.uint32(v)))) & 0xFFFFFFFF, False))
    return arrays, meta


def _s64(lo: int, hi: int) -> int:
    v = (hi << 32) | lo
    return v - (1 << 64) if v >> 63 else v


# .. d_norm ..................................................................................


def norm_cmd(n: int, *, opcode: int = 1, layer: int = 0, step: int = 0, row: int = 0) -> int:
    return D.cmd_word(opcode, phase=1, layer=layer, step=step, arg0=row, arg1=n)


def norm_cases(p: dict, caps: dict) -> dict[str, Case]:
    rng = np.random.default_rng(SEED + 3)
    w_e = p["W_E"]
    out: dict[str, Case] = {}

    def one(name, vecs, extra_cmds=(), n_max=None, drained=None):
        cmds, h, g = [], [], []
        for k, (x, gain) in enumerate(vecs):
            cmds.append(norm_cmd(len(x), step=k))
            h += D.vec_words(x, w_e)
            g += D.vec_words(gain, w_e)
        cmds += list(extra_cmds) + [end()]
        out[name] = make("d_norm", cmds, {"h": h, "gain": g}, p,
                         n_max or max(len(x) for x, _ in vecs), drained)

    # contract 6.1 (revised R1b): D = 16, x[0] = 1, x[4] = x[12] = 2^-12: S = 1.0 exactly
    x = np.zeros(16, f32)
    x[0], x[4], x[12] = 1, 2.0**-12, 2.0**-12
    one("norm_order", [(x, np.ones(16, f32)), (x * f32(3), rng.uniform(0.5, 2, 16).astype(f32))])
    big = [n for n in (2048, 512, 64) if n <= p["D_MAX"]]
    one("norm_seed", [(rng.standard_normal(n).astype(f32) * f32(rng.uniform(0.1, 30)),
                       rng.uniform(0.2, 2.5, n).astype(f32)) for n in big + [16]],
        extra_cmds=[norm_cmd(48), norm_cmd(4096 if p["D_MAX"] < 4096 else 2 * p["D_MAX"]),
                    norm_cmd(64, opcode=2), norm_cmd(0)],
        drained={"h": frame(48, w_e) + frame(64, w_e) + frame(32, w_e),
                 "gain": frame(48, w_e) + frame(64, w_e) + frame(32, w_e)})
    n = min(512, p["D_MAX"])
    xb = rng.standard_normal(n).astype(f32)
    gb = rng.uniform(0.5, 2, n).astype(f32)
    eps = D.floats(np.uint32(p["RMS_EPS_BITS"]))
    r = F.rsqrt(F.ftz(F.ftz(D.E.sum_sq(xb) * f32(1.0 / n)) + eps))
    v = D.bits(F.ftz(xb * f32(r)))
    for k in range(n):  # gains that put (x * r) * g just below 2^-126 (rounds up to it)
        g = class_b_partner(int(v[k]), rng)
        if g is not None:
            gb[k] = D.floats(np.uint32(g))
    xt = tiny_vector(rng, n)
    xt[:4] = [3.0, -2.0, 1.0, 0.5]  # the norm is set by these, the rest underflow
    one("norm_underflow", [(xb, gb), (xt, rng.uniform(0.5, 2, n).astype(f32))])
    xs = np.array([1.0, -2.0] * (n // 2), dtype=f32)
    xinf = xs.copy()
    xinf[5] = np.inf
    xbig = xs * f32(3e19)  # squares overflow
    one("norm_nonfinite", [(xinf, np.ones(n, f32)), (xbig, np.ones(n, f32)),
                           (xs, np.ones(n, f32))])
    # framing errors (status 8), each frame ended at its own last: h early, gain early
    # (nq: the words before it, then a stub), gain late, h late; then a clean command
    lb, nw = 32 * w_e, D.nwords(64, w_e)
    hx = D.vec_words(np.arange(1, 65, dtype=f32), w_e)
    gx = D.vec_words(rng.uniform(0.5, 2, 64).astype(f32), w_e)
    xtra = frame(2 * w_e, w_e)
    h = early(hx, max(1, nw // 2), lb) + hx + hx + late(hx, xtra, lb) + hx
    g = gx + early(gx, max(1, nw - 1), lb) + late(gx, xtra, lb) + gx + gx
    out["norm_frame"] = make("d_norm", [norm_cmd(64)] * 5 + [end()], {"h": h, "gain": g}, p,
                             64)
    # R1's chain: d_state answers a refused EMIT with a stub h; NORM (accepted, and refused)
    # reads it as a short frame and passes a stub on; the stub nq is then a short frame
    # for d_quant (quant_chain)
    hs = produced("d_state", [D.cmd_word(2, arg1=17), end()], {}, p, "h")
    out["norm_chain"] = make("d_norm", [norm_cmd(64), norm_cmd(48), end()],
                             {"h": hs + hs, "gain": gx + frame(48, w_e)}, p, 64)
    for cfg, d in caps.items():
        vecs = [(a[0], a[1]) for nm, a, _ in d["calls"] if nm == "rmsnorm"
                and len(a[0]) <= p["D_MAX"]]
        if vecs:
            one(f"norm_{cfg}", vecs)
    return out




# .. d_quant .................................................................................

QUANT_SITE = {"attn_in_quant": 0, "o_in_quant": 1, "mlp_in_quant": 2, "down_in_quant": 3,
              "head_in_quant": 4}


def quant_cmd(site: int, n: int, *, a4: bool = False, probe: bool = False, opcode: int = 1,
              step: int = 0) -> int:
    flags = (D.FLAG_A4 if a4 else 0) | (D.FLAG_PROBE if probe else 0)
    return D.cmd_word(opcode, phase=1, flags=flags, step=step, arg0=site, arg1=n)


def quant_cases(p: dict, caps: dict) -> dict[str, Case]:
    rng = np.random.default_rng(SEED + 4)
    w_e = p["W_E"]
    out: dict[str, Case] = {}

    def one(name, jobs, extra=(), drained=None):
        cmds, ins = [], {"nq": [], "aq": [], "mh": []}
        for k, (site, x, a4, probe) in enumerate(jobs):
            cmds.append(quant_cmd(site, len(x), a4=a4, probe=probe, step=k))
            ins[D.SITE_STREAM[site]] += D.vec_words(x, w_e)
        cmds += list(extra) + [end()]
        out[name] = make("d_quant", cmds, ins, p, max(len(j[1]) for j in jobs), drained)

    # contract 1.3 (a): x = [-1, 0.5, 3, 0] (4-bit): codes [0, 6, 15, 4], z = 4; zero padded
    x = np.zeros(64, f32)
    x[:4] = [-1.0, 0.5, 3.0, 0.0]
    one("quant_example", [(0, x, True, True), (0, x, False, True)])
    # exact halves: rg = 255 (15 at 4 bits) gives inv = 1, so x * inv = x exactly; an odd
    # z (127, 7) makes rne(v) + z differ from rne(v + z), an even one (128) checks ties
    halves = []
    for lo, hi, a4 in ((-127.0, 128.0, False), (-127.5, 127.5, False), (-7.0, 8.0, True),
                       (-7.5, 7.5, True)):
        v = (np.arange(64) % 16 - 8).astype(np.float64) + 0.5
        v = np.clip(v * (hi - lo) / 16, lo, hi).astype(f32)
        v = np.round(v * 2) / 2
        v[0], v[1] = lo, hi
        halves.append((int(rng.integers(0, 5)), v.astype(f32), a4, False))
    one("quant_halves", halves)
    lens = [n for n in (8192, 2048, 512, 64) if n <= p["N_MAX"]]
    jobs = []
    for k, n in enumerate(lens):
        site = [3, 0, 1, 4][k % 4]
        jobs.append((site, (rng.standard_normal(n) * rng.uniform(0.01, 50)).astype(f32),
                     bool(k % 2), k % 3 == 0))
    pos = rng.uniform(0.1, 5, 128).astype(f32)
    neg = -pos
    zer = np.zeros(128, f32)
    zer[::3] = -0.0
    jobs += [(2, pos, False, True), (2, neg, True, False), (4, zer, False, True)]
    one("quant_seed", jobs, extra=[quant_cmd(5, 64), quant_cmd(0, 100),
                                   quant_cmd(0, p["N_MAX"] + 64), quant_cmd(0, 64, opcode=2),
                                   quant_cmd(3, 0)],
        drained={"nq": frame(100, w_e) + frame(64, w_e), "mh": frame(32, w_e)})
    # underflow and range edges: tiny ranges (recip large), a huge range (recip flushed:
    # inv = 0), products that flush, and the status 3 cases: an infinity, a NaN, a range
    # that overflows, an inv that overflows; then a clean vector
    tiny = (rng.standard_normal(64) * 2.0**-110).astype(f32)
    huge = (rng.uniform(-1, 1, 64) * 3e38).astype(f32)
    huge[0], huge[1] = -1e38, 1e38
    small = F.ftz((rng.standard_normal(64) * 1e-37).astype(f32))
    xinf = rng.standard_normal(64).astype(f32)
    xinf[7] = np.inf
    xnan = rng.standard_normal(64).astype(f32)
    xnan[9] = np.nan
    xov = np.zeros(64, f32)
    xov[0], xov[1] = -3e38, 3e38
    under = rng.standard_normal(64).astype(f32)
    under[:8] = F.ftz((rng.standard_normal(8) * 2.0**-120).astype(f32))
    # elements whose x * inv lies just below 2^-126 (R4): a wide range makes inv small
    r4 = rng.uniform(-400, 400, 64).astype(f32)
    for top in np.linspace(500, 600, 200).astype(f32):  # a range whose inv has partners
        r4[0], r4[1] = -500.0, top
        inv = D.E.act_quant(r4, 8)[3]
        if class_b_partner(int(D.bits(inv)), rng) is not None:
            break
    for k in range(2, 64):
        b = class_b_partner(int(D.bits(inv)), rng)
        if b is not None:
            r4[k] = D.floats(np.uint32(b)) * f32(1 if k % 2 else -1)
    one("quant_edge", [(0, r4, False, True), (0, tiny, False, False), (1, huge * f32(0.5), False, True),
                       (3, small, False, False), (0, xinf, False, False),
                       (0, xnan, True, False), (2, xov, False, False),
                       (4, under, False, True), (0, rng.standard_normal(64).astype(f32),
                                                 False, False)])
    # the scale s = rg * f32(1/(2^b - 1)) next to 2^-126 (a review): no 24-bit
    # significand times f32(1/255)'s (or f32(1/15)'s) lands in the multiply's class
    # (the study's design log), so these are the nearest products on both sides of it, at b = 8 and 4
    near = []
    for c, a4 in ((0x3B808081, False), (0x3D888889, True)):
        mv = (c & 0x7FFFFF) | 0x800000
        mg = ((1 << 47) - (1 << 22) - 1) // mv  # below the class; mg + 1 is above it
        for g in (mg, mg + 1, mg - 1):
            x = np.zeros(64, f32)
            x[1] = D.floats(np.uint32((8 + (119 - ((c >> 23) & 0xFF))) << 23 | (g & 0x7FFFFF)))
            near.append((0, x, a4, True))
    one("quant_scale_edge", near)
    # framing errors (status 8, the stubs): last early, last late; then clean commands
    lb, nw = 32 * w_e, D.nwords(64, w_e)
    vx = D.vec_words(np.arange(-20, 44, dtype=f32), w_e)
    cmds = [quant_cmd(0, 64, probe=True), quant_cmd(1, 64), quant_cmd(0, 64, probe=True),
            quant_cmd(1, 64), end()]
    out["quant_frame"] = make("d_quant", cmds,
                              {"nq": early(vx, max(1, nw - 1), lb) + vx,
                               "aq": late(vx, frame(w_e, w_e), lb) + vx}, p, 64)
    # R1's chains: the stub nq of d_norm's refused or misframed NORM (a one-word frame) is
    # short here (8, stubs on xq, xs and pr_tap), and a QUANT with a site above 4 names no
    # input but writes the stubs (7): what a refused QUANT hands lin4 and d_rscale
    ns = produced("d_norm", [norm_cmd(48), end()], {"h": frame(48, w_e),
                                                     "gain": frame(48, w_e)}, p, "nq")
    out["quant_chain"] = make("d_quant", [quant_cmd(0, 2048 if p["N_MAX"] >= 2048 else 64,
                                                    probe=True),
                                          quant_cmd(7, 64, probe=True), quant_cmd(2, 64), end()],
                              {"nq": ns + vx}, p, 64)
    for cfg, d in caps.items():
        jobs = [(QUANT_SITE[nm], a[0], False, True) for nm, a, _ in d["calls"]
                if nm in QUANT_SITE and len(a[0]) <= p["N_MAX"]]
        if jobs:
            one(f"quant_{cfg}", jobs)
    return out


# .. d_swiglu ................................................................................


def interleave(g, u) -> np.ndarray:
    gu = np.empty(2 * len(g), f32)
    gu[0::2], gu[1::2] = g, u
    return gu


def swiglu_cases(p: dict, caps: dict) -> dict[str, Case]:
    rng = np.random.default_rng(SEED + 15)
    w_e = p["W_E"]
    out: dict[str, Case] = {}

    def one(name, pairs, extra=(), drained=None):
        cmds, words = [], []
        for k, (g, u) in enumerate(pairs):
            cmds.append(D.cmd_word(1, phase=3, step=k, arg1=len(g)))
            words += D.vec_words(interleave(g, u), w_e)
        cmds += list(extra) + [end()]
        out[name] = make("d_swiglu", cmds, {"y_gu": words}, p, max(len(g) for g, _ in pairs),
                         drained)

    g = np.zeros(64, f32)
    u = np.zeros(64, f32)
    g[:6] = [-20, -1.5, 0, 0.7, 3.25, 16]  # P9 (g): signed zeros at -20 and 0
    u[:6] = [1, 2, -1, 0.5, -0.25, 3]
    one("swiglu_example", [(g, u)])
    pairs = []
    for n in (8192, 1024, 128):
        gg = (rng.standard_normal(n) * 4).astype(f32)
        gg[:64] = np.linspace(-17, 17, 64).astype(f32)
        pairs.append((gg, rng.standard_normal(n).astype(f32)))
    br = np.array([-16 + i / 32 for i in range(0, 1025, 16)][:64], dtype=f32)
    br[-4:] = [np.nextafter(f32(16), f32(0)), f32(16), np.nextafter(f32(-16), f32(-17)),
               f32(-16)]
    pairs.append((br, rng.standard_normal(64).astype(f32)))
    one("swiglu_seed", pairs, extra=[D.cmd_word(1, arg1=100), D.cmd_word(2, arg1=64)],
        drained={"y_gu": frame(200, w_e)})
    # underflow: tiny up values (products flush, signed zeros) and up values that put
    # a * u just below 2^-126 (IEEE rounds up to it; R4); then status 3: a NaN gate, an
    # infinite gate, an overflowing product; then a clean pair
    gt = (rng.standard_normal(256) * 3).astype(f32)
    a = D.bits(F.ftz(gt * F.sigmoid(gt)))
    ut = F.ftz((rng.standard_normal(256) * 2.0**-120).astype(f32))
    for k in range(0, 256, 2):
        b = class_b_partner(int(a[k]), rng)
        if b is not None:
            ut[k] = D.floats(np.uint32(b))
    gn = rng.standard_normal(64).astype(f32)
    gn[3] = np.nan
    gi = rng.standard_normal(64).astype(f32)
    gi[5] = -np.inf
    go = np.full(64, 1e30, f32)
    one("swiglu_edge", [(gt, ut), (gn, np.ones(64, f32)), (gi, np.ones(64, f32)),
                        (go, np.full(64, 1e10, f32)), (rng.standard_normal(64).astype(f32),
                                                       rng.standard_normal(64).astype(f32))])
    # framing errors (8): last early on an odd and on an even word (mq: the words of the
    # pairs before it, then a stub), last late; then a clean command; and a stub received
    lb = 32 * w_e
    vx = D.vec_words(interleave(rng.standard_normal(64).astype(f32),
                                rng.standard_normal(64).astype(f32)), w_e)
    nw = len(vx)
    out["swiglu_frame"] = make("d_swiglu", [D.cmd_word(1, arg1=64)] * 5 + [end()],
                               {"y_gu": early(vx, max(1, nw - 2), lb)
                                + early(vx, max(1, nw - 1), lb) + late(vx, frame(w_e, w_e), lb)
                                + vx + [D.stub("y_gu", w_e)]}, p, 64)
    for cfg, d in caps.items():
        pairs = [(a[0], a[1]) for nm, a, _ in d["calls"] if nm == "swiglu"]
        if pairs:
            one(f"swiglu_{cfg}", pairs)
    return out


# .. d_rope ..................................................................................


def rope_row(rng, hd: int, pos: int, theta: float = 10000.0) -> np.ndarray:
    f = theta ** (-2.0 * np.arange(hd // 2) / hd)
    return np.concatenate([np.cos(pos * f), np.sin(pos * f)]).astype(f32)


def rope_cases(p: dict, caps: dict) -> dict[str, Case]:
    rng = np.random.default_rng(SEED + 8)
    w_e, hd, gq = p["W_E"], p["HEAD_DIM"], p["G_Q"]
    grp = (gq + 2) * hd
    out: dict[str, Case] = {}

    def one(name, jobs, extra=(), drained=None):
        cmds, tab, rows = [], [], []
        for k, (row, x) in enumerate(jobs):
            cmds.append(D.cmd_word(1, phase=1, step=k, arg1=len(x)))
            tab += D.vec_words(row, w_e)
            rows += D.vec_words(x, w_e)
        cmds += list(extra) + [end()]
        out[name] = make("d_rope", cmds, {"rope_tab": tab, "y_qkv": rows}, p,
                         max(len(x) for _, x in jobs), drained)

    # P9 (a) in the first query head: pairs (0, H/2), (1, H/2 + 1)
    row = rope_row(rng, hd, 3)
    x = rng.standard_normal(2 * grp).astype(f32)
    h2 = hd // 2
    x[[0, 1, h2, h2 + 1]] = [1.5, -0.75, 2.0, 0.25]
    row[[0, 1]] = [0.8, 0.96]
    row[[h2, h2 + 1]] = [0.6, 0.28]
    one("rope_example", [(row, x)])
    jobs = [(rope_row(rng, hd, int(pos)), (rng.standard_normal(ng * grp) * 3).astype(f32))
            for pos, ng in ((0, 1), (1000, 8), (65535, 2))]
    one("rope_seed", jobs, extra=[D.cmd_word(1, arg1=100), D.cmd_word(2, arg1=grp)],
        drained={"rope_tab": frame(hd, w_e), "y_qkv": frame(100, w_e)})
    # underflow (tiny rows: products flush with their signs; cos values that put x * cos
    # just below 2^-126), status 3 (a NaN in a query head, an overflowing product), an
    # infinity in a value head (not rotated: no status), then a clean group
    xt = (rng.standard_normal(grp) * 2.0**-70).astype(f32)
    xt[::5] = -0.0
    rt = rope_row(rng, hd, 7)
    xb = rng.uniform(1, 2, grp).astype(f32)
    rb = rope_row(rng, hd, 9)
    for c in range(h2):
        b = class_b_partner(int(D.bits(xb[c])), rng)
        if b is not None:
            rb[c] = D.floats(np.uint32(b))
    xn = rng.standard_normal(grp).astype(f32)
    xn[hd + 3] = np.nan
    xo = rng.standard_normal(grp).astype(f32)
    xo[2] = 3e38
    ro = rope_row(rng, hd, 11)
    ro[2] = 2.0
    xv = rng.standard_normal(grp).astype(f32)
    xv[(gq + 1) * hd + 1] = np.inf
    one("rope_edge", [(rt, xt), (rb, xb), (rope_row(rng, hd, 5), xn), (ro, xo),
                      (rope_row(rng, hd, 6), xv), (rope_row(rng, hd, 2), xb)])
    # a lone product (a review): x_hi = 0, so lo' = ftz(x_lo cos) and hi' =
    # ftz(x_lo sin), here 2^-126 (1 - 2^-24) exactly, which the emulator keeps as 2^-126 and
    # the tool's multiplier flushes
    xl = rng.standard_normal(grp).astype(f32)
    rl = rope_row(rng, hd, 4)
    for hh in range(gq + 1):
        xl[hh * hd] = D.floats(np.uint32(0x00800000))
        xl[hh * hd + h2] = 0.0
    rl[0] = D.floats(np.uint32(0x3F7FFFFF))
    rl[h2] = D.floats(np.uint32(0x3F7FFFFF))
    one("rope_lone", [(rl, xl)])
    # framing errors (8): the table row late (and early when it has two words or more:
    # y_qkv read to last, a stub out), the rows early after a head (the words output so
    # far, then a stub) and in the first head, the rows late; then a clean command
    lb = 32 * w_e
    tab = D.vec_words(rope_row(rng, hd, 1), w_e)
    vx = D.vec_words(rng.standard_normal(grp).astype(f32), w_e)
    nw, hw = len(vx), len(tab)
    tabs = [late(tab, frame(w_e, w_e), lb), tab, tab, tab, tab]
    rows = [vx, early(vx, min(nw - 1, hw + 2), lb), early(vx, 1, lb),
            late(vx, frame(3 * w_e, w_e), lb), vx]
    if hw > 1:
        tabs.insert(0, early(tab, hw - 1, lb))
        rows.insert(0, vx)
    out["rope_frame"] = make("d_rope", [D.cmd_word(1, arg1=grp)] * len(rows) + [end()],
                             {"rope_tab": sum(tabs, []), "y_qkv": sum(rows, [])}, p, grp)
    for cfg, d in caps.items():
        jobs, last_y = [], None
        for nm, a, r in d["calls"]:
            if nm == "qkv_proj":
                last_y = np.asarray(r, f32)
            if nm == "rope" and a[0].shape[1:] == (gq + 1, hd):
                jobs.append((np.asarray(a[1], f32), last_y))
        if jobs:
            one(f"rope_{cfg}", jobs)
    return out


# .. d_rscale ................................................................................


def rscale_cases(p: dict, caps: dict) -> dict[str, Case]:
    rng = np.random.default_rng(SEED + 7)
    out: dict[str, Case] = {}
    w_e = p["W_E"]

    def one(name, jobs, extra=(), drained=None):
        cmds, xs, acc = [], [], []
        for k, (dest, s_x, a, e) in enumerate(jobs):
            cmds.append(D.cmd_word(1, phase=1, step=k, arg0=dest, arg1=len(a)))
            xs.append(u32(s_x) | 7 << 32 | dest << 40)
            acc += [D.acc_word(int(v), int(ev), dest, r, r == len(a) - 1)
                    for r, (v, ev) in enumerate(zip(a, e))]
        cmds += list(extra) + [end()]
        out[name] = make("d_rscale", cmds, {"xs": xs, "acc": acc}, p,
                         max(len(j[2]) for j in jobs), drained)

    # contract 1.3 (b): acc = 3,210,000, e = 20, s_x = 0.25: y = 0.765323638916015625
    one("rscale_example", [(0, 0.25, [3210000], [20]), (1, 0.25, [3210000, -640000], [20, 18])])
    jobs = []
    for dest, rows in ((0, 3072), (1, 2048), (2, 1024), (3, 4099)):
        a = (rng.integers(-(2**47), 2**47, rows) >> rng.integers(0, 40, rows)).astype(np.int64)
        e = rng.integers(-20, 60, rows)
        jobs.append((dest, f32(rng.uniform(1e-4, 1)), a, e))
    one("rscale_seed", jobs, drained={"xs": [u32(1.0), u32(1.0)],
                                      "acc": [D.acc_word(5, 0, 0, r, r == 7) for r in range(8)]
                                      + [D.acc_word(5, 0, 0, 0, True)]},
        extra=[D.cmd_word(1, arg0=4, arg1=8), D.cmd_word(1, arg1=0),
                                    D.cmd_word(2, arg1=8)])
    # s_x = 0 (signed zeros by acc's sign), factors that flush, the one that rounds up to
    # 2^-126, and the status 3 cases of contract 6.1 (no product here can fall just below
    # 2^-126: |acc| >= 1 and t is 0 or normal, so R4 does not reach this multiply)
    # (acc 1000, s_x 1, e -128: t infinite) and an overflowing product; then clean rows
    a0 = np.array([5, -5, 0, -1, 1 << 40, -(1 << 40)] * 4, dtype=np.int64)
    ones = np.zeros(24, np.int64)
    sub_s = f32(np.ldexp(f32(1.75), -100))
    allones = D.floats(np.uint32((20 << 23) | 0x7FFFFF))
    one("rscale_edge", [(0, 0.0, a0, ones), (1, sub_s, a0, ones + 40),
                        (2, allones, a0, ones + 20)]
        + [(0, 1.0, [1000], [-128]), (1, 3e38, [1 << 40], [0]),
           (0, 0.5, rng.integers(-1000, 1000, 40), rng.integers(0, 10, 40))])
    # framing errors (8): rows early past a full word and on the first word (the full words
    # before it, then a stub), rows late; then a clean command
    rows = 3 * w_e + 2
    ax = [D.acc_word(10 * r - 7, r % 5, 0, r, r == rows - 1) for r in range(rows)]
    xtra = [D.acc_word(1, 0, 0, r, r == 2) for r in range(3)]
    out["rscale_frame"] = make(
        "d_rscale", [D.cmd_word(1, arg0=k % 3, arg1=rows) for k in range(4)] + [end()],
        {"xs": [u32(0.5)] * 4, "acc": early(ax, w_e + 3, 128) + early(ax, 2, 128)
         + late(ax, xtra, 128) + ax}, p, rows)
    # R1's chain: a refused QUANT hands d_rscale a stub xs (bit 63 set) and lin4
    # (by the same rule) a stub acc frame; SCALE then answers 8 with a stub out, a refused
    # SCALE 7 with a stub, and a stub xs on good rows gives NaNs (3)
    xs_stub = produced("d_quant", [quant_cmd(7, 64), end()], {}, p, "xs")[0]
    acc_stub = (1 << 129) - 1
    good = [D.acc_word(5, 0, 1, r, r == 2) for r in range(3)]
    out["rscale_chain"] = make(
        "d_rscale", [D.cmd_word(1, arg0=0, arg1=64), D.cmd_word(1, arg0=1, arg1=0),
                     D.cmd_word(1, arg0=1, arg1=3), end()],
        {"xs": [xs_stub, xs_stub, xs_stub], "acc": [acc_stub, acc_stub] + good}, p, 64)
    dest = {"qkv_proj": 0, "o_proj": 1, "gu_proj": 2, "down_proj": 1, "lm_head": 3}
    for cfg, d in caps.items():
        jobs = [(dest[nm], a[1], a[0], a[2]) for nm, a, _ in d["calls"] if nm in dest]
        if jobs:
            one(f"rscale_{cfg}", jobs)
    return out


# .. d_state .................................................................................


def state_cases(p: dict, caps: dict) -> dict[str, Case]:
    rng = np.random.default_rng(SEED + 2)
    w_e = p["W_E"]
    out: dict[str, Case] = {}

    def one(name, ops, extra=(), drained=None):
        cmds, emb, yres = [], [], []
        for k, (op, n, x, probe) in enumerate(ops):
            cmds.append(D.cmd_word(op, phase=1, step=k, flags=D.FLAG_PROBE if probe else 0,
                                   arg1=n))
            if op == 1:
                emb += D.vec_words(x, w_e)
            elif op == 3:
                yres += D.vec_words(x, w_e)
        cmds += list(extra) + [end()]
        out[name] = make("d_state", cmds, {"emb_h": emb, "y_res": yres}, p,
                         max(o[1] for o in ops), drained)

    n = p["D_MAX"]
    r = lambda k, s=1.0: (rng.standard_normal(k) * s).astype(f32)  # noqa: E731
    one("state_seed", [(1, n, r(n), False), (2, n, None, True), (3, n, r(n, 0.1), False),
                       (2, n, None, False), (3, n, r(n, 10), False), (2, n, None, True),
                       (1, 64, r(64), False), (3, 64, r(64), False), (2, 64, None, False)],
        extra=[D.cmd_word(2, arg1=24), D.cmd_word(4, arg1=64), D.cmd_word(1, arg1=24),
               D.cmd_word(3, arg1=0)],
        drained={"emb_h": frame(24, w_e), "y_res": frame(16, w_e)})
    x = r(64)
    neg = -x
    z = np.zeros(64, f32)
    z[::2] = -0.0
    big = np.full(64, 3e38, f32)
    near = (x * f32(1 + 2.0**-20)).astype(f32)
    tiny = np.full(64, 1.5 * 2.0**-126, f32)
    one("state_edge", [(1, 64, x, False), (3, 64, neg, False), (2, 64, None, False),
                       (1, 64, z, False), (3, 64, z, False), (2, 64, None, True),
                       (1, 64, tiny, False), (3, 64, np.full(64, -2.0**-126, f32), False),
                       (2, 64, None, False), (1, 64, near, False), (3, 64, -x, False),
                       (2, 64, None, False), (1, 64, big, False), (3, 64, big, False),
                       (2, 64, None, False), (1, 64, x, False), (2, 64, None, False)])
    # framing errors (8): LOAD early, ADD late (the state then not defined), a clean LOAD,
    # ADD early, a clean LOAD and EMIT; and a refused EMIT with PROBE (two stubs)
    lb, nw = 32 * w_e, D.nwords(64, w_e)
    vx = D.vec_words(np.arange(64, dtype=f32), w_e)
    cmds = [D.cmd_word(1, arg1=64), D.cmd_word(3, arg1=64), D.cmd_word(1, arg1=64),
            D.cmd_word(3, arg1=64), D.cmd_word(1, arg1=64), D.cmd_word(2, arg1=64),
            D.cmd_word(2, arg1=8, flags=D.FLAG_PROBE), end()]
    out["state_frame"] = make("d_state", cmds,
                              {"emb_h": early(vx, max(1, nw - 1), lb) + vx + vx,
                               "y_res": late(vx, frame(w_e, w_e), lb)
                               + early(vx, 1, lb)}, p, 64)
    for cfg, d in caps.items():
        ops = []
        for nm, a, _ in d["calls"]:
            if nm == "add" and len(a[0]) <= p["D_MAX"]:
                ops += [(1, len(a[0]), a[0], False), (3, len(a[0]), a[1], False),
                        (2, len(a[0]), None, False)]
        if ops:
            one(f"state_{cfg}", ops)
    return out


# .. d_argmax ................................................................................


def argmax_cases(p: dict, caps: dict) -> dict[str, Case]:
    rng = np.random.default_rng(SEED + 16)
    w_e = p["W_E"]
    out: dict[str, Case] = {}

    def one(name, vecs, extra=(), drained=None):
        cmds, words = [], []
        for k, x in enumerate(vecs):
            cmds.append(D.cmd_word(1, phase=5, step=k, arg1=len(x)))
            words += D.vec_words(x, w_e)
        cmds += list(extra) + [end()]
        out[name] = make("d_argmax", cmds, {"y_logit": words}, p, max(len(x) for x in vecs),
                         drained)

    one("argmax_example", [np.array([-0.0, 0.0, -1.0], f32), np.array([2.5, 2.5, 1.0], f32)])
    v = [(rng.standard_normal(n) * 5).astype(f32) for n in (128256, 4099, 512, 17, 2)]
    t = rng.standard_normal(600).astype(f32)
    t[[3, 77, 300, 599]] = 9.0  # the top on several lanes: the lowest id wins
    t[[10, 11]] = 8.0          # the runner-up below it: also the tie of the top
    s = np.full(64, -3.0, f32)  # all equal
    m = rng.standard_normal(64).astype(f32)
    m[[5, 40]] = [np.inf, np.inf]
    m[6] = -np.inf
    one("argmax_seed", v + [t, s, m], extra=[D.cmd_word(1, arg1=1), D.cmd_word(2, arg1=64)],
        drained={"y_logit": frame(1, w_e)})
    nan = rng.standard_normal(64).astype(f32)
    nan[33] = np.nan
    one("argmax_edge", [nan, rng.standard_normal(64).astype(f32)])
    # framing errors (8, the stub word, token 0): last early, last late; a stub received;
    # then a clean command
    lb, nw = 32 * w_e, D.nwords(64, w_e)
    vx = D.vec_words(rng.standard_normal(64).astype(f32), w_e)
    out["argmax_frame"] = make("d_argmax", [D.cmd_word(1, arg1=64)] * 4 + [end()],
                               {"y_logit": early(vx, max(1, nw - 1), lb)
                                + late(vx, frame(w_e, w_e), lb) + [D.stub("y_logit", w_e)]
                                + vx}, p, 64)
    for cfg, d in caps.items():
        vecs = [np.asarray(a[0], f32) for nm, a, _ in d["calls"] if nm == "argmax"]
        if vecs:
            one(f"argmax_{cfg}", vecs)
    return out


# .. d_had ...................................................................................


def had_cmd(n: int, *, opcode: int = 1, layer: int = 0, step: int = 0) -> int:
    return D.cmd_word(opcode, phase=1, layer=layer, step=step, arg1=n)


def had_cases(p: dict, caps: dict) -> dict[str, Case]:
    rng = np.random.default_rng(SEED + 20)
    w_e = p["W_E"]
    nmin, nmax = 2 * w_e, p["HAD_NMAX"]
    out: dict[str, Case] = {}

    def one(name, vecs, extra=(), drained=None):
        cmds, mq = [], []
        for k, x in enumerate(vecs):
            cmds.append(had_cmd(len(x), step=k))
            mq += D.vec_words(x, w_e)
        cmds += list(extra) + [end()]
        out[name] = make("d_had", cmds, {"mq": mq}, p, max(len(x) for x in vecs), drained)

    # hand-checkable: H e_0 = all ones, H 1 = n e_0, H e_5 = the signs of row 5 (bit
    # parity of 5 & j), each times the normalisation (dk_emu.had_inv; kernel contract 6.1's
    # example is n = 8, below d_had's shortest length 2 W_E: model/test_dk_elem.py)
    e0 = np.zeros(nmin, f32)
    e0[0] = 1
    e5 = np.zeros(nmin, f32)
    e5[5] = 2
    one("had_example", [e0, np.ones(nmin, f32), e5])
    lens = [n for n in (nmax, 1024, 128, nmin) if nmin <= n <= nmax]  # l1b, toy-D, toy-B
    one("had_seed", [(rng.standard_normal(n) * rng.uniform(0.01, 30)).astype(f32)
                     for n in lens])
    # magnitudes spread over 2^-60 .. 2^60, so that rounding depends on the stage order
    # (DEFECT = 5, the reversed order, must show)
    n = min(1024, nmax)
    sp = (rng.standard_normal(n) * np.exp2(rng.integers(-60, 60, n))).astype(f32)
    one("had_order", [sp, np.roll(sp, 3)])
    # edges: signed zeros (-0 + -0 = -0, -0 - +0 = -0, x - x = +0), sums that underflow
    # (flushed), normalised outputs whose exact product falls just below 2^-126 (the own
    # multiplier keeps 2^-126: the study's design log R4) and non-finite results (status 3)
    m = nmin
    z = np.zeros(m, f32)
    z[::2] = -0.0
    tiny = np.zeros(m, f32)
    tiny[0], tiny[1] = 1.5 * 2.0**-126, 1.25 * 2.0**-126
    c = D.bits(np.float32(H.had_inv(m)))
    g = class_b_partner(int(c), rng)
    near = np.zeros(m, f32)
    near[0] = D.floats(np.uint32(g)) if g is not None else f32(1)
    big = np.full(m, 3e38, f32)
    nan = rng.standard_normal(m).astype(f32)
    nan[7] = np.nan
    one("had_edge", [z, -z, tiny, near, big, nan, rng.standard_normal(m).astype(f32)])
    # refused (7, a stub mh): n not a power of two, too short, too long; an opcode it does
    # not have (reads and writes nothing)
    one("had_refuse", [rng.standard_normal(m).astype(f32)],
        extra=[had_cmd(3 * m), had_cmd(m // 2), had_cmd(2 * nmax), had_cmd(m, opcode=2),
               had_cmd(m)],
        drained={"mq": frame(3 * m, w_e) + frame(m // 2, w_e) + frame(16, w_e)
                 + D.vec_words(np.arange(m, dtype=f32), w_e)})
    # framing (8): last early (a stub), last late; a stub received (d_swiglu's refusal,
    # R1's chain); then clean
    lb = 32 * w_e
    vx = D.vec_words(rng.standard_normal(m).astype(f32), w_e)
    mq_stub = produced("d_swiglu", [D.cmd_word(1, arg1=63), end()], {"y_gu": frame(4, w_e)},
                       p, "mq")
    out["had_frame"] = make("d_had", [had_cmd(m)] * 4 + [end()],
                            {"mq": early(vx, max(1, len(vx) - 1), lb)
                             + late(vx, frame(w_e, w_e), lb) + mq_stub + vx}, p, m)
    for cfg, d in caps.items():  # the emulator's own had inputs (toy-B 128, toy-D 1,024)
        vecs = [np.asarray(a[0], f32) for nm, a, _ in d["calls"] if nm == "had"
                and nmin <= len(a[0]) <= nmax]
        if vecs:
            one(f"had_{cfg}", vecs)
    return out


# .. d_hadq, d_hadqf (d_had in fixed point; model/dk_hadq.py) ...............................


def hq_cmd(n: int, f: int = 0, *, opcode: int = 1, step: int = 0, flags: int = 0,
           task: str = "d_hadq") -> int:
    """d_hadq: QUANT site 3, arg0 = 3 | F << 8; d_hadqf: HADQ, arg0[7:0] = F (F the static
    scale exponent, a signed byte); arg1 = n."""
    a0 = 3 | (f & 0xFF) << 8 if task == "d_hadq" else f & 0xFF
    return D.cmd_word(opcode, phase=1, step=step, flags=flags, arg0=a0, arg1=n)


def hq_calib(x, w: int) -> int:
    """A static F for x: its largest magnitude just below 2^(W-1) (the calibration an
    accuracy run would make, as a power of two)."""
    a = np.abs(np.asarray(x, dtype=np.float64))
    m = float(np.max(a[np.isfinite(a)], initial=0))
    return 0 if m == 0 else max(-128, min(127, w - 2 - int(np.floor(np.log2(m)))))


def hadq_cases(task: str):
    def cases(p: dict, caps: dict) -> dict[str, Case]:
        rng = np.random.default_rng(SEED + 23)
        w_e, w = p["W_E"], p["HQ_W"]
        nmin = max(2 * w_e, 64) if task == "d_hadq" else 2 * w_e
        nmax = p["HAD_NMAX"]
        out: dict[str, Case] = {}

        def cmd(n, f=0, **kw):
            return hq_cmd(n, f, task=task, **kw)

        def one(name, vecs, fs=None, flags=0, extra=(), drained=None):
            cmds, mq = [], []
            for k, x in enumerate(vecs):
                f = hq_calib(x, w) if fs is None else fs[k]
                cmds.append(cmd(len(x), f, step=k, flags=flags))
                mq += D.vec_words(x, w_e)
            cmds += list(extra) + [end()]
            out[name] = make(task, cmds, {"mq": mq}, p, max(len(x) for x in vecs), drained)

        # hand-checkable: e_0 (all outputs equal: every code 255, z = 0), the ones (one
        # nonzero output), e_5 times 2 (the signs of row 5)
        e0 = np.zeros(nmin, f32)
        e0[0] = 1
        e5 = np.zeros(nmin, f32)
        e5[5] = 2
        one("hadq_example", [e0, np.ones(nmin, f32), e5])
        lens = [n for n in (nmax, 1024, 128, nmin) if nmin <= n <= nmax]
        one("hadq_seed", [(rng.standard_normal(n) * rng.uniform(0.01, 30)).astype(f32)
                          for n in lens])
        # SwiGLU-like: heavy tails (a few outliers 100 times the bulk)
        t = (rng.standard_t(2, 1024) * 0.05).astype(f32)
        t[rng.integers(0, 1024, 4)] *= 100
        one("hadq_tail", [t, -t])
        # ties of the input rounding (x 2^F = k + 1/2, both signs), the extremes of the
        # W-bit range on every lane (the transform's widest values), saturation (a static
        # scale too large: value 1), signed zeros, magnitudes far apart
        m = 2 * nmin
        f0 = 4
        ties = ((rng.integers(-50, 50, m) + 0.5) * 2.0**-f0).astype(f32)
        top = np.full(m, -(2.0 ** (w - 1)) * 2.0**-f0, f32)
        alt = np.where(np.arange(m) % 3 == 0, 2.0 ** (w - 1) - 1, -(2.0 ** (w - 1))) * 2.0**-f0
        z = np.zeros(m, f32)
        z[::2] = -0.0
        sp = (rng.standard_normal(m) * np.exp2(rng.integers(-40, 40, m))).astype(f32)
        one("hadq_edge", [ties, top, alt.astype(f32), z, sp, rng.standard_normal(m).astype(f32)],
            fs=[f0, f0, f0, 0, hq_calib(sp, w), 127])
        one("hadq_scale", [rng.standard_normal(m).astype(f32)] * 4, fs=[-128, -20, 0, 40])
        if task == "d_hadq":  # 4-bit codes, the probe tap
            one("hadq_a4", [rng.standard_normal(m).astype(f32)], flags=D.FLAG_A4)
            one("hadq_probe", [rng.standard_normal(m).astype(f32)] * 2, flags=D.FLAG_PROBE)
        # non-finite inputs (3), huge inputs (block scale: an infinite result, 3)
        nan = rng.standard_normal(m).astype(f32)
        nan[7] = np.nan
        inf = rng.standard_normal(m).astype(f32)
        inf[3] = -np.inf
        one("hadq_nonfinite", [nan, inf, np.full(m, 3e38, f32), rng.standard_normal(m).astype(f32)])
        # refused (7): n not a power of two, too short, too long; another opcode
        mr = nmin
        one("hadq_refuse", [rng.standard_normal(mr).astype(f32)],
            extra=[cmd(3 * mr), cmd(mr // 2), cmd(2 * nmax), cmd(mr, opcode=2), cmd(mr)],
            drained={"mq": frame(3 * mr, w_e) + frame(mr // 2, w_e) + frame(16, w_e)
                     + D.vec_words(np.arange(mr, dtype=f32), w_e)})
        for cfg, d in caps.items():  # the emulator's own had inputs (toy-B 128, toy-D 1,024)
            vecs = [np.asarray(a[0], f32) for nm, a, _ in d["calls"] if nm == "had"
                    and nmin <= len(a[0]) <= nmax]
            if vecs:
                one(f"hadq_{cfg}", vecs)
        if nmax >= 8192:  # the widest values at n = 8,192 (a review): all
            # -2^(W-1) (y0 = -2^(W+12), the top bit of the 37-bit output at W 24),
            # +-(2^(W-1) - 1) times Hadamard rows (one output of about 2^(W+12) each),
            # alternating extremes, uniform over the full W-bit range
            fw = w - 24  # x 2^F with |x| up to 2^23: the W-bit extremes
            i = np.arange(8192)
            top = 2.0**23 - 1
            rows = [np.where(np.array([bin(j & k).count("1") & 1 for k in i]) == 1, -top, top)
                    for j in (1, 4095, 5461, 8191)]
            vw = [np.full(8192, -(2.0**23))] + rows + [
                np.where(i % 2 == 0, top, -(2.0**23)),
                rng.integers(-(2**23), 2**23, 8192).astype(np.float64)]
            one("hadq_wide", [v.astype(f32) for v in vw], fs=[fw] * len(vw))
        # signs: all negative (hi = 0, z near qmax), all equal, one negative lane
        sg = [-np.abs(rng.standard_normal(nmin)).astype(f32), np.full(nmin, 0.75, f32),
              np.where(np.arange(nmin) == 9, -1.0, 0.0).astype(f32)]
        one("hadq_signs", sg, fs=[20, 20, 10])
        if task == "d_hadq":  # void and stub inputs at the fused site, then clean
            lb = 32 * w_e
            x = D.vec_words(rng.standard_normal(128).astype(f32), w_e)
            f = 20
            out["hadq_void3"] = make(task, [cmd(128, f, flags=D.FLAG_VOID | D.FLAG_PROBE),
                                            cmd(128, f), end()], {"mq": x + x}, p, 128)
            mq = (mark(x, w_e) + early(x, len(x) - 1, lb) + late(x, frame(2 * w_e, w_e), lb)
                  + [D.stub("h", w_e)] + x)
            out["hadq_stub3"] = make(task, [cmd(128, f, step=k) for k in range(5)] + [end()],
                                     {"mq": mq}, p, 128)
        return out
    return cases


def hadq_all_cases(p: dict, caps: dict) -> dict[str, Case]:
    """d_hadq: its fused site's cases, and every d_quant case that names no site 3 (those
    read S38, which d_hadq does not have), run as d_hadq: the other sites bit for bit."""
    out = hadq_cases("d_hadq")(p, caps)
    for name, c in CASES["d_quant"](p, caps).items():
        cmds = [w for w in c.cmds if D.cmd_fields(w).arg0 != 3]  # site 3 reads S38
        out["q_" + name] = make("d_hadq", cmds, {s: v for s, v in c.inputs.items()
                                                 if s != "mh"}, p, c.n)
    # one call mixing the fused site and d_quant's sites (state carried between them)
    rng = np.random.default_rng(SEED + 24)
    cmds, ins = [], {"nq": [], "aq": [], "mq": []}
    for k, site in enumerate([0, 3, 1, 3, 2, 3, 4, 3, 3, 0]):
        x = rng.standard_normal(256 if site != 3 else 512).astype(f32)
        fl = D.FLAG_PROBE if k % 3 == 0 else 0
        if site == 3:
            cmds.append(hq_cmd(len(x), hq_calib(x, p["HQ_W"]), step=k, flags=fl))
            ins["mq"] += D.vec_words(x, p["W_E"])
        else:
            cmds.append(quant_cmd(site, len(x), probe=bool(fl), step=k))
            ins["aq" if site == 1 else "nq"] += D.vec_words(x, p["W_E"])
    out["hadq_mixed"] = make("d_hadq", cmds + [end()], ins, p, 512)
    return out


def void_case(task: str, p: dict) -> Case:
    """A void command (S1 flag 16: K 3.9 rule 5) with the frames its producers send, then the
    same command clean: the void one reads its frames, writes stubs and answers 0."""
    rng = np.random.default_rng(SEED + 31)
    w_e, V = p["W_E"], D.FLAG_VOID
    x = D.vec_words(rng.standard_normal(64).astype(f32), w_e)
    x2 = D.vec_words(rng.standard_normal(128).astype(f32), w_e)
    if task == "d_norm":
        g = D.vec_words(rng.uniform(0.5, 2, 64).astype(f32), w_e)
        return make(task, [D.cmd_word(1, arg1=64, flags=V), norm_cmd(64), end()],
                    {"h": x + x, "gain": g + g}, p, 64)
    if task == "d_quant":
        return make(task, [quant_cmd(0, 64, probe=True) | V << 24, quant_cmd(7, 64) | V << 24,
                           quant_cmd(0, 64, probe=True), end()], {"nq": x + x}, p, 64)
    if task == "d_swiglu":
        return make(task, [D.cmd_word(1, arg1=64, flags=V), D.cmd_word(1, arg1=64), end()],
                    {"y_gu": x2 + x2}, p, 64)
    if task == "d_rope":
        grp = (p["G_Q"] + 2) * p["HEAD_DIM"]
        tab = D.vec_words(rope_row(rng, p["HEAD_DIM"], 3), w_e)
        y = D.vec_words(rng.standard_normal(grp).astype(f32), w_e)
        return make(task, [D.cmd_word(1, arg1=grp, flags=V), D.cmd_word(1, arg1=grp), end()],
                    {"rope_tab": tab + tab, "y_qkv": y + y}, p, grp)
    if task == "d_rscale":
        acc = [D.acc_word(7 * r - 30, 3, 2, r, r == 9) for r in range(10)]
        return make(task, [D.cmd_word(1, arg0=2, arg1=10, flags=V),
                           D.cmd_word(1, arg0=5, arg1=10, flags=V), D.cmd_word(1, arg0=2, arg1=10),
                           end()], {"xs": [u32(0.5)] * 3, "acc": acc * 3}, p, 10)
    if task == "d_state":  # a void LOAD leaves the state invalid: the EMIT after it is 8
        return make(task, [D.cmd_word(1, arg1=64), D.cmd_word(2, arg1=64, flags=V | 1),
                           D.cmd_word(1, arg1=64, flags=V), D.cmd_word(2, arg1=64),
                           D.cmd_word(1, arg1=64), D.cmd_word(3, arg1=64, flags=V),
                           D.cmd_word(2, arg1=64), end()],
                    {"emb_h": x * 3, "y_res": x}, p, 64)
    if task == "d_argmax":
        return make(task, [D.cmd_word(1, arg1=64, flags=V), D.cmd_word(1, arg1=64), end()],
                    {"y_logit": x + x}, p, 64)
    m = 2 * w_e
    h = D.vec_words(rng.standard_normal(m).astype(f32), w_e)
    return make(task, [had_cmd(m) | V << 24, had_cmd(m), end()], {"mq": h + h}, p, m)



def mark(words: list[int], w_e: int) -> list[int]:
    """A frame of the same length whose last word is the stub word (kernel contract 3.9,
    point 9): what a streaming producer writes when its status is not 0."""
    return list(words[:-1]) + [D.stub("h", w_e)]


def stub3_case(task: str, p: dict) -> Case | None:
    """A non-finite result found after the first output word (status 3 in a streaming
    task), then a clean command: the frame keeps its length, its last word is the stub
    word, and the words before it are not defined (compared for ``last`` only, so this case
    is for the tiers that read the care mask; the stall harness takes ``<task>_stub``)."""
    rng = np.random.default_rng(SEED + 47)
    w_e = p["W_E"]
    if task == "d_norm":
        hx = D.vec_words(rng.standard_normal(64).astype(f32), w_e)
        gx = D.vec_words(rng.uniform(0.5, 2, 64).astype(f32), w_e)
        gbig = D.vec_words(np.full(64, 3e38, f32), w_e)   # (x * r) * g overflows in pass 2
        return make(task, [norm_cmd(64), norm_cmd(64, step=1), end()],
                    {"h": hx + hx, "gain": gbig + gx}, p, 64)
    if task == "d_swiglu":
        x = D.vec_words(rng.standard_normal(256).astype(f32), w_e)
        xn = D.vec_words(np.full(256, np.nan, f32), w_e)  # NaN gates
        return make(task, [D.cmd_word(1, arg1=128, step=k) for k in range(2)] + [end()],
                    {"y_gu": xn + x}, p, 128)
    if task == "d_rope":
        grp = (p["G_Q"] + 2) * p["HEAD_DIM"]
        tab = D.vec_words(rope_row(rng, p["HEAD_DIM"], 5), w_e)
        y = D.vec_words(rng.standard_normal(2 * grp).astype(f32), w_e)
        ybig = D.vec_words(np.full(2 * grp, 3e38, f32), w_e)  # a rotation overflows
        return make(task, [D.cmd_word(1, arg1=2 * grp, step=k) for k in range(2)] + [end()],
                    {"rope_tab": tab + tab, "y_qkv": ybig + y}, p, 2 * grp)
    if task == "d_rscale":
        rows = 3 * w_e + 5
        ax = [D.acc_word(11 * r - 40, r % 4, 0, r, r == rows - 1) for r in range(rows)]
        big = [D.acc_word(1 << 40, 0, 0, r, r == rows - 1) for r in range(rows)]
        return make(task, [D.cmd_word(1, arg0=0, arg1=rows), D.cmd_word(1, arg0=2, arg1=rows, step=1),
                           end()], {"xs": [u32(3e38) | 7 << 32, u32(0.5) | 7 << 32],
                                    "acc": big + ax}, p, rows)
    if task == "d_had":
        m = 8 * w_e
        x = D.vec_words(rng.standard_normal(m).astype(f32), w_e)
        xb = D.vec_words(np.full(m, 3e38, f32), w_e)      # the sums overflow
        return make(task, [had_cmd(m), had_cmd(m, step=1), end()], {"mq": xb + x}, p, m)
    return None


def stub_case(task: str, p: dict) -> Case:
    """Stub inputs by their mark and by their length, and a non-finite result known before
    the first output word (the streaming tasks' later ones: ``stub3_case``), followed
    in the end by a clean command (a review): a right-length
    frame whose last word is marked, an early last, a late last, a one-word stub; the task
    answers 8 (3 for the non-finite one) and every output frame ends with the stub mark."""
    rng = np.random.default_rng(SEED + 43)
    w_e = p["W_E"]
    lb = 32 * w_e
    xtra = frame(2 * w_e, w_e)
    one = [D.stub("h", w_e)]
    if task == "d_norm":
        hx = D.vec_words(rng.standard_normal(64).astype(f32), w_e)
        gx = D.vec_words(rng.uniform(0.5, 2, 64).astype(f32), w_e)
        hbig = D.vec_words(np.full(64, 1e30, f32), w_e)   # the sum of squares overflows
        jobs = [(mark(hx, w_e), gx), (hx, mark(gx, w_e)), (hx, late(gx, xtra, lb)),
                (hbig, gx), (hbig, one), (hbig, late(gx, xtra, lb)), (one, one),
                (hx, early(gx, len(gx) - 1, lb)), (hx, gx)]
        return make(task, [norm_cmd(64, step=k) for k in range(len(jobs))] + [end()],
                    {"h": sum((j[0] for j in jobs), []), "gain": sum((j[1] for j in jobs), [])},
                    p, 64)
    if task == "d_quant":
        x = D.vec_words(rng.standard_normal(128).astype(f32), w_e)
        xinf = D.vec_words(np.full(128, 3e38, f32) * np.resize([1, -1], 128).astype(f32), w_e)
        nq = mark(x, w_e) + early(x, len(x) - 1, lb) + late(x, xtra, lb) + xinf + one + x
        cmds = [quant_cmd(0, 128, probe=k % 2 == 0, step=k) for k in range(6)]
        return make(task, cmds + [end()], {"nq": nq}, p, 128)
    if task == "d_swiglu":
        x = D.vec_words(rng.standard_normal(256).astype(f32), w_e)   # n = 128
        y = (mark(x, w_e) + early(x, len(x) - 1, lb) + late(x, xtra, lb) + one
             + early(x, len(x) - 2, lb) + x)
        return make(task, [D.cmd_word(1, arg1=128, step=k) for k in range(6)] + [end()],
                    {"y_gu": y}, p, 128)
    if task == "d_rope":
        grp = (p["G_Q"] + 2) * p["HEAD_DIM"]
        tab = D.vec_words(rope_row(rng, p["HEAD_DIM"], 5), w_e)
        y = D.vec_words(rng.standard_normal(2 * grp).astype(f32), w_e)
        jobs = [(tab, late(y, xtra, lb)), (mark(tab, w_e), y),
                (tab, early(y, len(y) - 1, lb)), (tab, one), (one, one),
                (tab, y)]
        return make(task, [D.cmd_word(1, arg1=2 * grp, step=k) for k in range(len(jobs))]
                    + [end()], {"rope_tab": sum((j[0] for j in jobs), []),
                                "y_qkv": sum((j[1] for j in jobs), [])}, p, 2 * grp)
    if task == "d_rscale":
        rows = 3 * w_e + 5
        ax = [D.acc_word(11 * r - 40, r % 4, 0, r, r == rows - 1) for r in range(rows)]
        am = ax[:-1] + [ax[-1] | 1 << 127]                           # the last row marked
        al = late(ax, [D.acc_word(1, 0, 0, r, r == 1) for r in range(2)], 128)
        ae = early(ax, rows - 1, 128)                                # last inside the final word
        full = [D.acc_word(3 * r + 1, 2, 0, r, r == 2 * w_e - 1) for r in range(2 * w_e)]
        fm = full[:-1] + [full[-1] | 1 << 127]                       # marked, a full final word
        a1 = [(1 << 129) - 1]                                        # lin4's one-word stub
        jobs = [(0, rows, 0.5, am), (1, rows, 0.5, al), (2, rows, 0.5, ae),
                (3, 2 * w_e, 0.5, fm), (1, 1, 0.5, a1),
                (0, rows, 0.5, a1), (2, rows, 0.5, ax)]
        return make(task, [D.cmd_word(1, arg0=d, arg1=n, step=k)
                           for k, (d, n, _, _) in enumerate(jobs)] + [end()],
                    {"xs": [u32(s) | 7 << 32 for _, _, s, _ in jobs],
                     "acc": sum((j[3] for j in jobs), [])}, p, rows)
    if task == "d_state":
        x = D.vec_words(rng.standard_normal(64).astype(f32), w_e)
        ops = [(1, mark(x, w_e)), (2, None), (1, x), (3, mark(x, w_e)), (2, None), (1, x),
               (3, late(x, xtra, lb)), (2, None), (1, x), (3, one), (2, None),
               (1, late(x, xtra, lb)), (2, None), (1, x), (3, x), (2, None)]
        return make(task, [D.cmd_word(op, arg1=64, step=k, flags=k % 2)
                           for k, (op, _) in enumerate(ops)] + [end()],
                    {"emb_h": sum((w for op, w in ops if op == 1), []),
                     "y_res": sum((w for op, w in ops if op == 3), [])}, p, 64)
    if task == "d_argmax":
        x = D.vec_words(rng.standard_normal(80).astype(f32), w_e)
        v = rng.standard_normal(80).astype(f32)
        v[17] = np.nan
        y = (mark(x, w_e) + late(x, xtra, lb) + D.vec_words(v, w_e) + one
             + early(x, len(x) - 1, lb) + x)
        return make(task, [D.cmd_word(1, arg1=80, step=k) for k in range(6)] + [end()],
                    {"y_logit": y}, p, 80)
    m = 8 * w_e
    x = D.vec_words(rng.standard_normal(m).astype(f32), w_e)
    mq = (mark(x, w_e) + early(x, len(x) - 1, lb) + late(x, xtra, lb) + one + x)
    return make(task, [had_cmd(m, step=k) for k in range(5)] + [end()], {"mq": mq}, p, m)


def review_cases(task: str, p: dict) -> dict[str, Case]:
    """The review's chains (a review, exp/err_t.cpp, cases 1 to 6), each consumer
    fed the golden producer's own frames: a refused frame must reach the last task of its
    chain as a stub, never as data."""
    w_e = p["W_E"]
    ones = lambda n: D.vec_words(np.ones(n, f32), w_e)  # noqa: E731
    out: dict[str, Case] = {}
    grp = (p["G_Q"] + 2) * p["HEAD_DIM"]

    def swiglu_mq():  # 1: SWIGLU n = 1024, last early on input word words - 2
        y = ones(2048)
        return produced("d_swiglu", [D.cmd_word(1, arg1=1024), end()],
                        {"y_gu": early(y, len(y) - 1, 32 * w_e)}, p, "mq")

    def rscale(dest, rows, given):  # 2, 3, 4: rows late, or early inside the final word
        acc = [D.acc_word(r + 1, 0, 0, r, r == given - 1) for r in range(given)]
        return produced("d_rscale", [D.cmd_word(1, arg0=dest, arg1=rows), end()],
                        {"xs": [u32(1.0)], "acc": acc}, p, D.DEST_STREAM[dest])

    def norm_nq():  # 5: h = 1e30, the sum of squares overflows
        return produced("d_norm", [norm_cmd(512), end()],
                        {"h": D.vec_words(np.full(512, 1e30, f32), w_e), "gain": ones(512)},
                        p, "nq")

    if task == "d_had" and p["HAD_NMAX"] >= 1024:
        m6 = mark(ones(128), w_e)                                    # 6
        out["had_review"] = make(task, [had_cmd(1024), had_cmd(128), had_cmd(128), end()],
                                 {"mq": swiglu_mq() + m6 + ones(128)}, p, 1024)
    if task == "d_quant" and p["N_MAX"] >= 1024:
        mh = produced("d_had", [had_cmd(1024), end()], {"mq": swiglu_mq()}, p, "mh")
        out["quant_review"] = make(
            task, [quant_cmd(3, 1024), quant_cmd(0, 512), quant_cmd(0, 512), end()],
            {"mh": mh, "nq": norm_nq() + ones(512)}, p, 1024)
    if task == "d_rope":
        tab = ones(p["HEAD_DIM"])
        rows = 2 * grp
        out["rope_review"] = make(
            task, [D.cmd_word(1, arg1=rows, step=k) for k in range(3)] + [end()],
            {"rope_tab": tab * 3, "y_qkv": rscale(0, rows, rows + 32) + rscale(0, rows, rows - 7)
             + ones(rows)}, p, rows)
    if task == "d_state" and p["D_MAX"] >= 512:
        out["state_review"] = make(
            task, [D.cmd_word(1, arg1=512), D.cmd_word(3, arg1=512), D.cmd_word(2, arg1=512),
                   D.cmd_word(1, arg1=512), D.cmd_word(2, arg1=512), end()],
            {"emb_h": ones(512) * 2, "y_res": rscale(1, 512, 501)}, p, 512)
    return out


_FAMILIES = {"d_norm": norm_cases, "d_quant": quant_cases, "d_swiglu": swiglu_cases,
         "d_rope": rope_cases, "d_rscale": rscale_cases, "d_state": state_cases,
         "d_argmax": argmax_cases, "d_had": had_cases, "d_hadqf": hadq_cases("d_hadqf")}


def _with_void(task: str):
    def cases(p: dict, caps: dict) -> dict[str, Case]:
        out = _FAMILIES[task](p, caps)
        out[task[2:] + "_void"] = void_case(task, p)
        out[task[2:] + "_stub"] = stub_case(task, p)
        s3 = stub3_case(task, p)
        if s3 is not None:
            out[task[2:] + "_stub3"] = s3
        out.update(review_cases(task, p))
        return out
    return cases


CASES = {t: _with_void(t) for t in _FAMILIES}
CASES["d_hadq"] = hadq_all_cases


# .. one-command cases for the cycle count of a vector (TB_BENCH = 1) ........................


def bench_case(task: str, p: dict) -> dict[str, Case]:
    """One command of the l1b length (2,048 elements; 3,072 rows for d_rope, the l1b qkv
    matrix) and END: a co-simulation of it gives the task's cycles for one vector."""
    rng = np.random.default_rng(SEED + 99)
    w_e, n = p["W_E"], 2048
    x = rng.standard_normal(n).astype(f32)
    if task == "d_norm":
        return {"bench": make(task, [norm_cmd(n), end()],
                              {"h": D.vec_words(x, w_e),
                               "gain": D.vec_words(rng.uniform(0.5, 2, n).astype(f32), w_e)},
                              p, n)}
    if task == "d_quant":
        return {"bench": make(task, [quant_cmd(0, n), end()], {"nq": D.vec_words(x, w_e)}, p, n)}
    if task == "d_swiglu":
        gu = interleave(x, rng.standard_normal(n).astype(f32))
        return {"bench": make(task, [D.cmd_word(1, arg1=n), end()],
                              {"y_gu": D.vec_words(gu, w_e)}, p, n)}
    if task == "d_rope":
        rows = 8 * (p["G_Q"] + 2) * p["HEAD_DIM"]
        y = rng.standard_normal(rows).astype(f32)
        return {"bench": make(task, [D.cmd_word(1, arg1=rows), end()],
                              {"rope_tab": D.vec_words(rope_row(rng, p["HEAD_DIM"], 100), w_e),
                               "y_qkv": D.vec_words(y, w_e)}, p, rows)}
    if task == "d_rscale":
        acc = [D.acc_word(int(v), 20, 1, r, r == n - 1)
               for r, v in enumerate(rng.integers(-(2**40), 2**40, n))]
        return {"bench": make(task, [D.cmd_word(1, arg0=1, arg1=n), end()],
                              {"xs": [u32(0.01)], "acc": acc}, p, n)}
    if task == "d_state":
        y = rng.standard_normal(n).astype(f32)  # LOAD, ADD, EMIT: three passes of n
        return {"bench": make(task, [D.cmd_word(1, arg1=n), D.cmd_word(3, arg1=n),
                                     D.cmd_word(2, arg1=n), end()],
                              {"emb_h": D.vec_words(x, w_e), "y_res": D.vec_words(y, w_e)},
                              p, n)}
    if task in ("d_hadq", "d_hadqf"):  # the l1b FFN width, D_FF = 8,192
        nh = min(8192, p["HAD_NMAX"])
        xh = rng.standard_normal(nh).astype(f32)
        return {"bench": make(task, [hq_cmd(nh, hq_calib(xh, p["HQ_W"]), task=task), end()],
                              {"mq": D.vec_words(xh, w_e)}, p, nh)}
    if task == "d_had":  # the l1b FFN width, D_FF = 8,192
        nh = min(8192, p["HAD_NMAX"])
        xh = rng.standard_normal(nh).astype(f32)
        return {"bench": make(task, [had_cmd(nh), end()], {"mq": D.vec_words(xh, w_e)}, p,
                              nh)}
    return {"bench": make(task, [D.cmd_word(1, arg1=n), end()],
                          {"y_logit": D.vec_words(x, w_e)}, p, n)}
