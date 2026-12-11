"""The stand-in kernel (toy-B, toy-D): a second, independent implementation of the kernel's
arithmetic (contract.md 6.1 and PROPOSED), in the spirit of the fixture's K1.

It shares no arithmetic code with `model/dk_emu.py`. It reads only the packed images of
`model/dk_pack.py` (weight rows from the port streams with every header checked, the
embedding table, the rotary table, the gains, `kvtab`, the sigmoid ROM), walks every
vector element by element in the contract's declared order with numpy float32 scalars,
sums integers group by group in Python integers, and computes its own functions by
integer operations on the float bits (`recip` by long division, `rsqrt` by a candidate
and an exact neighbour test, `i2f` by integer rounding, the exponent table by integer
roots, every constant by exact rational rounding). Where the contract declares an order
it follows it; where an order cannot change the result (integer sums) it uses another.

**Values only** (a review). The stand-in computes the values the system check compares;
it models no streams, commands or statuses. On a condition the kernel refuses (a row
header mismatch, a non-finite result) it raises with the status code and stops, where the
kernel follows the error path of contract 3.9. That path is defined and checked by
`model/dk_graph.py`; a values model of it would add only a second copy of the counts.
A disagreement with the emulator therefore means one of the two, or the contract, is
wrong. It writes run directories (executor ``emulator``: a NumPy model of the kernel).

Plantable defects (:class:`Defects`), each the kernel's, each off by default:

- ``lane_swap``: two code lanes of one weight row swapped in the image;
- ``round_mode``: a quantiser rounding with another rule (``trunc``, ``floor``,
  ``half_away``) from a step on;
- ``drop_append``: the K/V append of one (step, layer) not written (its slot reads 0);
- ``rope_shift``: the rotary position off by ``delta`` from a step on;
- ``corrupt_prompt``: one byte of the prompt's K/V region overwritten;
- ``forced``: forced-token mode (teacher forcing; the token fed is ``forced[s]``);
- ``acc_bits``: every linear accumulator kept in that many bits (two's-complement wrap;
  with ``acc_head = False`` the block matrices only, the head exact);
- ``pad_leak``: from a step on, the padding row of ``o`` leaks into the next matrix's row
  stream (its outputs shift by one row);
- ``no_had`` (A2): the online Hadamard before ``down_in_quant`` left out; ``had_reverse``
  (A2): its butterfly stages in the reverse order (the same matrix, other roundings);
- at ``HEAD_DIM`` 64, where the K/V cache is the image's raw pages (contract 3.5):
  ``signmag_values`` (raw-page value bytes in sign-magnitude, not two's complement: the
  kernel's format before K1),
  ``sv_beat_not_held`` (the appender keeps no held ``sv`` beat: each whole-beat write holds
  only its own token's ``sv``, zeroing the page's other slots),
  ``no_split`` (append writes not cut at 4 KiB: the memory model refuses the burst).

At ``HEAD_DIM`` 64 the stand-in keeps the K/V history only as image bytes: its own
appender writes every token's bursts, attention reads the tokens back from the bytes, and
the appended keys, values and value scales and the guarded prompt regions are read back
from the images after the call.

It also writes the rule vectors of the system check (docs/system-check.md, "The rounding
rule"): its rule-vector mode drives each declared quantiser's standard exact halves
through its own quantiser datapath (:meth:`StandIn.quantise`, with its own clamps and its
rounding unit, planted defects included), declared ``datapath`` in run.json.
"""

from __future__ import annotations

import math
import struct
from operator import mul
from dataclasses import dataclass
from decimal import Decimal, getcontext
from fractions import Fraction
from pathlib import Path

import numpy as np

import dk_config as C
import dk_pack

f32 = np.float32
F32_MIN = 2.0 ** -126


# .. float32 by its bits ..............................................................

def bits(x) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def from_bits(b: int) -> np.float32:
    return np.frombuffer(struct.pack("<I", b & 0xFFFFFFFF), dtype="<f4")[0]


def z(x: np.float32) -> np.float32:
    """Flush a subnormal result to a signed zero; a non-finite result is status 3."""
    if not math.isfinite(float(x)):
        raise FloatingPointError("status 3: a non-finite float result")
    return from_bits(bits(x) & 0x80000000) if abs(float(x)) < F32_MIN else x


def nearest(q: Fraction) -> np.float32:
    """The binary32 nearest to a positive rational, ties to even (normal range)."""
    e = math.floor(math.log2(q.numerator) - math.log2(q.denominator))
    while Fraction(2) ** e > q:
        e -= 1
    while Fraction(2) ** (e + 1) <= q:
        e += 1
    t = q / Fraction(2) ** (e - 23)
    n = t.numerator // t.denominator
    r = t - n
    if r > Fraction(1, 2) or (r == Fraction(1, 2) and n % 2):
        n += 1
    return f32(math.ldexp(n, e - 23))


def recip(x: np.float32) -> np.float32:
    """1/x to the nearest binary32 by integer long division of the significands."""
    b = bits(x)
    sign, eb, mant = b >> 31, (b >> 23) & 0xFF, b & 0x7FFFFF
    if eb in (0, 255):
        raise FloatingPointError("recip of zero, subnormal or non-finite")
    d = (1 << 23) | mant                  # x = d * 2^(eb - 150)
    # 1/x = 2^(150 - eb) / d; scale so the quotient has 25+ bits
    num = 1 << 48
    q, rem = divmod(num, d)               # 1/x = (q + rem/d) * 2^(150 - eb - 48)
    sh = q.bit_length() - 24
    keep = q >> sh
    low = q & ((1 << sh) - 1)
    # the discarded part is (low + rem/d) / 2^sh against one half
    lhs, half = (low * d + rem) * 2, d << sh
    if lhs > half or (lhs == half and keep & 1):
        keep += 1
    val = math.ldexp(keep, 150 - eb - 48 + sh)
    out = f32(-val if sign else val)
    return z(out)


def rsqrt(x: np.float32) -> np.float32:
    """1/sqrt(x) to the nearest binary32: a float64 candidate, then the exact test of
    its neighbours (``(c^2) x`` against 1 by rationals)."""
    if float(x) <= 0 or not math.isfinite(float(x)) or abs(float(x)) < F32_MIN:
        raise FloatingPointError("rsqrt of a non-positive, subnormal or non-finite value")
    xq = Fraction(float(x))
    c = bits(f32(1.0 / math.sqrt(float(x))))
    cands = [from_bits(c + d) for d in (-2, -1, 0, 1, 2)]      # ascending
    # r = 1/sqrt(x); between neighbours best < v the nearer is decided by their midpoint
    # m: r > m iff m^2 x < 1 (exact, in rationals)
    best = cands[0]
    for v in cands[1:]:
        m = (Fraction(float(best)) + Fraction(float(v))) / 2
        t = m * m * xq
        if t < 1 or (t == 1 and bits(v) % 2 == 0):
            best = v
    return z(best)


def i2f(n: int) -> np.float32:
    """An integer to binary32, round to nearest even, by integer arithmetic."""
    if n == 0:
        return f32(0.0)
    a = abs(n)
    sh = a.bit_length() - 24
    if sh > 0:
        q, r = a >> sh, a & ((1 << sh) - 1)
        half = 1 << (sh - 1)
        if r > half or (r == half and q & 1):
            q += 1
        a = q << sh
    return f32(-float(a) if n < 0 else float(a))


def rne(v: float) -> int:
    """Round half to even, by floor and parity."""
    f = math.floor(v)
    d = v - f
    if d > 0.5 or (d == 0.5 and f % 2):
        return f + 1
    return f


ROUNDERS = {"trunc": lambda v: math.trunc(v), "floor": math.floor,
            "half_away": lambda v: int(math.copysign(math.floor(abs(v) + 0.5), v))}


def exp2_table() -> list[int]:
    """EXP2[i] = the integer nearest 2^(16 - i/64): n^64 against 2^(1024 - i), exactly."""
    out = []
    for i in range(64):
        target = 1 << (1024 - i)
        lo, hi = 1, 1 << 17
        while hi - lo > 1:                # largest n with n^64 <= target
            mid = (lo + hi) // 2
            if mid ** 64 <= target:
                lo = mid
            else:
                hi = mid
        # nearer of lo, lo + 1: compare (lo + 1/2)^64 with target
        out.append(lo + 1 if (2 * lo + 1) ** 64 <= target << 64 else lo)
    return out


def const(num: int, den: int) -> np.float32:
    return nearest(Fraction(num, den))


def kappa_const(hd: int) -> np.float32:
    getcontext().prec = 60
    v = Decimal(1) / Decimal(2).ln() / Decimal(hd).sqrt()
    return nearest(Fraction(v))


# .. defects ..........................................................................

@dataclass
class Defects:
    lane_swap: tuple[str, int, int, int, int] | None = None   # (matrix, layer, row, a, b)
    round_mode: tuple[str, str, int, int | None] | None = None  # (quantiser, mode, step, layer)
    drop_append: tuple[int, int] | None = None                  # (step, layer)
    rope_shift: tuple[int, int] | None = None                   # (from step, delta)
    corrupt_prompt: bool = False
    forced: list[int] | None = None                             # forced tokens per step
    acc_bits: int | None = None                                 # accumulator width
    acc_head: bool = True                     # False: the head's accumulator stays exact
    pad_leak: tuple[int, int] | None = None                     # (from step, layer)
    signmag_values: bool = False
    sv_beat_not_held: bool = False
    no_had: bool = False                      # A2: the online Hadamard left out
    had_reverse: bool = False                 # A2: butterfly stages from n/2 down to 1
    no_split: bool = False


class LogicalKV:
    """The K/V history as words (HEAD_DIM 16: the contract's append bytes are defined at
    whole beats, so toy-B keeps words)."""

    def __init__(self, hist: np.ndarray, kv: int, d: Defects) -> None:
        """``hist``: the prompt's words ``[L, n, N_KV, 1 + 2 HD]``."""
        self.c = [[[list(map(int, hist[ly, t, j])) for j in range(kv)]
                   for t in range(hist.shape[1])] for ly in range(hist.shape[0])]
        self.n0 = hist.shape[1]

    def append(self, ly: int, word: list) -> None:
        self.c[ly].append(word)

    def tokens(self, ly: int) -> list:
        return self.c[ly]

    def readback(self, ly: int, t: int) -> list:
        return self.c[ly][t]


class ImageKV:
    """The K/V history as raw-page image bytes (contract 3.5 as revised in R1b), with an
    appender and a reader of its own (not `dk_kv`)."""

    B4K = 4096

    def __init__(self, images: dict, cfg, n0: int, d: Defects) -> None:
        self.T, self.D, self.KV, self.d = cfg.T, cfg.HEAD_DIM, cfg.N_KV, d
        self.raw = 2 * self.T + 2 * self.T * self.D
        self.img = {(ly, j): bytearray(images[f"kv{ly}_{j}"]) for ly in range(cfg.L)
                    for j in range(cfg.N_KV)}
        # the held sv beat per (l, j), seeded from kvtab's free bytes (contract 3.5, 3.7)
        o0 = 96 + 8 * self.D
        self.held = {(ly, j): bytearray(images["kvtab"][
            (ly * cfg.N_KV + j) * cfg.KVTAB_STRIDE + o0:
            (ly * cfg.N_KV + j) * cfg.KVTAB_STRIDE + o0 + 32])
            for ly in range(cfg.L) for j in range(cfg.N_KV)}
        self.n = [n0] * cfg.L
        self.bursts = 0

    def _mem(self, key, addr: int, data: bytes, strobe: list[int]) -> None:
        """The memory: bytes under strobe written; a burst over 4 KiB is refused."""
        if addr // self.B4K != (addr + len(data) - 1) // self.B4K:
            raise RuntimeError(f"status 5: write burst at byte {addr} ({len(data)} bytes) "
                               "crosses a 4 KiB boundary")
        img = self.img[key]
        for i, b in enumerate(data):
            if strobe[i]:
                img[addr + i] = b
        self.bursts += 1

    def _issue(self, key, addr: int, data: bytes, strobe: list[int]) -> None:
        pos = 0
        while pos < len(data):                    # beat by beat, cut where 4 KiB is reached
            room = len(data) - pos
            if not self.d.no_split:
                room = min(room, self.B4K - (addr + pos) % self.B4K)
            self._mem(key, addr + pos, data[pos:pos + room], strobe[pos:pos + room])
            pos += room

    def append(self, ly: int, word: list) -> None:
        t = self.n[ly]
        page, slot = t // self.T, t % self.T
        for j in range(self.KV):
            w = word[j]
            pa = page * self.raw
            hb = self.held[(ly, j)]
            if slot == 0 or self.d.sv_beat_not_held:
                hb[:] = bytes(32)                   # a new page (or the defect)
            hb[2 * slot], hb[2 * slot + 1] = w[0] & 0xFF, (w[0] >> 8) & 0xFF
            self._issue((ly, j), pa, bytes(hb), [1] * 32)      # whole beat (K1)
            keys = bytes((k + 256) % 256 for k in w[1:1 + self.D])
            self._issue((ly, j), pa + 2 * self.T + self.D * slot, keys, [1] * self.D)
            if self.d.signmag_values:
                vals = bytes((0x80 | -v) if v < 0 else v for v in w[1 + self.D:])
            else:                                   # raw pages: two's complement (K1)
                vals = bytes((v + 256) % 256 for v in w[1 + self.D:])
            self._issue((ly, j), pa + 2 * self.T + self.T * self.D + self.D * slot, vals,
                        [1] * self.D)
        self.n[ly] = t + 1

    def _word(self, ly: int, j: int, t: int) -> list:
        img, page, slot = self.img[(ly, j)], t // self.T, t % self.T
        pa = page * self.raw
        sv = img[pa + 2 * slot] | (img[pa + 2 * slot + 1] << 8)
        k0 = pa + 2 * self.T + self.D * slot
        keys = [b - 256 if b >= 128 else b for b in img[k0:k0 + self.D]]
        v0 = pa + 2 * self.T + self.T * self.D + self.D * slot
        vals = [b - 256 if b >= 128 else b for b in img[v0:v0 + self.D]]
        return [sv] + keys + vals

    def readback(self, ly: int, t: int) -> list:
        return [self._word(ly, j, t) for j in range(self.KV)]

    def tokens(self, ly: int) -> list:
        return [self.readback(ly, t) for t in range(self.n[ly])]


class StandIn:
    """The stand-in kernel (toy-B, toy-D) on a set of images (module docstring)."""

    def __init__(self, images: dict[str, bytes], cfg, bits_act: int = 8,
                 defects: Defects | None = None) -> None:
        self.cfg, self.b = cfg, bits_act
        self.qmax = (1 << bits_act) - 1
        self.d = defects or Defects()
        self.exp2 = exp2_table()
        self.c_qmax = const(1, self.qmax)
        self.c_127 = const(1, 127)
        self.c_invd = const(1, cfg.D_MODEL)
        self.c_eps = f32(cfg.RMS_EPS)
        self.kappa_c = kappa_const(cfg.HEAD_DIM)
        self._read(images)
        self.images = images
        self.step = 0
        self.values: dict[str, list] = {}
        self.zs: dict[str, int] = {}

    # .. images ........................................................................

    def _read(self, im: dict[str, bytes]) -> None:
        cfg, W = self.cfg, dk_pack.WORD
        ptr = [0] * cfg.P
        self.mat: dict = {}

        def take(k: int, n: int) -> bytes:
            out = im[f"w_port{k}"][ptr[k]:ptr[k] + n]
            ptr[k] += n
            return out

        def head_of(word: bytes, r: int, matrix: int, layer: int, d_in: int) -> dict:
            v = int.from_bytes(word, "little")
            h = {"row": v & 0xFFFFFFFF, "e": struct.unpack("b", bytes([(v >> 32) & 0xFF]))[0],
                 "matrix": (v >> 40) & 0xFF, "layer": (v >> 48) & 0xFF,
                 "pad": (v >> 56) & 1, "head": (v >> 57) & 1, "m_row": (v >> 64) & 0xFFFF,
                 "magic": (v >> 80) & 0xFFFF, "d_in": (v >> 96) & 0xFFFF,
                 "rest": v >> 112}
            if (h["row"], h["matrix"], h["layer"], h["magic"], h["d_in"], h["rest"]) != (
                    r, matrix, layer, dk_pack.MAGIC_ROW, d_in, 0):
                raise RuntimeError(f"status 2: row header mismatch at matrix {matrix} "
                                   f"layer {layer} row {r}: {h}")
            return h

        def nibbles(raw: bytes, signed: bool) -> list[int]:
            out = []
            for byte in raw:
                for n in (byte & 0xF, byte >> 4):
                    out.append(n - 16 if signed and n >= 8 else n)
            return out

        for ly in range(cfg.L):
            for name, rows, d_in, _ in cfg.matrices():
                ng = d_in // cfg.GROUP
                mw = -(-ng * cfg.M_W // cfg.BEAT_W)
                rec = []
                for r in range(cfg.padded(rows)):
                    k = r % cfg.P
                    h = head_of(take(k, W), r, C.MATRIX[name], ly, d_in)
                    mant = struct.unpack(f"<{mw * W // 2}H", take(k, mw * W))[:ng]
                    codes = nibbles(take(k, d_in // 2), True)
                    if h["pad"] != (r >= rows):
                        raise RuntimeError(f"status 2: row {r} of {name}{ly}: pad flag "
                                           f"{h['pad']}, the matrix has {rows} rows")
                    if r < rows:
                        rec.append((h["e"], list(mant), codes))
                    elif any(mant) or any(codes):
                        raise RuntimeError(f"status 2: padding row {r} of {name}{ly} is "
                                           "not zero")
                self.mat[(name, ly)] = rec
        D = cfg.D_MODEL
        head = []
        for r in range(cfg.padded(cfg.VOCAB)):
            k = r % cfg.P
            h = head_of(take(k, W), r, C.MATRIX["head"], cfg.L, D)
            hi = nibbles(take(k, D // 2), True)
            lo = nibbles(take(k, D // 2), False)
            if h["pad"] != (r >= cfg.VOCAB) or not h["head"]:
                raise RuntimeError(f"status 2: head row {r}: pad/head flags {h}")
            if r < cfg.VOCAB:
                head.append((h["e"], h["m_row"], hi, lo))
        self.head_rows = head
        if any(ptr[k] != len(im[f"w_port{k}"]) for k in range(cfg.P)):
            raise RuntimeError("status 2: a weight stream has bytes left over")
        self.emb = []
        stride = W + D
        for t in range(cfg.VOCAB):
            hv = int.from_bytes(im["emb"][t * stride:t * stride + W], "little")
            m, e = hv & 0xFFFF, struct.unpack("b", bytes([(hv >> 16) & 0xFF]))[0]
            codes = struct.unpack(f"<{D}b", im["emb"][t * stride + W:(t + 1) * stride])
            self.emb.append((m, e, codes))
        HD = cfg.HEAD_DIM
        rope = np.frombuffer(im["rope"], dtype="<f4").reshape(-1, HD)
        self.rope = [list(rope[p]) for p in range(len(rope))]
        g = np.frombuffer(im["gains"], dtype="<f4").reshape(-1, D)
        self.gain = [list(r) for r in g]
        # HADQ: the per-layer F the host gives as the hq_f scalars (the packer's hq_f image)
        self.hq_f = list(struct.unpack(f"<{cfg.L}b", im["hq_f"])) if "hq_f" in im else None
        self.kvtab = {}
        for ly in range(cfg.L):
            for j in range(cfg.N_KV):
                o = (ly * cfg.N_KV + j) * cfg.KVTAB_STRIDE
                ent = im["kvtab"][o:o + cfg.KVTAB_STRIDE]
                f = np.frombuffer(ent[64:72], dtype="<f4")
                sk = np.frombuffer(ent[96:96 + 4 * HD], dtype="<f4")
                isk = np.frombuffer(ent[96 + 4 * HD:96 + 8 * HD], dtype="<f4")
                self.kvtab[(ly, j)] = (f[0], f[1], list(sk), list(isk))
        self.sig = list(np.frombuffer(im["sig_rom"], dtype="<f4"))

    # .. the element-wise stages ......................................................

    def _note(self, q: str, vals) -> None:
        self.values.setdefault(q, []).append(vals)

    def rmsnorm(self, x: list, g: list) -> list:
        lanes = 16
        part = [f32(0.0)] * lanes
        for i in range(lanes):
            for c in range(i, len(x), lanes):
                part[i] = z(part[i] + z(x[c] * x[c]))

        def tree(v):
            if len(v) == 1:
                return v[0]
            h = len(v) // 2
            return z(tree(v[:h]) + tree(v[h:]))

        ms = z(tree(part) * self.c_invd)
        r = rsqrt(z(ms + self.c_eps))
        return [z(z(x[c] * r) * g[c]) for c in range(len(x))]

    def _round(self, q: str, v: float) -> int:
        d = self.d.round_mode
        if d and d[0] == q and self.step >= d[2] and (d[3] is None or d[3] == self._ly):
            return ROUNDERS[d[1]](v)
        return rne(v)

    def clamp_of(self, q: str) -> tuple[int, int]:
        """The datapath's own code range per quantiser (not the manifest's)."""
        if q in ("attn_in_quant", "o_in_quant", "mlp_in_quant", "down_in_quant",
                 "head_in_quant"):
            return 0, self.qmax
        if q == "sv_quant":
            return 1, 65535
        return -127, 127

    def quantise(self, q: str, vals: list[float], zp: int) -> list[int]:
        """The quantiser datapath every site goes through: ``clamp(round(v) + zp, lo,
        hi)`` with this kernel's rounding unit (and its planted defects)."""
        lo, hi = self.clamp_of(q)
        return [min(max(self._round(q, v) + zp, lo), hi) for v in vals]

    def act_quant(self, q: str, x: list) -> tuple[list[int], int, np.float32]:
        lo = hi = f32(0.0)
        for v in x:
            lo = v if v < lo else lo
            hi = v if v > hi else hi
        rg = z(hi - lo)
        if float(rg) == 0.0:
            self._note(q, [0.0] * len(x))
            self.zs[q] = 0
            return [0] * len(x), 0, f32(0.0)
        inv = z(f32(self.qmax) * recip(rg))
        zp = min(max(rne(float(z(-lo * inv))), 0), self.qmax)
        vals = [float(z(v * inv)) for v in x]
        self._note(q, vals)
        self.zs[q] = zp
        return self.quantise(q, vals, zp), zp, z(rg * self.c_qmax)

    def _wrap(self, acc: int, head: bool = False) -> int:
        b = self.d.acc_bits
        if b is None or (head and not self.d.acc_head):
            return acc
        return ((acc + (1 << (b - 1))) % (1 << b)) - (1 << (b - 1))

    def _scale(self, s: np.float32, e: int) -> np.float32:
        v = math.ldexp(float(s), -e)
        if v >= 2.0 ** 128:
            raise FloatingPointError("status 3: row scale overflows")
        return z(f32(v))

    def linear(self, name: str, ly: int, codes: list[int], zp: int, s: np.float32) -> list:
        xd = [c - zp for c in codes]
        G = self.cfg.GROUP
        out = []
        for e, mant, w in self.mat[(name, ly)]:
            acc = 0
            for g, m in enumerate(mant):           # group by group, then the mantissa
                base = g * G
                acc = self._wrap(acc + m * sum(map(mul, w[base:base + G], xd[base:base + G])))
            out.append(z(i2f(acc) * self._scale(s, e)))
        leak = self.d.pad_leak
        if leak and name == "gu" and self.step >= leak[0] and ly == leak[1]:
            out = [f32(0.0)] + out[:-1]            # o's padding row ahead of gu's rows
        return out

    def lm_head(self, codes: list[int], zp: int, s: np.float32) -> list:
        xd = [c - zp for c in codes]
        out = []
        for e, m_row, hi, lo in self.head_rows:    # two passes of the same lanes (C2)
            hs = self._wrap(sum(map(mul, hi, xd)), True)
            ls = self._wrap(sum(map(mul, lo, xd)), True)
            acc = self._wrap(m_row * self._wrap(16 * hs + ls, True), True)
            out.append(z(i2f(acc) * self._scale(s, e)))
        return out

    def rope_vec(self, x: list, pos: int) -> list:
        h = len(x) // 2
        row = self.rope[pos]
        out = list(x)
        for c in range(h):
            lo, hi, cs, sn = x[c], x[c + h], row[c], row[h + c]
            out[c] = z(z(lo * cs) - z(hi * sn))
            out[c + h] = z(z(lo * sn) + z(hi * cs))
        return out

    def sigmoid(self, x: np.float32) -> np.float32:
        lo, hi, sh = -16, 16, 5
        if x < lo:
            return f32(0.0)
        if x >= hi:
            return f32(1.0)
        u = z(z(x + f32(-lo)) * f32(1 << sh))
        i = min(int(math.floor(float(u))), ((hi - lo) << sh) - 1)
        t = z(u - f32(i))
        y0, y1 = self.sig[i], self.sig[i + 1]
        return z(y0 + z(t * z(y1 - y0)))

    def hadamard(self, x: list) -> list:
        """The online Hadamard (A2): in-place butterflies over the list, stage widths 1,
        2, 4, ... (``had_reverse``: from ``n / 2`` down), then one multiply by
        ``1 / sqrt(n)`` as binary32 (``sqrt 2`` for an odd ``log2 n``)."""
        x, n = list(x), len(x)
        widths = []
        w = 1
        while w < n:
            widths.append(w)
            w *= 2
        for step in (widths[::-1] if self.d.had_reverse else widths):
            for i in range(0, n, 2 * step):
                for j in range(i, i + step):
                    a, b = x[j], x[j + step]
                    x[j], x[j + step] = z(a + b), z(a - b)
        k = len(widths)
        den = f32(2 ** (k // 2)) * (f32(2.0 ** 0.5) if k % 2 else f32(1.0))
        inv = z(f32(1.0) / den)
        return [z(v * inv) for v in x]

    def hadq_quant(self, x: list, f: int) -> tuple[list[int], int, np.float32]:
        """HADQ (contract 6.1 ``down_in_hadq``), in Python integers: each element's value
        ``m 2^(e-150)`` times ``2^f`` to an integer, half away from zero, saturated to
        ``HQ_W`` bits; the butterflies (``hadamard``'s stage order) exact; the quantiser
        with the integer reciprocal ``M``; ``s`` from ``i2f(R)``, ``2^-f``, the transform's
        normalisation and ``1 / qmax``."""
        w, mq, qm = int(self.cfg.HQ_W), int(self.cfg.HQ_MQ), self.qmax
        top = (1 << (w - 1)) - 1
        q = []
        for v in x:
            b = bits(v)
            e, man = (b >> 23) & 0xFF, b & 0x7FFFFF
            if e == 255:
                raise FloatingPointError("status 3: a non-finite input to the Hadamard")
            sig = 0 if e == 0 else man | 1 << 23
            k = e - 150 + f
            mag = sig << k if k >= 0 else (sig + (1 << (-k - 1))) >> -k
            val = -mag if b >> 31 else mag
            q.append(max(-top - 1, min(top, val)))
        n, step = len(q), 1
        while step < n:
            for i in range(0, n, 2 * step):
                for j in range(i, i + step):
                    a, c = q[j], q[j + step]
                    q[j], q[j + step] = a + c, a - c
            step *= 2
        lo, hi = min(min(q), 0), max(max(q), 0)
        r = hi - lo
        if r == 0:
            self._note("down_in_quant", [0.0] * n)
            self.zs["down_in_quant"] = 0
            return [0] * n, 0, f32(0.0)
        kk = r.bit_length() + mq
        m = (2 * qm * (1 << kk) + r) // (2 * r)           # floor(qm 2^K / R + 1/2)
        zp = min(max((-lo * m + (1 << (kk - 1))) >> kk, 0), qm)
        d = self.d.round_mode                # a planted rounding defect: the rule on y M / 2^K
        if (d and d[0] == "down_in_quant" and self.step >= d[2]
                and (d[3] is None or d[3] == self._ly)):
            vals = [float(ROUNDERS[d[1]](y * m / (1 << kk))) for y in q]
        else:
            vals = [float((y * m + (1 << (kk - 1))) >> kk) for y in q]
        self._note("down_in_quant", vals)
        self.zs["down_in_quant"] = zp
        t = i2f(r)
        tb = bits(t)
        ex = ((tb >> 23) & 0xFF) - f
        t = from_bits(tb & 0x80000000 if ex < 1 else (tb & 0x807FFFFF) | ex << 23)
        kst = n.bit_length() - 1
        den = f32(2 ** (kst // 2)) * (f32(2.0 ** 0.5) if kst % 2 else f32(1.0))
        rg = z(t * z(f32(1.0) / den))
        return self.quantise("down_in_quant", vals, zp), zp, z(rg * self.c_qmax)

    def kappa_fixed(self, kappa: np.float32) -> tuple[int, int]:
        mfr, ex = math.frexp(float(kappa))        # kappa = mfr 2^ex, mfr in [0.5, 1)
        q = math.floor(mfr * 65536 + 0.5)         # half up, as the unit's spa_core (C21)
        if q == 1 << 16:
            q, ex = 1 << 15, ex + 1
        return q, 16 - ex

    def weight(self, d: int, kf: int) -> int:
        ip, fp = d >> kf, d - ((d >> kf) << kf)
        idx = fp >> (kf - 6) if kf >= 6 else fp << (6 - kf)
        return self.exp2[idx] >> ip if ip < 17 else 0

    # .. one layer, one step .............................................................

    def layer(self, ly: int, h: list, pos: int, s: int) -> list:
        cfg = self.cfg
        HD, KV, GQ = cfg.HEAD_DIM, cfg.N_KV, cfg.G_Q
        self._ly = ly
        codes, zp, sx = self.act_quant("attn_in_quant", self.rmsnorm(h, self.gain[2 * ly]))
        self.taps["attn_in_codes"] = codes
        y = self.linear("qkv", ly, codes, zp, sx)
        rp = pos
        if self.d.rope_shift and s >= self.d.rope_shift[0]:
            rp = pos + self.d.rope_shift[1]
        word, qrows = [], []
        kvals, vvals, svals = [], [], []
        for j in range(KV):
            base = j * (GQ + 2) * HD
            qs = [self.rope_vec(y[base + g * HD: base + (g + 1) * HD], rp) for g in range(GQ)]
            k = self.rope_vec(y[base + GQ * HD: base + (GQ + 1) * HD], rp)
            v = y[base + (GQ + 1) * HD: base + (GQ + 2) * HD]
            sigma, inv_sigma, s_k, inv_s_k = self.kvtab[(ly, j)]
            kv_ = [float(z(k[c] * inv_s_k[c])) for c in range(HD)]
            a = f32(0.0)
            for e in v:
                a = abs(e) if abs(e) > a else a
            if float(a) == 0:
                vv, s_v = [0.0] * HD, f32(1.0)
            else:
                kq = z(f32(127.0) * recip(a))
                vv, s_v = [float(z(e * kq)) for e in v], z(a * self.c_127)
            svv = float(z(s_v * inv_sigma))
            kvals += kv_
            vvals += vv
            svals.append(svv)
            sv = self.quantise("sv_quant", [svv], 0)[0]
            kc = self.quantise("k_quant", kv_, 0)
            vc = self.quantise("v_quant", vv, 0)
            word.append([sv] + kc + vc)
            qrows.append((qs, s_k))
        self._note("k_quant", kvals)
        self._note("v_quant", vvals)
        self._note("sv_quant", svals)
        drop = self.d.drop_append == (s, ly)
        self.kv.append(ly, [[0] * (1 + 2 * HD) for _ in range(KV)] if drop else word)
        cache = self.kv.tokens(ly)
        # queries: fold s_k, one scale per frame, kappa
        out = [f32(0.0)] * (cfg.N_HEADS * HD)
        qcodes, qvals = [], []
        for j, (qs, s_k) in enumerate(qrows):
            qp = [[z(q[c] * s_k[c]) for c in range(HD)] for q in qs]
            a = f32(0.0)
            for row in qp:
                for e in row:
                    a = abs(e) if abs(e) > a else a
            if float(a) == 0:
                vals, s_q = [[0.0] * HD for _ in qs], f32(1.0)
            else:
                kq = z(f32(127.0) * recip(a))
                vals, s_q = [[float(z(e * kq)) for e in row] for row in qp], z(a * self.c_127)
            qv = [self.quantise("q_quant", row, 0) for row in vals]
            qcodes.append(qv)
            qvals += [t for row in vals for t in row]
            kappa = z(s_q * self.kappa_c)
            kqf, kf = self.kappa_fixed(kappa)
            sigma = self.kvtab[(ly, j)][0]
            for g in range(GQ):
                xs = [sum(qv[g][c] * tok[j][1 + c] for c in range(HD)) * kqf for tok in cache]
                mx = max(xs)
                acc = [0] * HD
                den = 0
                for x, tok in zip(xs, cache, strict=True):
                    w = self.weight(mx - x, kf)
                    den += w
                    ws = w * tok[j][0]
                    for c in range(HD):
                        acc[c] += ws * tok[j][1 + HD + c]
                t = z(sigma * recip(i2f(den)))
                for c in range(HD):
                    out[(j * GQ + g) * HD + c] = z(i2f(acc[c]) * t)
        self._note("q_quant", qvals)
        self.taps["q_codes"] = qcodes
        codes, zp, sx = self.act_quant("o_in_quant", out)
        self.taps["o_in_codes"] = codes
        o = self.linear("o", ly, codes, zp, sx)
        x2 = [z(a + b) for a, b in zip(h, o, strict=True)]
        codes, zp, sx = self.act_quant("mlp_in_quant", self.rmsnorm(x2, self.gain[2 * ly + 1]))
        self.taps["mlp_in_codes"] = codes
        gu = self.linear("gu", ly, codes, zp, sx)
        act = []
        for i in range(cfg.D_FF):
            g, u = gu[2 * i], gu[2 * i + 1]
            act.append(z(z(g * self.sigmoid(g)) * u))
        if cfg.p.get("HAD") and cfg.p.get("HADQ") and not self.d.no_had:
            codes, zp, sx = self.hadq_quant(act, self.hq_f[ly])
        else:
            if cfg.p.get("HAD") and not self.d.no_had:
                act = self.hadamard(act)
            codes, zp, sx = self.act_quant("down_in_quant", act)
        self.taps["down_in_codes"] = codes
        dn = self.linear("down", ly, codes, zp, sx)
        return [z(a + b) for a, b in zip(x2, dn, strict=True)]

    def embed(self, tok: int) -> list:
        m, e, codes = self.emb[tok]
        t = z(f32(math.ldexp(float(m), -e)))
        return [z(f32(c) * t) for c in codes]

    def head(self, h: list) -> tuple[int, list]:
        x = self.rmsnorm(h, self.gain[2 * self.cfg.L])
        codes, zp, sx = self.act_quant("head_in_quant", x)
        self.head_codes = codes
        logits = self.lm_head(codes, zp, sx)
        best, key, second, key2 = 0, -1, 0, -1
        for i, v in enumerate(logits):               # C30: integer key of the bits
            b = bits(v)
            if (b >> 23) & 0xFF == 255 and b & 0x7FFFFF:
                raise FloatingPointError("status 3: NaN logit")
            k = (0xFFFFFFFF - b) if b >> 31 else (b | 0x80000000)
            if k > key:
                second, key2 = best, key
                best, key = i, k
            elif k > key2:
                second, key2 = i, k
        self.top2 = (best, second)
        return best, logits

    # .. a call ...........................................................................

    def run(self, state: dict, steps: int) -> dict:
        """Decode ``steps`` steps from a prompt state; the probes (arrays), the K/V read
        back after the call, the logits and the quantisers' values."""
        cfg = self.cfg
        L, D, KV, HD, GQ = cfg.L, cfg.D_MODEL, cfg.N_KV, cfg.HEAD_DIM, cfg.G_Q
        hist = words_from_state(state)
        n_prompt = hist.shape[1]
        self.kv = (ImageKV(self.images, cfg, n_prompt, self.d) if HD % 32 == 0
                   else LogicalKV(hist, KV, self.d))
        pos0, tok = int(state["position"]), int(state["token"])
        u8, sl = np.uint8, (steps, L)
        pr = {"block_in": np.zeros((steps, L + 1, D), np.float32),
              "k_new": np.zeros((*sl, KV, HD), np.int8), "v_new": np.zeros((*sl, KV, HD), np.int8),
              "sv_new": np.zeros((*sl, KV), np.uint16),
              "token": np.zeros(steps, np.int32), "token_fed": np.zeros(steps, np.int32),
              "head_codes": np.zeros((steps, D), u8), "head_z": np.zeros(steps, u8),
              "top2_values": np.zeros((steps, 2), np.float32),
              "top2_ids": np.zeros((steps, 2), np.int32),
              "attn_in_codes": np.zeros((*sl, D), u8), "attn_in_z": np.zeros(sl, u8),
              "q_codes": np.zeros((*sl, KV, GQ, HD), np.int8),
              "o_in_codes": np.zeros((*sl, cfg.N_HEADS, HD), u8), "o_in_z": np.zeros(sl, u8),
              "mlp_in_codes": np.zeros((*sl, D), u8), "mlp_in_z": np.zeros(sl, u8),
              "down_in_codes": np.zeros((*sl, cfg.D_FF), u8), "down_in_z": np.zeros(sl, u8)}
        vshape = {"attn_in_quant": (D,), "o_in_quant": (cfg.N_HEADS, HD), "mlp_in_quant": (D,),
                  "down_in_quant": (cfg.D_FF,), "q_quant": (KV, GQ, HD), "k_quant": (KV, HD),
                  "v_quant": (KV, HD), "sv_quant": (KV,)}
        for q, shp in vshape.items():
            pr[f"{q}_values"] = np.zeros((*sl, *shp), np.float64)
        pr["head_in_quant_values"] = np.zeros((steps, D), np.float64)
        logits_all = np.zeros((steps, cfg.VOCAB), np.float32)
        for s in range(steps):
            self.step = s
            if self.d.forced is not None:           # forced mode: forced[s] at every step, step 0 included (tok0 ignored, 2.1)
                tok = int(self.d.forced[s])
            pr["token_fed"][s] = tok
            h = self.embed(tok)
            pr["block_in"][s, 0] = h
            for ly in range(L):
                self.taps, self.values, self.zs = {}, {}, {}
                h = self.layer(ly, h, pos0 + s, s)
                pr["block_in"][s, ly + 1] = h
                for name, v in self.taps.items():
                    pr[name][s, ly] = np.asarray(v).reshape(pr[name][s, ly].shape)
                for site in ("attn_in", "o_in", "mlp_in", "down_in"):
                    pr[f"{site}_z"][s, ly] = self.zs[f"{site}_quant"]
                for q, shp in vshape.items():
                    pr[f"{q}_values"][s, ly] = np.asarray(self.values[q][0]).reshape(shp)
            self._ly = None
            self.values, self.zs = {}, {}
            tok, logits = self.head(h)
            pr["token"][s] = tok
            pr["head_codes"][s] = self.head_codes
            pr["head_z"][s] = self.zs["head_in_quant"]
            pr["head_in_quant_values"][s] = self.values["head_in_quant"][0]
            pr["top2_ids"][s] = self.top2
            pr["top2_values"][s] = [logits[i] for i in self.top2]
            logits_all[s] = logits
        for s in range(steps):                    # the appends, read back after the call
            for ly in range(L):
                w = np.asarray(self.kv.readback(ly, n_prompt + s), dtype=np.int64)
                pr["sv_new"][s, ly] = w[:, 0]
                pr["k_new"][s, ly] = w[:, 1:1 + HD]
                pr["v_new"][s, ly] = w[:, 1 + HD:]
        after = np.asarray([[self.kv.readback(ly, t) for t in range(n_prompt)]
                            for ly in range(L)], dtype=np.int64).reshape(hist.shape)
        guards = {"kv_scales": after[..., 0].astype(np.uint16),
                  "kv_keys": after[..., 1:1 + HD].astype(np.int8),
                  "kv_values": after[..., 1 + HD:].astype(np.int8)}
        if self.d.corrupt_prompt:
            guards["kv_keys"].reshape(-1).view(np.uint8)[7] ^= 1
        self.step = steps
        return {"probes": pr, "guards": guards, "logits": logits_all}

    def rule_vectors(self, manifest, how: str = "datapath") -> dict:
        """The kernel's rule-vector mode (docs/system-check.md, "The rounding rule"): per
        declared quantiser, the standard vector of exact halves driven at zero point 0
        through this kernel's own quantiser datapath (:meth:`quantise`, its rounding unit
        and its clamps), once per layer instance, after the call (step-gated defects
        active). ``how = "model"`` instead computes the codes from the declared rule, as a
        kernel that reports its rule without running it would (what the check cannot
        see)."""
        from agentsparse.bridge.system import rules

        out = {}
        layered = manifest.quantisers.keys() - {"head_in_quant"}
        for q in manifest.quantisers.values():
            v = rules.standard_vector(q)
            insts = range(self.cfg.L) if q.name in layered else [None]
            vs, cs = [], []
            for ly in insts:
                self._ly = ly
                if how == "model":
                    c = rules.reference(v, q.rounding, 0, q.lo, q.hi)
                else:
                    c = np.asarray(self.quantise(q.name, [float(x) for x in v], 0))
                vs.append(v)
                cs.append(np.asarray(c, dtype=np.int64))
            out[q.name] = (np.concatenate(vs), np.concatenate(cs))
        self._ly = None
        return out


def words_from_state(state: dict) -> np.ndarray:
    """The prompt's K/V history as words ``[L, n, N_KV, 1 + 2 HD]`` (``[sv, k, v]``)."""
    sv = np.asarray(state["history.sv_new"], dtype=np.int64)
    k = np.asarray(state["history.k_new"], dtype=np.int64)
    v = np.asarray(state["history.v_new"], dtype=np.int64)
    return np.concatenate([sv[..., None], k, v], axis=-1)


def write_run(images: dict, cfg, bits_act: int, m, state_file: Path, steps: int,
              out: Path, defects: Defects | None = None, taps: bool = True,
              rule_vectors: str | None = "datapath", declare_forced: bool = True,
              rule_source: str | None = None) -> Path:
    """Run the stand-in from a prompt state file and write the run directory ``out``.
    ``rule_vectors``: ``"datapath"`` (the kernel's rule-vector mode on its own quantiser
    datapath), ``"model"`` (codes from the declared rule) or ``None``; ``rule_source``:
    what run.json declares (default: how they were made; a defect may declare
    ``"datapath"`` for vectors made from the rule, which the check cannot tell). A forced-token run
    is declared in run.json (``forced_tokens = "all"``) unless ``declare_forced`` is
    False. ``taps = False``: level 1 (block inputs, appends, tokens, head probes)."""
    from agentsparse.bridge.system import rundir

    state = rundir.read_prompt_state(state_file)
    if cfg.HEAD_DIM % 32 == 0:                    # the host packs the K/V tails
        import dk_pack

        hist = words_from_state(state)
        images = {**images, **dk_pack.pack_kv(hist, cfg, hist.shape[1] + steps,
                                                images["kvtab"])}
    k = StandIn(images, cfg, bits_act, defects)
    res = k.run(state, steps)
    probes = res["probes"]
    if not taps:
        keep = {p.name for p in m.probes if not p.optional} | {"head_codes", "head_z"}
        probes = {n: a for n, a in probes.items() if n in keep}
    d = k.d
    forced = "all" if d.forced is not None and declare_forced else None
    path = rundir.write(out, m, executor="emulator", steps=steps, probes=probes,
                        prompt_state=state_file, guards_after=res["guards"],
                        kernel={"name": f"dk-standin-{cfg.name}" + ("-a4" if bits_act == 4
                                                                    else ""),
                                "sha256": rundir.sha256_file(Path(__file__))},
                        prompt_source="dk_emu prefill of a seeded prompt",
                        workload=f"{Path(out).parent.name}/{Path(out).name}",
                        rule_vectors=k.rule_vectors(m, rule_vectors) if rule_vectors else None,
                        rule_vectors_source=rule_source or rule_vectors,
                        forced_tokens=forced)
    np.savez(Path(out) / "log" / "standin.npz", logits=res["logits"])
    return path


__all__ = ["Defects", "StandIn", "write_run"]
