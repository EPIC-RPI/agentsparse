"""Golden model of d_hadq and d_hadqf: the online Hadamard transform of the down
projection's input (kernel contract 6.1 ``had``) in fixed point, integer-exact.

Both tasks read d_had's input (S7 ``mq``: float32 lanes of the SwiGLU output, the same
framing, stub and status rules) and run the same integer transform:

1. **float -> fixed.** Each element ``x`` (binary32; a subnormal is 0, as everywhere in the
   kernel) becomes ``q = sat_W(rha(x * 2^F))``: ``rha`` rounds half away from zero (on the
   magnitude, so that the shift needs no sticky bit), ``sat_W`` clamps to the ``HQ_W``-bit
   two's-complement range and sets the frame's sticky flag. ``F``: ``HQ_MODE`` 0 (static)
   takes the command's ``arg0[7:0]`` as a signed byte; ``HQ_MODE`` 1 (block) takes
   ``F = HQ_W + 125 - e_max``, ``e_max`` the largest biased exponent of the frame's nonzero
   elements (0 when none), so that the largest element lands in ``[2^(W-2), 2^(W-1)]``
   (only a round-up to ``2^(W-1)`` saturates, by one unit).
2. **The butterflies.** Stages ``s = 0 .. k - 1`` (``n = 2^k``), step ``2^s``, in the
   kernel's order: ``(a, b) -> (a + b, a - b)``, exact integers; when bit ``s`` of
   ``HQ_SHIFT`` is set both results are floored by one bit (``>> 1``). With ``HQ_SHIFT = 0``
   (full growth) the transform is exact: ``y = H q``. ``Fq = F + popcount(HQ_SHIFT &
   (n - 1))`` is then ``y``'s fraction bits: ``y * 2^-Fq * had_inv(n)`` is the transform.
3. **Out.** d_hadq (fused, ``HQ_OUT`` 0): the quantiser of the kernel's ``act_quant``
   (site 3, ``down_in``) on ``y`` directly, its codes and frames in d_quant's formats (S8
   ``xq``, S9 ``xs``, S30 ``pr_tap``); see ``fused_codes`` for the definition.
   d_hadqf (``HQ_OUT`` 1): the S38 float stream d_quant reads today,
   ``mh_i = fmul(i2f_scaled(y_i, Fq), had_inv(n))``.

The scale and the normalisation do not enter the codes: they are a ratio of integers to
the range. They enter only the per-token scale ``s_x``.
"""

from __future__ import annotations

import numpy as np

import dk_elem as D
import dkv_had as H
import dkv_pack as P

f32 = np.float32
UNIT_HADQ, UNIT_HADQF = 4, 24  # d_hadq answers as d_quant (it replaces it); 24 provisional
TB_HADQ = 23  # the C testbench's dispatch id of d_hadq (gen_vectors meta "task")
OP_HADQ = 1
SITE = 3  # down_in: the xq header's and xs word's site
RCP = {255: 0x3B808081, 15: 0x3D888889}  # f32(1/255), f32(1/15): d_quant's constants


def stage_widths(p: dict) -> list[int]:
    """Bits of the values after each stage ``s`` (index ``s + 1``; index 0: the input)."""
    w = [p["HQ_W"]]
    for s in range(p["HAD_LOG_N"]):
        w.append(w[-1] + 1 - ((p["HQ_SHIFT"] >> s) & 1))
    return w


def to_fixed(u: np.ndarray, f: int, w: int) -> tuple[np.ndarray, bool]:
    """Binary32 bits ``u`` (finite) to ``q = sat_W(rha(x * 2^f))`` and the saturation flag.
    ``x = (2^23 + m) 2^(e - 150)``: ``k = e - 150 + f``; ``k >= 0`` shifts the significand
    left, ``k < 0`` right by ``r = -k`` with half away from zero: ``(sig + 2^(r-1)) >> r``."""
    u = np.asarray(u, dtype=np.uint64)
    e = ((u >> 23) & 0xFF).astype(np.int64)
    sig = np.where(e == 0, 0, (u & 0x7FFFFF) | (1 << 23)).astype(np.int64)
    k = e - 150 + f
    left = sig << np.clip(k, 0, 38)
    r = np.clip(-k, 1, 26)
    right = (sig + (np.int64(1) << (r - 1))) >> r
    mag = np.where(k >= 0, left, right)
    q = np.where((u >> 31) == 1, -mag, mag)
    lo, hi = -(1 << (w - 1)), (1 << (w - 1)) - 1
    sat = bool(np.any((q < lo) | (q > hi)))
    return np.clip(q, lo, hi).astype(np.int64), sat


def scale_exp(u: np.ndarray, fbyte: int, p: dict) -> int:
    """``F``: static, the command's byte ``fbyte`` as a signed byte (d_hadq: ``arg0[15:8]``;
    d_hadqf: ``arg0[7:0]``); block, ``HQ_W + 125 - e_max``."""
    if p["HQ_MODE"] == 0:
        a = fbyte & 0xFF
        return a - 256 if a >= 128 else a
    e = (np.asarray(u, dtype=np.uint64) >> 23) & 0xFF
    return p["HQ_W"] + 125 - int(e.max()) if np.any(e) else 0


def butterflies(q: np.ndarray, shift: int) -> np.ndarray:
    """The kernel's stage order on integers; stage ``s`` floors by one bit when bit ``s``
    of ``shift`` is set (numpy's ``>>`` on int64 floors)."""
    x = np.asarray(q, dtype=np.int64).copy()
    n = len(x)
    for s in range(n.bit_length() - 1):
        step = 1 << s
        y = x.reshape(n // (2 * step), 2, step)
        a, b = y[:, 0, :], y[:, 1, :]
        x = np.stack([a + b, a - b], axis=1).reshape(n)
        if (shift >> s) & 1:
            x = x >> 1
    return x


def fq_of(f: int, n: int, p: dict) -> int:
    return f + bin(p["HQ_SHIFT"] & (n - 1)).count("1")


def i2f_scaled(y: int, fq: int) -> tuple[int, bool]:
    """``y * 2^-fq`` as binary32: ``y`` rounded to 24 bits (nearest even: ``i2f``), then its
    exponent lowered by ``fq``: below 2^-126 the zero of its sign (a flush; no subnormal
    rounding), above the range infinity (non-finite: status 3). 0 is +0."""
    if y == 0:
        return 0, False
    b = int(np.float32(np.float64(y)).view(np.uint32))  # exact below 2^53: one rounding
    e = ((b >> 23) & 0xFF) - fq
    if e < 1:
        return b & 0x80000000, False
    if e > 254:
        return (b & 0x80000000) | 0x7F800000, True
    return (b & 0x807FFFFF) | (e << 23), False


def rnd(v: int, k: int, defect: bool = False) -> int:
    """``floor(v / 2^k + 1/2)`` (half up); the planted defect (``DEFECT = 6``) floors."""
    return v >> k if defect else (v + (1 << (k - 1))) >> k


def fused_codes(y: np.ndarray, qmax: int, p: dict,
                defect: bool = False) -> tuple[list[int], int, int, int]:
    """The quantiser on the integers ``y`` (kernel contract 6.1 ``act_quant``, its range
    rule C17): ``lo = min(min y, 0)``, ``hi = max(max y, 0)``, ``R = hi - lo``. ``R = 0``:
    codes 0, ``z = 0``, ``s = 0``. Else ``L = bitlength(R)``, ``K = L + HQ_MQ``, the
    reciprocal ``M = floor(qmax 2^K / R + 1/2)`` (``qmax 2^MQ < M <= 2 qmax 2^MQ``), ``z =
    clamp(rnd(-lo M), 0, qmax)``, ``code = clamp(rnd(y M) + z, 0, qmax)``, ``rnd(v) =
    floor(v / 2^K + 1/2)``: the kernel's ``rne(x * inv) + z`` with ``inv = qmax / rg`` as the
    integer ``M / 2^K``. Returns ``(codes, z, R, M)``. ``defect``: the planted negative
    control's floor in place of ``rnd`` (``DEFECT = 6`` is in the hardware only)."""
    yi = [int(v) for v in y]
    lo, hi = min(min(yi), 0), max(max(yi), 0)
    r = hi - lo
    if r == 0:
        return [0] * len(yi), 0, 0, 0
    k = r.bit_length() + p["HQ_MQ"]
    m = ((qmax << (k + 1)) // r + 1) >> 1
    z = min(max(rnd(-lo * m, k), 0), qmax)
    return [min(max(rnd(v * m, k, defect) + z, 0), qmax) for v in yi], z, r, m


def _frame(c, inp, run, p, nmin):
    """The shared head of both tasks: ``(status, words)``; status None means run the data."""
    w_e, n = p["W_E"], c.arg1
    xw = inp.frame("mq", 32 * w_e)
    if c.flags & D.FLAG_VOID:
        return D.ST_OK, xw
    if not D._pow2(n) or not nmin <= n <= p["HAD_NMAX"]:
        return D.ST_REFUSED, xw
    if D.stub_in(xw, D.nwords(n, w_e), "mq", w_e):
        return D.ST_FRAME, xw
    return None, xw


def transform(xw: list[int], c: D.Cmd, p: dict,
              fbyte: int) -> tuple[np.ndarray | None, int, bool]:
    """``(y, Fq, sat)``; ``y`` None when an input is non-finite (status 3)."""
    n, w_e = c.arg1, p["W_E"]
    u = np.array([(w >> (32 * lane)) & 0xFFFFFFFF for w in xw for lane in range(w_e)][:n],
                 dtype=np.uint64)
    if np.any(((u >> 23) & 0xFF) == 255):
        return None, 0, False
    f = scale_exp(u, fbyte, p)
    q, sat = to_fixed(u, f, p["HQ_W"])
    return butterflies(q, p["HQ_SHIFT"]), fq_of(f, n, p), sat


def is_fused(c: D.Cmd) -> bool:
    """A QUANT of d_hadq's fused site: ``arg0[7:0] = 3`` and ``arg0[31:16] = 0`` (``arg0[15:8]``
    is the static F). Every other QUANT is d_quant's, bit for bit (``D.quant_job``)."""
    return c.opcode == OP_HADQ and (c.arg0 & 0xFF) == SITE and (c.arg0 >> 16) == 0


def hadq_task(cmds, streams, p) -> D.Run:
    """d_hadq: d_quant with its site 3 (``down_in``) replaced by the fixed-point Hadamard
    and the fused quantiser. Ports: d_quant's, with S7 ``mq`` (d_swiglu's output) in place
    of S38 ``mh``. Per QUANT command: sites 0, 1, 2, 4 (and any arg0 that is not the fused
    site's) exactly as d_quant (``D.quant_job``); site 3 (``is_fused``: arg0 = 3 | F << 8)
    reads n elements of ``mq`` (n a power of two in [max(2 W_E, 64), HAD_NMAX]) and writes
    the S8 frame on ``xq``, the S9 word on ``xs``, the frame again on ``pr_tap`` with PROBE,
    for ``had(x)``. Every error of the fused site is known before the header: the stubs
    (d_quant's). Its done token's value is 1 when an input saturated (status 0 only)."""
    w_e = p["W_E"]

    def job(c, inp, run):
        if not is_fused(c):
            return D.quant_job(c, inp, run, p)
        a4 = bool(c.flags & D.FLAG_A4)

        def stubs(st):
            sx = D.xq_stub(SITE, a4)
            run.put("xq", [sx])
            run.put("xs", [D.stub("xs", w_e)])
            if c.flags & D.FLAG_PROBE:
                run.put("pr_tap", [sx])
            return st, 0, True

        st, xw = _frame(c, inp, run, p, max(2 * w_e, 64))
        if st is not None:
            return stubs(st)
        y, fq, sat = transform(xw, c, p, c.arg0 >> 8)
        if y is None:
            return stubs(D.ST_NONFINITE)
        qmax = 15 if a4 else 255
        codes, z, r, _ = fused_codes(y, qmax, p)
        sb = 0
        if r:
            t, nf = i2f_scaled(r, fq)
            rg, nf2 = D.fmul(t, int(D.bits(H.had_inv(c.arg1))))
            sb, nf3 = D.fmul(rg, RCP[qmax])
            if nf or nf2 or nf3:
                return stubs(D.ST_NONFINITE)
        xq = P.xq_words(codes, z, site=SITE, a4=a4, s_x_bits=sb)
        words = [w | (int(k == len(xq) - 1) << 256) for k, w in enumerate(xq)]
        run.put("xq", words)
        run.put("xs", [sb | z << 32 | SITE << 40])
        if c.flags & D.FLAG_PROBE:
            run.put("pr_tap", words)
        return D.ST_OK, int(sat), True

    return D._loop("d_hadq", cmds, streams, ["xq", "xs", "pr_tap"], job)


def hadqf_task(cmds, streams, p) -> D.Run:
    """d_hadqf: d_had's commands and streams (S7 in, S38 out), the transform in fixed point:
    ``mh_i = fmul(i2f_scaled(y_i, Fq), had_inv(n))`` (``D.fmul``: ``ftz(a * b)``). A
    non-finite input or output: the frame keeps its length, its final word is the stub
    word, the others undefined (status 3, as d_had). Value: the saturation flag."""
    w_e = p["W_E"]

    def job(c, inp, run):
        if c.opcode != OP_HADQ:
            return D.ST_REFUSED, 0, True
        st, xw = _frame(c, inp, run, p, 2 * w_e)
        if st is not None:
            run.put("mh", [D.stub("mh", w_e)])
            return st, 0, True
        n = c.arg1
        nw = D.nwords(n, w_e)
        y, fq, sat = transform(xw, c, p, c.arg0)
        cn = int(D.bits(H.had_inv(n)))
        out, bad = [], y is None
        for v in ([] if bad else y):
            t, nf = i2f_scaled(int(v), fq)
            o, nf2 = D.fmul(t, cn)
            bad = bad or nf or nf2
            out.append(o)
        if bad:
            run.put("mh", D.open_words(np.zeros((nw - 1) * w_e, f32), w_e), False)
            run.put("mh", [D.stub("mh", w_e)])
            return D.ST_NONFINITE, 0, True
        run.put("mh", D.vec_words(D.floats(np.array(out, dtype=np.uint32)), w_e))
        return D.ST_OK, int(sat), True

    return D._loop("d_hadqf", cmds, streams, ["mh"], job)
