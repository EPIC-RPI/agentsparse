"""Golden model of the decode kernel's element tasks (contract.md sections 1 to 6).

The arithmetic is the kernel emulator's, vendored verbatim (``dkv_fp``, ``dkv_emu``,
``dkv_pack``; drift test ``model/test_dk_vendor.py``). This file adds only what the
emulator does not define and the hardware needs:

- the stream words: command (S1), done token (S2), vector words of ``W_E`` f32 lanes
  with a ``last`` bit above them (S4 to S7, S12 to S16 at ``W_E = 16``), ``xq`` (S8),
  ``xs`` (S9), ``acc`` (S11), ``pr_tok`` (S32);
- one task function per hardware task, mapping a command list and its input streams to
  the output streams and done tokens the task must produce (``<task>_task``);
- small functions mirroring the hardware's own float pieces (``fmul``, ``ldexp_ftz``,
  ``f32_key``, ``sig_index``, ``isqrt_floor``) and the emulator's methods that are not
  free functions (``rmsnorm``, ``add``, ``act_codes``), whose source the drift test checks.

Frames (the kernel's rule, contract 3.9 with ``model/dk_graph.py`` as its definition): a
command moves the same frames whatever its status. Every input frame its opcode names is
read up to and including its word with ``last``, never to a count alone (``_In.frame``);
every output frame its opcode names is written and ends with ``last``. S9 ``xs`` and S32
``pr_tok`` are one word a command and carry no ``last``.

**A stub** is a frame whose last word carries the stub mark, whatever its length (3.9
point 9), or a marked one-word stream's word: a vector word with every data bit 1 and
``last`` (``stub``), an S11 row with ``last`` and bit 127, S9 bit 63, S32 bit 255, the S8
header with ``n = 0`` and ``last``. **Every output frame of a command whose status is not 0
is a stub** (the model's rule), and so is a void command's:

- a task that knows its status before its first output word writes the one-word stub;
- a streaming task that has already written words ends its frame with the marked word:
  at the input word that carried an early ``last``, else in place of the count's final
  word (a late ``last``, a marked last input word, a non-finite result). The words before
  it are what the task computed; after a non-finite result they are not defined
  (``care`` False).

Status codes, in the kernel's precedence 7, 8, 3:

- 7 a refused command (a count or site outside the range): its input frames are read to
  ``last`` and dropped; an opcode the task does not have reads and writes nothing (no
  frame can be named for it), nor does a SCALE whose destination names no stream;
- 8 a stub input: a frame whose length is not the count's (an early or a late ``last``)
  or whose last word is marked, a marked ``xs``, or state that is not valid (d_state);
  the task does no work with the data;
- 3 a non-finite float at the stage;
- a **void** command (S1 flag 16, the error path after a refusal, K 3.9 point 5) reads its
  input frames, does no work, writes the stubs and answers 0; d_state's LOAD or ADD then
  leaves the state invalid (point 4).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import dkv_emu as E
import dkv_fp as F
import dkv_pack as P
import dkv_had as H
import numpy as np

f32 = np.float32

# .. command and done words (kernel contract 3.2, S1 and S2) ................................

OP_END = 0xFF
PH_END = 15
FLAG_PROBE, FLAG_A4, FLAG_VOID = 1, 2, 16
ST_OK, ST_NONFINITE, ST_REFUSED, ST_FRAME = 0, 3, 7, 8
UNIT = {"d_state": 2, "d_norm": 3, "d_quant": 4, "d_rscale": 7, "d_rope": 8,
        "d_swiglu": 15, "d_argmax": 16, "d_had": 20}
OPC = {"d_state": {"LOAD": 1, "EMIT": 2, "ADD": 3}, "d_norm": {"NORM": 1},
       "d_quant": {"QUANT": 1}, "d_rscale": {"SCALE": 1}, "d_rope": {"ROPE": 1},
       "d_swiglu": {"SWIGLU": 1}, "d_argmax": {"ARGMAX": 1}, "d_had": {"HAD": 1}}
#: d_quant: the input stream of each site (S5 nq for 0, 2, 4; S6 aq for 1; S38 mh for 3,
#: d_had's output since the kernel's A2 revision; S7 mq before it)
SITE_STREAM = {0: "nq", 1: "aq", 2: "nq", 3: "mh", 4: "nq"}
#: d_rscale: the output stream of each destination (arg0 of SCALE)
DEST_STREAM = {0: "y_qkv", 1: "y_res", 2: "y_gu", 3: "y_logit"}
LEN_MAX = 1 << 24  # longest count a streaming task accepts


def cmd_word(opcode: int, *, phase: int = 1, layer: int = 0, flags: int = 0, step: int = 0,
             arg0: int = 0, arg1: int = 0) -> int:
    """S1: ``[7:0] opcode, [15:8] phase, [23:16] layer, [31:24] flags, [63:32] step,
    [95:64] arg0, [127:96] arg1``."""
    return ((opcode & 0xFF) | (phase & 0xFF) << 8 | (layer & 0xFF) << 16 | (flags & 0xFF) << 24
            | (step & 0xFFFFFFFF) << 32 | (arg0 & 0xFFFFFFFF) << 64
            | (arg1 & 0xFFFFFFFF) << 96)


@dataclass(frozen=True)
class Cmd:
    opcode: int
    phase: int
    layer: int
    flags: int
    step: int
    arg0: int
    arg1: int


def cmd_fields(w: int) -> Cmd:
    return Cmd(w & 0xFF, w >> 8 & 0xFF, w >> 16 & 0xFF, w >> 24 & 0xFF, w >> 32 & 0xFFFFFFFF,
               w >> 64 & 0xFFFFFFFF, w >> 96 & 0xFFFFFFFF)


def done_word(c: Cmd, unit: int, status: int, value: int = 0) -> int:
    """S2: ``[63:0] value, [71:64] unit, [79:72] status, [87:80] phase, [95:88] layer,
    [103:96] inst`` (0). The END token: phase 15, layer 0 (counter index 0), value the
    number of commands the task executed before END."""
    return ((value & (2**64 - 1)) | unit << 64 | status << 72 | c.phase << 80 | c.layer << 88)


# .. float bits and vector words ..........................................................


def bits(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).view(np.uint32)


def floats(u) -> np.ndarray:
    return np.asarray(u, dtype=np.uint32).view(np.float32)


def vec_words(x, w_e: int) -> list[int]:
    """A vector as words of ``w_e`` f32 lanes: element ``i`` at bits ``32 (i % w_e)`` of word
    ``i // w_e``, the last word padded with ``+0.0``, ``last`` at bit ``32 w_e`` of the final
    word (kernel contract 3.2 at ``W_E = 16``)."""
    b = bits(np.asarray(x, dtype=np.float32)).astype(np.uint64)
    nw = max(1, -(-len(b) // w_e))
    b = np.concatenate([b, np.zeros(nw * w_e - len(b), dtype=np.uint64)])
    out = []
    for k in range(nw):
        v = 0
        for lane in range(w_e):
            v |= int(b[k * w_e + lane]) << (32 * lane)
        out.append(v | (int(k == nw - 1) << (32 * w_e)))
    return out


def vec_lanes(words: list[int], w_e: int, n: int) -> tuple[np.ndarray, bool]:
    """The first ``n`` lanes of ``words`` as float32, and whether the ``last`` bits frame
    them right (set on the final word only)."""
    lanes = [(w >> (32 * lane)) & 0xFFFFFFFF for w in words for lane in range(w_e)]
    last = [(w >> (32 * w_e)) & 1 for w in words]
    framed = all(b == (k == len(words) - 1) for k, b in enumerate(last))
    return floats(np.array(lanes[:n], dtype=np.uint32)), framed


def nwords(n: int, w_e: int) -> int:
    return -(-n // w_e)


# .. the hardware's own float pieces, mirrored ............................................


def _op(fn, a, b):
    with np.errstate(all="ignore"):
        r = fn(floats(np.uint32(a)), floats(np.uint32(b)))
    if not np.isfinite(r):
        return int(bits(r)), True
    return int(bits(F.ftz(r))), False


def fmul(a: int, b: int) -> tuple[int, bool]:
    """``ftz(a * b)`` of two binary32 bit patterns (an emulator op's multiply), and whether
    the product is non-finite (status 3)."""
    return _op(np.multiply, a, b)


def fadd(a: int, b: int) -> tuple[int, bool]:
    """``ftz(a + b)`` and the non-finite flag."""
    return _op(np.add, a, b)


def fsub(a: int, b: int) -> tuple[int, bool]:
    """``ftz(a - b)`` and the non-finite flag."""
    return _op(np.subtract, a, b)


def ldexp_ftz(s: int, e: int) -> tuple[int, bool]:
    """``row_scale``'s factor ``t = ftz(ldexp(s_x, -e))`` for one row (``dkv_emu.row_scale``)
    and whether it is infinite (status 3)."""
    with np.errstate(over="ignore"):
        t = np.ldexp(floats(np.array([s], dtype=np.uint32)), -np.int32(e))
    if not np.isfinite(t[0]):
        return int(bits(t)[0]), True
    return int(bits(F.ftz(t))[0]), False


def f32_key(u: int) -> int:
    """The monotonic integer key of binary32 bits that ``dkv_emu.argmax_c30`` ranks by."""
    return 0xFFFFFFFF - u if u >> 31 else u | 0x80000000


def sig_index(x: float) -> tuple[int, float]:
    """The table index ``i`` and fraction ``t`` that ``dkv_fp.sigmoid`` uses for an ``x`` in
    ``[-16, 16)``: ``u = (x + 16) * 32``, ``i = min(floor(u), 1023)``, ``t = u - i``."""
    xs = f32(x)
    u = F.ftz((xs + f32(-F.SIG_LO)) * f32(1 << F.SIG_SHIFT))
    i = min(int(np.floor(u)), F.SIG_N - 1)
    return i, float(F.ftz(u - f32(i)))


def isqrt_floor(n: int) -> int:
    """``floor(sqrt(n))``: the square-root step of ``dkv_fp.rsqrt`` (``math.isqrt``)."""
    return math.isqrt(n)


def rsqrt_quotient(n: int) -> int:
    """``floor(2^80 / n)``: the division step of ``dkv_fp.rsqrt`` (``s = 40``)."""
    return (1 << 80) // n


# .. the emulator's methods that are not free functions (dk_emu.DkEmulator) ..................


def rmsnorm(x: np.ndarray, g: np.ndarray, eps: np.float32) -> np.ndarray:
    """``DkEmulator.rmsnorm`` with ``self.D = len(x)`` and ``f32(RMS_EPS) = eps``:
    ``ms = sum_sq * f32(1/D)``, ``r = rsqrt(ms + eps)``, ``y = (x * r) * g``."""
    ms = F.ftz(E.sum_sq(x) * x.dtype.type(1.0 / len(x)))
    r = F.rsqrt(F.ftz(ms + eps))
    return F.ftz(F.ftz(x * x.dtype.type(r)) * g)


def add(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``DkEmulator.add``: the residual add ``ftz(a + b)``."""
    return F.ftz(a + b)


def act_codes(x: np.ndarray, nbits: int) -> tuple[np.ndarray, int, np.float32]:
    """``DkEmulator._act`` under the manifest's rule (``half_even``, ``qmin = 0``, ``qmax =
    2^b - 1``): codes ``clamp(rne(v) + z, 0, qmax)`` with ``(v, z, s)`` of
    ``dkv_emu.act_quant``."""
    v, z, s, _ = E.act_quant(x, nbits)
    qmax = (1 << nbits) - 1
    codes = np.clip(F.rne(np.asarray(v, dtype=np.float64)) + int(z), 0, qmax).astype(np.int64)
    return codes, int(z), f32(s)


def runner_up(logits: np.ndarray) -> tuple[int, int]:
    """``(id1, id2)``: the argmax of C30 and the runner-up, the best of the other ids under
    the same key and the same rule (the lower id on equal keys). This study's definition
    (S32 names ``top2`` and ``id2``; the emulator has no runner-up): the study's design log."""
    id1 = E.argmax_c30(logits)
    keys = [f32_key(int(u)) for u in bits(logits)]
    rest = [(k, -i) for i, k in enumerate(keys) if i != id1]
    k2, mi = max(rest)
    return id1, -mi


# .. task goldens .........................................................................


@dataclass
class Run:
    """The streams and done tokens one task call must produce; ``care[s][k]`` is False
    for a word whose value is not defined (after status 3): only its ``last`` bit counts.
    ``done_care[k]`` False: the done token's value field is not defined."""
    outputs: dict[str, list[int]] = field(default_factory=dict)
    care: dict[str, list[bool]] = field(default_factory=dict)
    done: list[int] = field(default_factory=list)
    done_care: list[bool] = field(default_factory=list)

    def put(self, name: str, words: list[int], ok: bool = True) -> None:
        self.outputs.setdefault(name, []).extend(words)
        self.care.setdefault(name, []).extend([ok] * len(words))


class _In:
    """Input streams consumed in order."""

    def __init__(self, streams: dict[str, list[int]]) -> None:
        self.s = {k: list(v) for k, v in streams.items()}
        self.pos = {k: 0 for k in streams}

    def take(self, name: str, n: int) -> list[int]:
        k = self.pos[name]
        if k + n > len(self.s[name]):
            raise ValueError(f"stream {name}: {n} words asked at {k}, {len(self.s[name])} given")
        self.pos[name] = k + n
        return self.s[name][k:k + n]

    def frame(self, name: str, last_bit: int) -> list[int]:
        """The words up to and including the first with ``last`` (a frame, read whole);
        the hardware would wait for ever without one, so that is an error of the case."""
        k = self.pos[name]
        words = self.s[name]
        while k < len(words) and not (words[k] >> last_bit) & 1:
            k += 1
        if k >= len(words):
            raise ValueError(f"stream {name}: no last word from {self.pos[name]} (a hang)")
        out, self.pos[name] = words[self.pos[name]:k + 1], k + 1
        return out

    def left(self) -> dict[str, int]:
        return {k: len(v) - self.pos[k] for k, v in self.s.items()}


def stub(stream: str, w_e: int) -> int:
    """The stub word of a stream (kernel contract 3.2, Stubs): on a one-word stream the word
    with its stub bit set and every other bit 0 (S9 ``xs`` bit 63, S32 ``pr_tok`` bit 255);
    on a framed vector stream one word with ``last`` and every data bit 1 (float lanes NaN:
    the mark of contract 3.9, point 9). S8 and S30: ``xq_stub``."""
    if stream == "xs":
        return 1 << 63
    if stream == "pr_tok":
        return 1 << 255
    return (1 << width(stream, w_e)) - 1


def xq_stub(site: int, a4: bool) -> int:
    """The S8 stub (and S30's): a header word with ``n = 0`` and ``last`` (kernel contract
    3.2; ``lin4`` answers it with 8): ``s_x`` and ``z`` 0, ``a4`` and ``site`` the command's
    (its low byte, as the hardware's site register), the magic."""
    return (int(a4) << 40 | (site & 0xFF) << 48 | 0x58510001 << 96 | 1 << 256)


def marked(words: list[int], stream: str, w_e: int) -> bool:
    """Whether a frame's last word carries the stub mark (kernel contract 3.9, point 9): a
    vector word with every lane ``0xFFFFFFFF``, an S11 ``acc`` row with bit 127."""
    w = words[-1]
    if stream == "acc":
        return bool(w >> 127 & 1)
    return w & ((1 << (32 * w_e)) - 1) == (1 << (32 * w_e)) - 1


def stub_in(words: list[int], count: int, stream: str, w_e: int) -> bool:
    """A stub input: a frame of another length than the count's, or with a marked last
    word (status 8 at its reader)."""
    return len(words) != count or marked(words, stream, w_e)


def open_words(x, w_e: int) -> list[int]:
    """``vec_words`` with ``last`` clear on every word: the words a streaming output wrote
    before an early ``last`` ended its input."""
    if len(x) == 0:
        return []
    m = ~(1 << (32 * w_e))
    return [w & m for w in vec_words(x, w_e)]


def _pow2(n: int) -> bool:
    return n > 0 and n & (n - 1) == 0


def _try(fn):
    try:
        return fn(), ST_OK
    except F.NonFinite:
        return None, ST_NONFINITE


def _loop(task: str, cmds: list[int], streams, outputs: list[str], job) -> Run:
    """The command loop every task runs: one done token per command; END closes the call
    with the count of commands before it."""
    run, inp, count = Run(), _In(streams), 0
    for s in outputs:
        run.outputs.setdefault(s, [])
        run.care.setdefault(s, [])
    for w in cmds:
        c = cmd_fields(w)
        if c.opcode == OP_END:
            run.done.append(done_word(c, UNIT[task], ST_OK, count))
            run.done_care.append(True)
            break
        count += 1
        status, value, value_ok = job(c, inp, run)
        run.done.append(done_word(c, UNIT[task], status, value))
        run.done_care.append(value_ok)
    left = {k: v for k, v in inp.left().items() if v}
    if left:
        raise ValueError(f"{task}: input words left unread {left}")
    return run


def norm_task(cmds, streams, p) -> Run:
    """d_norm: per NORM command (arg1 = n, a power of two in [16, D_MAX]) read ``h`` and
    ``gain`` (n elements each) and write ``nq = rmsnorm(h, gain)``."""
    w_e, eps = p["W_E"], floats(np.uint32(p["RMS_EPS_BITS"]))

    def job(c, inp, run):
        n = c.arg1
        if c.opcode != OPC["d_norm"]["NORM"]:
            return ST_REFUSED, 0, True
        hw, gw = inp.frame("h", 32 * w_e), inp.frame("gain", 32 * w_e)
        words = nwords(n, w_e)
        if c.flags & FLAG_VOID:
            run.put("nq", [stub("nq", w_e)])
            return ST_OK, 0, True
        if not _pow2(n) or not 16 <= n <= p["D_MAX"]:
            run.put("nq", [stub("nq", w_e)])
            return ST_REFUSED, 0, True
        if stub_in(hw, words, "h", w_e):  # pass 1 reads h whole before nq is written
            run.put("nq", [stub("nq", w_e)])
            return ST_FRAME, 0, True
        x, _ = vec_lanes(hw, w_e, n)
        gbad = stub_in(gw, words, "gain", w_e)
        # the factor is known before pass 2 writes: a non-finite one gives the one-word stub
        r, st = _try(lambda: F.rsqrt(F.ftz(F.ftz(E.sum_sq(x) * f32(1.0 / n)) + eps)))
        if r is None:
            run.put("nq", [stub("nq", w_e)])
            return (ST_FRAME if gbad else st), 0, True
        # pass 2 streams gain to nq: the words before the one that shows the frame is a
        # stub (an early last, or the count's final word), then the marked word
        j = min(len(gw), words) - 1 if gbad else words - 1
        g = np.ones(n, f32)
        g[:j * w_e], _ = vec_lanes(gw[:j], w_e, j * w_e)
        if not gbad:
            g, _ = vec_lanes(gw, w_e, n)
        y, st = _try(lambda: rmsnorm(x, g, eps))
        if gbad or st != ST_OK:
            y = y if y is not None else np.zeros(n, f32)
            run.put("nq", open_words(y[:j * w_e], w_e), st == ST_OK)
            run.put("nq", [stub("nq", w_e)])
            return (ST_FRAME if gbad else st), 0, True
        run.put("nq", vec_words(y, w_e))
        return ST_OK, 0, True

    return _loop("d_norm", cmds, streams, ["nq"], job)


def quant_job(c, inp, run, p) -> tuple[int, int, bool]:
    """One command of d_quant (``quant_task``): its frames into ``run``; ``(status, value,
    value_ok)``. d_hadq runs it for every site but its fused one."""
    w_e = p["W_E"]
    site, n = c.arg0, c.arg1
    if c.opcode != OPC["d_quant"]["QUANT"]:
        return ST_REFUSED, 0, True

    def stubs(status):
        st = xq_stub(site, bool(c.flags & FLAG_A4))
        run.put("xq", [st])
        run.put("xs", [stub("xs", w_e)])
        if c.flags & FLAG_PROBE:
            run.put("pr_tap", [st])
        return status, 0, True

    void = bool(c.flags & FLAG_VOID)
    if site > 4:  # names no input stream; its outputs are named all the same
        return stubs(ST_OK if void else ST_REFUSED)
    xw = inp.frame(SITE_STREAM[site], 32 * w_e)
    if void:
        return stubs(ST_OK)
    if n % 64 or not 64 <= n <= p["N_MAX"]:
        return stubs(ST_REFUSED)
    if stub_in(xw, nwords(n, w_e), SITE_STREAM[site], w_e):  # read whole first
        return stubs(ST_FRAME)
    a4 = bool(c.flags & FLAG_A4)
    x, fx = vec_lanes(xw, w_e, n)
    res, st = _try(lambda: act_codes(x, 4 if a4 else 8))
    if res is None:  # known from the range before the header: the stubs (the model)
        return stubs(st)
    codes, z, s = res
    sb = int(bits(s))
    xq = P.xq_words(codes, z, site=site, a4=a4, s_x_bits=sb)
    run.put("xq", [w | (int(k == len(xq) - 1) << 256) for k, w in enumerate(xq)])
    run.put("xs", [sb | z << 32 | site << 40])
    if c.flags & FLAG_PROBE:  # S30 as K 3.8 has it: the header word, then the codes
        run.put("pr_tap", [w | (int(k == len(xq) - 1) << 256) for k, w in enumerate(xq)])
    return ST_OK, 0, True


def quant_task(cmds, streams, p) -> Run:
    """d_quant: per QUANT command (arg0 site 0..4, arg1 n a multiple of 64 in [64, N_MAX];
    flag A4 selects 4-bit codes, PROBE the tap) read n elements from the site's stream and
    write the S8 frame on ``xq``, the S9 word on ``xs`` and, with PROBE, the same frame on
    ``pr_tap`` (S30 as K 3.8 has it: the header word, then the codes; K 3.2 says "no
    header", the study's design log)."""
    return _loop("d_quant", cmds, streams, ["xq", "xs", "pr_tap"],
                 lambda c, inp, run: quant_job(c, inp, run, p))


def swiglu_task(cmds, streams, p) -> Run:
    """d_swiglu: per SWIGLU command (arg1 = n outputs, a multiple of 64) read 2n lanes of
    ``y_gu`` (lane 2i gate, 2i + 1 up, C5) and write ``mq = swiglu(gate, up)``."""
    w_e = p["W_E"]

    def job(c, inp, run):
        n = c.arg1
        if c.opcode != OPC["d_swiglu"]["SWIGLU"]:
            return ST_REFUSED, 0, True
        xw = inp.frame("y_gu", 32 * w_e)
        if c.flags & FLAG_VOID:
            run.put("mq", [stub("mq", w_e)])
            return ST_OK, 0, True
        if n % 64 or not 64 <= n <= LEN_MAX:
            run.put("mq", [stub("mq", w_e)])
            return ST_REFUSED, 0, True
        words = nwords(2 * n, w_e)
        fbad = stub_in(xw, words, "y_gu", w_e)
        # the output words of the input pairs before the word that shows the frame is a
        # stub (an early last, or the count's final word), then the marked word
        j = min(len(xw), words) - 1
        k = j // 2
        gu, _ = vec_lanes(xw[:2 * k], w_e, 2 * k * w_e)
        if not fbad:
            gu, _ = vec_lanes(xw, w_e, 2 * n)
        y, st = _try(lambda: E.swiglu(gu[0::2], gu[1::2]))
        if fbad or st != ST_OK:
            y = y if y is not None else np.zeros(n, f32)
            run.put("mq", open_words(y[:k * w_e], w_e), st == ST_OK)
            run.put("mq", [stub("mq", w_e)])
            return (ST_FRAME if fbad else st), 0, True
        run.put("mq", vec_words(y, w_e))
        return ST_OK, 0, True

    return _loop("d_swiglu", cmds, streams, ["mq"], job)


def rope_task(cmds, streams, p) -> Run:
    """d_rope: per ROPE command (arg1 = rows, a multiple of ``(G_Q + 2) HEAD_DIM``) read the
    table row from ``rope_tab`` (``HEAD_DIM`` f32: cos then sin) and the rows from ``y_qkv``
    in group order (C4); write ``qkv_r``: the ``G_Q`` query heads and the key head of each
    group rotated (rotate-half pairs, C6), the value head unchanged."""
    w_e, hd, gq = p["W_E"], p["HEAD_DIM"], p["G_Q"]
    grp = (gq + 2) * hd

    def job(c, inp, run):
        rows = c.arg1
        if c.opcode != OPC["d_rope"]["ROPE"]:
            return ST_REFUSED, 0, True
        tw, xw = inp.frame("rope_tab", 32 * w_e), inp.frame("y_qkv", 32 * w_e)
        if c.flags & FLAG_VOID:
            run.put("qkv_r", [stub("qkv_r", w_e)])
            return ST_OK, 0, True
        if rows % grp or not grp <= rows <= LEN_MAX:
            run.put("qkv_r", [stub("qkv_r", w_e)])
            return ST_REFUSED, 0, True
        if stub_in(tw, nwords(hd, w_e), "rope_tab", w_e):  # the table row is read whole first
            run.put("qkv_r", [stub("qkv_r", w_e)])
            return ST_FRAME, 0, True
        row, _ = vec_lanes(tw, w_e, hd)
        words, hw = nwords(rows, w_e), hd // w_e

        def rot(x):  # whole groups (zero heads pad the last), the value heads passed
            ng = -(-len(x) // grp)
            y = np.zeros(ng * grp, f32)
            y[:len(x)] = x
            y = y.reshape(-1, gq + 2, hd)
            y[:, :gq + 1] = E.rope_apply(y[:, :gq + 1], row)
            return y.reshape(-1)[:len(x)]

        if len(xw) < words:  # an early last on word j: the loop ends there, with the
            j = len(xw) - 1  # output words before j - HEAD_WORDS (each from a head read
            m = max(0, j - hw)  # whole), then the marked word
            heads = -(-m // hw)
            x, _ = vec_lanes(xw[:heads * hw], w_e, heads * hd)
            y, st = _try(lambda: rot(x))
            y = y if y is not None else np.zeros(heads * hd, f32)
            run.put("qkv_r", open_words(y[:m * w_e], w_e), st == ST_OK)
            run.put("qkv_r", [stub("qkv_r", w_e)])
            return ST_FRAME, 0, True
        if stub_in(xw, words, "y_qkv", w_e):  # a late last, or the last word marked: every
            late = len(xw) > words            # word but the final one is written, then the
            keep = words if late else words - hw  # marked word. A marked last word makes
            x, _ = vec_lanes(xw[:keep], w_e, keep * w_e)  # its head's outputs undefined
            y, st = _try(lambda: rot(x))
            y = y if y is not None else np.zeros(keep * w_e, f32)
            n_def = min(keep, words - 1)
            run.put("qkv_r", open_words(y[:n_def * w_e], w_e), st == ST_OK)
            run.put("qkv_r", open_words(np.zeros((words - 1 - n_def) * w_e, f32), w_e), False)
            run.put("qkv_r", [stub("qkv_r", w_e)])
            return ST_FRAME, 0, True
        x, _ = vec_lanes(xw, w_e, rows)
        y, st = _try(lambda: rot(x))
        if st != ST_OK:  # a non-finite result: the count's final word is the marked one
            run.put("qkv_r", open_words(np.zeros((words - 1) * w_e, f32), w_e), False)
            run.put("qkv_r", [stub("qkv_r", w_e)])
            return st, 0, True
        run.put("qkv_r", vec_words(y, w_e))
        return ST_OK, 0, True

    return _loop("d_rope", cmds, streams, ["qkv_r"], job)


def acc_word(acc: int, e: int, matrix: int, row: int, last: bool) -> int:
    """S11: ``[47:0] acc`` int48, ``[55:48] e`` int8, ``[63:56] matrix``, ``[95:64] row``,
    ``last`` at bit 128."""
    return ((acc & (2**48 - 1)) | (e & 0xFF) << 48 | (matrix & 0xFF) << 56
            | (row & 0xFFFFFFFF) << 64 | int(last) << 128)


def rscale_task(cmds, streams, p) -> Run:
    """d_rscale: per SCALE command (arg0 dest 0..3, arg1 rows >= 1) read one ``xs`` word and
    ``rows`` ``acc`` words and write ``y = row_scale(acc, s_x, e)`` on the destination's
    stream, ``W_E`` rows a word, the last word padded with ``+0.0``."""
    w_e = p["W_E"]

    def job(c, inp, run):
        dest, rows = c.arg0, c.arg1
        if c.opcode != OPC["d_rscale"]["SCALE"]:
            return ST_REFUSED, 0, True
        xs = inp.take("xs", 1)[0]
        aw = inp.frame("acc", 128)
        void = bool(c.flags & FLAG_VOID)
        if dest > 3:  # names no output stream: nothing written (the study's design log)
            return (ST_OK if void else ST_REFUSED), 0, True
        out = DEST_STREAM[dest]
        if void:
            run.put(out, [stub(out, w_e)])
            return ST_OK, 0, True
        if not 1 <= rows <= LEN_MAX:
            run.put(out, [stub(out, w_e)])
            return ST_REFUSED, 0, True
        if xs >> 63 & 1:  # a stub xs (the QUANT before it did no work): 8, a stub out
            run.put(out, [stub(out, w_e)])
            return ST_FRAME, 0, True
        s_x = floats(np.uint32(xs & 0xFFFFFFFF))

        def scale(ws):
            acc = np.array([((w & (2**48 - 1)) ^ 2**47) - 2**47 for w in ws], dtype=np.int64)
            e = np.array([((w >> 48 & 0xFF) ^ 0x80) - 0x80 for w in ws], dtype=np.int64)
            y, st = _try(lambda: E.row_scale(acc, s_x, e))
            return (y if y is not None else np.zeros(len(ws), f32)), st

        fbad = stub_in(aw, rows, "acc", w_e)
        # the full words before the row that shows the frame is a stub (an early last, or
        # the count's final row), then the marked word
        j = min(len(aw), rows) - 1
        y, st = scale(aw[:rows] if not fbad else aw[:(j // w_e) * w_e])
        if fbad or st != ST_OK:
            run.put(out, open_words(y[:(j // w_e) * w_e], w_e), st == ST_OK)
            run.put(out, [stub(out, w_e)])
            return (ST_FRAME if fbad else st), 0, True
        run.put(out, vec_words(y, w_e))
        return ST_OK, 0, True

    return _loop("d_rscale", cmds, streams, list(DEST_STREAM.values()), job)


def state_task(cmds, streams, p) -> Run:
    """d_state: holds ``h`` (``D_MAX`` f32) and whether it is valid (invalid at reset).
    LOAD (arg1 = n) reads ``emb_h`` into it; EMIT writes it to ``h`` (and to ``pr_h`` with
    PROBE); ADD reads ``y_res`` and adds it, the residual add ``h = ftz(h + y)``. n a
    multiple of 16 in [16, D_MAX]. A refused, void or misframed LOAD or ADD, and an ADD with
    a non-finite sum, leave the state invalid; an EMIT or ADD of invalid state answers 8
    with stubs, until a good LOAD (kernel contract 3.9 rule 4)."""
    w_e, ops = p["W_E"], OPC["d_state"]
    ram = {"h": np.zeros(p["D_MAX"], f32), "ok": False}

    def job(c, inp, run):
        n = c.arg1
        if c.opcode not in ops.values():
            return ST_REFUSED, 0, True
        good = not (n % 16 or not 16 <= n <= p["D_MAX"])
        void = bool(c.flags & FLAG_VOID)
        words = nwords(n, w_e)
        if c.opcode == ops["EMIT"]:
            probe = bool(c.flags & FLAG_PROBE)
            if void or not good or not ram["ok"]:
                run.put("h", [stub("h", w_e)])
                if probe:
                    run.put("pr_h", [stub("pr_h", w_e)])
                return (ST_OK if void else ST_REFUSED if not good else ST_FRAME), 0, True
            hw = vec_words(ram["h"][:n], w_e)
            run.put("h", hw)
            if probe:
                run.put("pr_h", hw)
            return ST_OK, 0, True
        xw = inp.frame("emb_h" if c.opcode == ops["LOAD"] else "y_res", 32 * w_e)
        if void or not good or stub_in(xw, words, "h", w_e):
            ram["ok"] = False
            return (ST_OK if void else ST_REFUSED if not good else ST_FRAME), 0, True
        x, _ = vec_lanes(xw, w_e, n)
        if c.opcode == ops["LOAD"]:
            ram["h"][:n], ram["ok"] = x, True
            return ST_OK, 0, True
        if not ram["ok"]:  # an ADD to invalid state: nothing to add to
            return ST_FRAME, 0, True
        r, st = _try(lambda: add(ram["h"][:n], x))
        if r is None:
            ram["ok"] = False
        else:
            ram["h"][:n] = r
        return st, 0, True

    return _loop("d_state", cmds, streams, ["h", "pr_h"], job)


def argmax_task(cmds, streams, p) -> Run:
    """d_argmax: per ARGMAX command (arg1 = n logits, at least 2) read ``y_logit`` and write
    the S32 word ``[31:0] token, [63:32] top1, [95:64] id1, [127:96] top2, [159:128] id2``
    on ``pr_tok``; the done token's value is the token (C16). NaN: status 3."""
    w_e = p["W_E"]

    def job(c, inp, run):
        n = c.arg1
        if c.opcode != OPC["d_argmax"]["ARGMAX"]:
            return ST_REFUSED, 0, True
        xw = inp.frame("y_logit", 32 * w_e)
        if c.flags & FLAG_VOID:
            run.put("pr_tok", [stub("pr_tok", w_e)])
            return ST_OK, 0, True
        if not 2 <= n <= LEN_MAX:
            run.put("pr_tok", [stub("pr_tok", w_e)])
            return ST_REFUSED, 0, True
        if stub_in(xw, nwords(n, w_e), "y_logit", w_e):
            run.put("pr_tok", [stub("pr_tok", w_e)])
            return ST_FRAME, 0, True
        x, _ = vec_lanes(xw, w_e, n)
        r, st = _try(lambda: runner_up(x))
        if r is None:  # a NaN logit: the stub word and token 0 (the model: stubs on 3)
            run.put("pr_tok", [stub("pr_tok", w_e)])
            return st, 0, True
        i1, i2 = r
        b = bits(x)
        run.put("pr_tok", [i1 | int(b[i1]) << 32 | i1 << 64 | int(b[i2]) << 96 | i2 << 128])
        return ST_OK, i1, True

    return _loop("d_argmax", cmds, streams, ["pr_tok"], job)


def had_task(cmds, streams, p) -> Run:
    """d_had: per HAD command (arg1 = n, a power of two in [2 W_E, HAD_NMAX]) read n elements
    of ``mq`` (S7, d_swiglu's output) and write ``mh = had(x)`` (S38, to d_quant's site 3):
    the kernel's ``dk_emu.had``, vendored (``dkv_had``)."""
    w_e = p["W_E"]

    def job(c, inp, run):
        n = c.arg1
        if c.opcode != OPC["d_had"]["HAD"]:
            return ST_REFUSED, 0, True
        xw = inp.frame("mq", 32 * w_e)
        if c.flags & FLAG_VOID:
            run.put("mh", [stub("mh", w_e)])
            return ST_OK, 0, True
        if not _pow2(n) or not 2 * w_e <= n <= p["HAD_NMAX"]:
            run.put("mh", [stub("mh", w_e)])
            return ST_REFUSED, 0, True
        nw = nwords(n, w_e)
        if stub_in(xw, nw, "mq", w_e):  # every output needs every input: none is written
            run.put("mh", [stub("mh", w_e)])  # before the frame's last word
            return ST_FRAME, 0, True
        x, _ = vec_lanes(xw, w_e, n)
        y, st = _try(lambda: H.had(x))
        if y is None:  # found at the outputs: the count's final word is the marked one
            run.put("mh", open_words(np.zeros((nw - 1) * w_e, f32), w_e), False)
            run.put("mh", [stub("mh", w_e)])
            return st, 0, True
        run.put("mh", vec_words(y, w_e))
        return ST_OK, 0, True

    return _loop("d_had", cmds, streams, ["mh"], job)


TASKS = {"d_norm": norm_task, "d_quant": quant_task, "d_swiglu": swiglu_task,
         "d_rope": rope_task, "d_rscale": rscale_task, "d_state": state_task,
         "d_argmax": argmax_task, "d_had": had_task}
#: port word widths in bits (the stall harness's whole port word, ``last`` included)
WIDTHS = {"cmd": 128, "done": 128, "xq": 257, "xs": 64, "pr_tap": 257, "acc": 129,
          "pr_tok": 256}


def width(stream: str, w_e: int) -> int:
    return WIDTHS.get(stream, 32 * w_e + 1)


#: each task's ports in the order of its top function's arguments: (name, direction)
PORTS = {
    "d_norm": [("cmd", "in"), ("done", "out"), ("h", "in"), ("gain", "in"), ("nq", "out")],
    "d_quant": [("cmd", "in"), ("done", "out"), ("nq", "in"), ("aq", "in"), ("mh", "in"),
                ("xq", "out"), ("xs", "out"), ("pr_tap", "out")],
    "d_swiglu": [("cmd", "in"), ("done", "out"), ("y_gu", "in"), ("mq", "out")],
    "d_rope": [("cmd", "in"), ("done", "out"), ("rope_tab", "in"), ("y_qkv", "in"),
               ("qkv_r", "out")],
    "d_rscale": [("cmd", "in"), ("done", "out"), ("xs", "in"), ("acc", "in"), ("y_qkv", "out"),
                 ("y_res", "out"), ("y_gu", "out"), ("y_logit", "out")],
    "d_state": [("cmd", "in"), ("done", "out"), ("emb_h", "in"), ("y_res", "in"), ("h", "out"),
                ("pr_h", "out")],
    "d_argmax": [("cmd", "in"), ("done", "out"), ("y_logit", "in"), ("pr_tok", "out")],
    "d_had": [("cmd", "in"), ("done", "out"), ("mq", "in"), ("mh", "out")],
}

# .. d_hadq, d_hadqf: d_had in fixed point (model/dk_hadq.py; the study's design log "d_hadq") ........
import dk_hadq as _HQ  # noqa: E402  (it reads this module's names: imported last)

UNIT.update({"d_hadq": _HQ.UNIT_HADQ, "d_hadqf": _HQ.UNIT_HADQF})
OPC.update({"d_hadq": {"QUANT": _HQ.OP_HADQ}, "d_hadqf": {"HADQ": _HQ.OP_HADQ}})
#: the C testbench's dispatch id (gen_vectors meta "task"): d_hadq answers as unit 4
TB_ID = {"d_hadq": _HQ.TB_HADQ}
TASKS.update({"d_hadq": _HQ.hadq_task, "d_hadqf": _HQ.hadqf_task})
PORTS.update({"d_hadq": [("cmd", "in"), ("done", "out"), ("nq", "in"), ("aq", "in"),
                         ("mq", "in"), ("xq", "out"), ("xs", "out"), ("pr_tap", "out")],
              "d_hadqf": [("cmd", "in"), ("done", "out"), ("mq", "in"), ("mh", "out")]})
