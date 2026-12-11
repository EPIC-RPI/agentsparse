"""Golden model of `d_qkv` (unit 9 of the decode kernel): the query, key and value
quantisers of one ATTN phase, the K/V append words and the attention frames
(kernel contract `decode-kernel/contract.md` 2.2, 2.3, 3.1, 3.2 S17/S22/S28/S31/S40,
3.5 "Frames" and "Append", 3.7, 3.9; the emulator's ops `k_quant`, `v_quant`, `sv_quant`,
`q_quant` and `dk_fp.kappa_fixed`; the frame behaviour is `dk_graph.plan`'s for `d_qkv`).

The arithmetic is the pinned kernel's own (``model/kernel/``, `study.toml [[depends]]`):
every value here comes from `dk_emu`'s pure functions and `dk_fp`, so the task is checked
against the kernel's definition, not a second reading of it. What this file adds is the
stream form: the words of every stream, the command loop, the error path.

Stream words are Python ints (bit 0 the least significant):

- S1 command (128), S2 done (128): contract 3.2.
- S16 ``qkv_r`` (``32 W_E + 1``): ``W_E`` binary32 lanes, ``last`` at bit ``32 W_E``; rows in
  group order (C4): per KV head ``j`` its ``G_Q`` query heads, then k, then v.
- S40 ``kvtab_rd`` (257): layer ``l``'s ``N_KV`` entries of 3.7 as stored, byte ``b`` at bits
  ``8 (b % 32)`` of word ``b // 32``, ``last`` at bit 256.
- S17 ``kv_tok_j`` (257), S18 ``kv_ack_j`` (32), S22 ``frame_e`` (257), S28 ``asig`` (32),
  S31 ``pr_q`` (257): contract 3.2.
"""

from __future__ import annotations

import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

KERNEL = Path(__file__).resolve().parent / "kernel" / "model"
if str(KERNEL) not in sys.path:
    sys.path.insert(0, str(KERNEL))
import dk_emu as E  # noqa: E402
import dk_fp as F  # noqa: E402
import dk_kv as K  # noqa: E402

f32 = np.float32
UNIT = 9
OP_BUILD, OP_DRAIN, OP_END = 1, 2, 0xFF
PH_END = 15
FLAG_PROBE, FLAG_VOID = 1, 16
ST_OK, ST_NONFINITE, ST_REFUSED, ST_FRAME = 0, 3, 7, 8
PORT_MASK = (1 << 28) - 1          # the port tag in bits 30:28 (C10) cleared
BEAT = 32
# the unit's descriptor (spa_frame.DESC_FIELDS): the fields d_qkv rewrites
D_TAIL_BASE, D_N_TAIL, D_KAPPA_Q, D_KF, D_G = 20, 28, 30, 32, 33
SV_STUB = 0xFFFFFFFF               # S28's stub (3.2)


@dataclass(frozen=True)
class P:
    """One configuration of the task (`model/config.py` names)."""

    W_E: int
    HEAD_DIM: int
    G_Q: int
    N_KV: int
    E: int
    T: int
    L_MAX: int

    @property
    def qkv_rows(self) -> int:
        return (self.G_Q + 2) * self.HEAD_DIM * self.N_KV

    @property
    def stride(self) -> int:
        return 96 + 8 * self.HEAD_DIM + 32

    @property
    def kvt_words(self) -> int:
        return self.N_KV * self.stride // BEAT

    @property
    def code_words(self) -> int:
        return -(-self.HEAD_DIM // BEAT)

    @property
    def tok_words(self) -> int:
        return 2 + 2 * self.code_words

    @property
    def q_beats(self) -> int:
        return -(-self.G_Q * self.HEAD_DIM // BEAT)

    @property
    def raw_page(self) -> int:
        return 2 * self.T + 2 * self.T * self.HEAD_DIM

    @property
    def kappa_c(self) -> np.float32:
        return f32(np.log2(np.e) / np.sqrt(self.HEAD_DIM))


def params(p: dict) -> P:
    return P(p["W_E"], p["HEAD_DIM"], p["G_Q"], p["N_KV"], p["N_ENG"], p["PAGE_T"], p["L_MAX"])


def bits(x) -> int:
    return int(np.asarray(x, dtype=f32).view(np.uint32))


def fl(u: int) -> np.float32:
    return np.uint32(u).view(f32)


# .. words ...................................................................................


def cmd_word(op: int, *, phase: int = 1, layer: int = 0, flags: int = 0, step: int = 0,
             arg0: int = 0, arg1: int = 0) -> int:
    return (op | phase << 8 | layer << 16 | flags << 24 | (step & 0xFFFFFFFF) << 32
            | (arg0 & 0xFFFFFFFF) << 64 | (arg1 & 0xFFFFFFFF) << 96)


def cmd_fields(w: int) -> dict:
    return {"opcode": w & 0xFF, "phase": (w >> 8) & 0xFF, "layer": (w >> 16) & 0xFF,
            "flags": (w >> 24) & 0xFF, "step": (w >> 32) & 0xFFFFFFFF,
            "arg0": (w >> 64) & 0xFFFFFFFF, "arg1": (w >> 96) & 0xFFFFFFFF}


def done_word(c: dict, status: int, value: int = 0) -> int:
    return ((value & (2**64 - 1)) | UNIT << 64 | status << 72 | c["phase"] << 80
            | c["layer"] << 88)


def vec_words(x: np.ndarray, w_e: int) -> list[int]:
    """A vector as S16 words (lanes in order, the last word padded with +0, last set)."""
    u = np.asarray(x, dtype=f32).view(np.uint32)
    n = -(-len(u) // w_e)
    out = []
    for i in range(n):
        w = 0
        for lane in range(w_e):
            k = i * w_e + lane
            if k < len(u):
                w |= int(u[k]) << (32 * lane)
        out.append(w | int(i == n - 1) << (32 * w_e))
    return out


def stub_vec(w_e: int) -> int:
    """The vector stub: one word, every bit set (contract 3.9 point 9)."""
    return (1 << (32 * w_e + 1)) - 1


def beats_of(data: bytes) -> list[int]:
    """Bytes as 256-bit beats, the last padded with zeros and marked last (bit 256)."""
    n = -(-len(data) // BEAT)
    pad = data + bytes(n * BEAT - len(data))
    return [int.from_bytes(pad[i * BEAT:(i + 1) * BEAT], "little") | int(i == n - 1) << 256
            for i in range(n)]


def bytes_of(words: list[int]) -> bytes:
    return b"".join((w & ((1 << 256) - 1)).to_bytes(BEAT, "little") for w in words)


STUB_BEAT = 1 << 256                 # a framed 257-bit stream's stub: one word, last


def ack_word(status: int, layer: int, step: int) -> int:
    return (status & 0xFF) | (layer & 0xFF) << 8 | (step & 0xFFFF) << 16


# .. the kvtab entry (3.7) ....................................................................


@dataclass
class Entry:
    desc: bytes            # 64 bytes: the descriptor template kv_desc[l, j]
    sigma: np.float32
    inv_sigma: np.float32
    s_k: np.ndarray
    inv_s_k: np.ndarray
    seed: bytes            # 32 bytes: the held sv beat's seed


def entry_of(raw: bytes, hd: int) -> Entry:
    sk = np.frombuffer(raw[96:96 + 4 * hd], dtype="<f4").astype(f32)
    isk = np.frombuffer(raw[96 + 4 * hd:96 + 8 * hd], dtype="<f4").astype(f32)
    return Entry(bytes(raw[:64]), fl(struct.unpack_from("<I", raw, 64)[0]),
                 fl(struct.unpack_from("<I", raw, 68)[0]), sk, isk,
                 bytes(raw[96 + 8 * hd:96 + 8 * hd + 32]))


def entry_bytes(e: Entry, hd: int) -> bytes:
    out = bytearray(96 + 8 * hd + 32)
    out[:64] = e.desc
    struct.pack_into("<II", out, 64, bits(e.sigma), bits(e.inv_sigma))
    out[96:96 + 4 * hd] = np.asarray(e.s_k, dtype="<f4").tobytes()
    out[96 + 4 * hd:96 + 8 * hd] = np.asarray(e.inv_s_k, dtype="<f4").tobytes()
    out[96 + 8 * hd:] = e.seed
    return bytes(out)


# .. the quantisers: the kernel's own ops ..................................................


def k_codes(k: np.ndarray, inv_s_k: np.ndarray) -> np.ndarray:
    """``k_quant``: ``clamp(rne(ftz(k * inv_s_k)), -127, 127)`` (dk_emu.DkEmulator.k_quant)."""
    return np.clip(F.rne(F.ftz(f32(k) * inv_s_k)), -127, 127).astype(np.int64)


def v_codes(v: np.ndarray, inv_sigma: np.float32) -> tuple[np.ndarray, int]:
    """``v_quant`` and ``sv_quant``: the value codes and ``sv`` (dk_emu.v_quant)."""
    val, svval = E.v_quant(f32(v), inv_sigma)
    codes = np.clip(F.rne(val), -127, 127).astype(np.int64)
    sv = int(np.clip(F.rne(np.float64(svval)), 1, 65535))
    return codes, sv


def q_codes(q: np.ndarray, s_k: np.ndarray, kappa_c: np.float32
            ) -> tuple[np.ndarray, np.float32]:
    """``q_quant`` of one frame ``q [G_Q, HD]``: codes and ``kappa`` (dk_emu.q_quant)."""
    val, kappa = E.q_quant(f32(q), s_k, kappa_c)
    return np.clip(F.rne(val), -127, 127).astype(np.int64), f32(kappa)


def kappa_ok(kappa: np.float32) -> bool:
    """``kappa_fixed`` needs a positive ``kappa`` whose ``kf`` is 0 to 127 (the kernel's
    ``dk_fp.kappa_fixed``; contract 3.9 status 3): otherwise the frame is refused (3)."""
    if bits(kappa) >> 31:
        return False
    try:                       # the kernel's own range: kf 0 .. 127 (dk_fp.kappa_fixed)
        F.kappa_fixed(kappa)
    except (OverflowError, FloatingPointError):
        return False
    return True


# .. the output words ......................................................................


def tok_words(page_addr: int, slot: int, sv: int, layer: int, step: int, kc, vc,
              held: bytes, p: P) -> list[int]:
    """S17: word 0 ``[31:0] page_addr``, ``[39:32] slot``, ``[55:40] sv``, ``[63:56]
    layer``, ``[95:64] step``; the key codes; the value bytes (two's complement); the held
    ``sv`` beat; ``last`` on the final word."""
    w0 = (page_addr & 0xFFFFFFFF) | (slot & 0xFF) << 32 | (sv & 0xFFFF) << 40 | \
        (layer & 0xFF) << 56 | (step & 0xFFFFFFFF) << 64
    out = [w0]
    for codes in (kc, vc):
        b = np.asarray(codes, dtype=np.int64).astype(np.int8).tobytes()
        b += bytes(p.code_words * BEAT - len(b))
        out += [int.from_bytes(b[i * BEAT:(i + 1) * BEAT], "little") for i in range(p.code_words)]
    out.append(int.from_bytes(held, "little"))
    out[-1] |= 1 << 256
    return out


def frame_words(template: bytes, s: int, kq: int, kf: int, qc: np.ndarray, p: P) -> list[int]:
    """S22: the descriptor template with ``n_tail + s``, ``kappa_q``, ``kf`` and ``g = G_Q``
    (3.5 "Frames"), then the ``G_Q x HD`` query codes from byte 64, padded to a beat."""
    d = bytearray(template)
    n_tail = struct.unpack_from("<H", d, D_N_TAIL)[0] + s
    struct.pack_into("<HHbB", d, D_N_TAIL, n_tail, kq, kf, p.G_Q)
    qb = np.asarray(qc, dtype=np.int64).astype(np.int8).tobytes()
    return beats_of(bytes(d) + qb)


def prq_words(qc: np.ndarray) -> list[int]:
    return beats_of(np.asarray(qc, dtype=np.int64).astype(np.int8).tobytes())


# .. the task ..............................................................................


@dataclass
class Run:
    outputs: dict[str, list[int]] = field(default_factory=dict)
    done: list[int] = field(default_factory=list)

    def put(self, s: str, words: list[int]) -> None:
        self.outputs.setdefault(s, []).extend(words)


def out_names(p: P) -> list[str]:
    return ([f"kv_tok{j}" for j in range(p.N_KV)] + [f"frame{e}" for e in range(p.E)]
            + ["asig", "pr_q"])


def frame_read(stream: list[int], last_bit: int) -> list[int]:
    """One frame: words up to and including the first with ``last``."""
    out = []
    while stream:
        w = stream.pop(0)
        out.append(w)
        if (w >> last_bit) & 1:
            break
    else:
        raise RuntimeError("input stream ended inside a frame (the call would hang)")
    return out


def qkv_task(cmds: list[int], streams: dict[str, list[int]], pd: dict) -> Run:
    """``d_qkv``: one call, commands until END (contract 2.3, 3.9; module docstring).

    BUILD (1), arg0 the position (information), arg1 ``QKV_ROWS``: reads S16 (the step's
    rotated rows) and S40 (layer ``l``'s ``kvtab`` entries) whole; computes every
    quantiser; writes S17 for every KV head; reads the ``N_KV`` acknowledgements; writes
    per KV head ``j`` the frame on S22 ``j % E``, ``sigma`` on S28 and (PROBE) the query
    codes on S31. DRAIN (2), arg1 ``n``: ``n`` stub frames on every S22 (``e`` outer)."""
    p = params(pd)
    st = {k: list(v) for k, v in streams.items()}
    run = Run({s: [] for s in out_names(p)})
    held: dict[tuple[int, int], bytes | None] = {}
    n_cmd = 0
    vec_last = 32 * p.W_E
    for w in cmds:
        c = cmd_fields(w)
        if c["opcode"] == OP_END:
            run.done.append(done_word({**c, "phase": PH_END, "layer": 0}, ST_OK, n_cmd))
            break
        n_cmd += 1
        if c["opcode"] == OP_DRAIN:
            for e in range(p.E):
                run.put(f"frame{e}", [STUB_BEAT] * c["arg1"])
            run.done.append(done_word(c, ST_OK))
            continue
        if c["opcode"] != OP_BUILD:          # names no frame: reads and writes nothing
            run.done.append(done_word(c, ST_REFUSED))
            continue
        status, quiet = _build(c, st, run, held, p, vec_last)
        run.done.append(done_word(c, status))
    return run


def _build(c, st, run, held, p: P, vec_last: int) -> tuple[int, bool]:
    l, s = c["layer"], c["step"]
    probe = bool(c["flags"] & FLAG_PROBE)
    void = bool(c["flags"] & FLAG_VOID)
    xw = frame_read(st["qkv_r"], vec_last)
    tw = frame_read(st["kvtab_rd"], 256)
    status = 0
    if not void:
        if c["arg1"] != p.qkv_rows or l >= p.L_MAX:
            status = ST_REFUSED
        elif (len(xw) != -(-p.qkv_rows // p.W_E) or xw[-1] == stub_vec(p.W_E)
              or len(tw) != p.kvt_words):
            status = ST_FRAME
        elif s > 0 and any(held.get((l, j)) is None for j in range(p.N_KV)):
            status = ST_FRAME                # state invalid after reset (3.9 point 4)
    work = None
    if not void and status == 0:
        work = _compute(c, xw, tw, held, p)
        if work is None:
            status = ST_NONFINITE
    quiet = void or status != 0
    if quiet:
        for j in range(p.N_KV):
            held[(l, j)] = None              # a refused or void BUILD leaves the state invalid
            run.put(f"kv_tok{j}", [STUB_BEAT])
    else:
        for j in range(p.N_KV):
            run.put(f"kv_tok{j}", work["tok"][j])
    ack_bad = [False] * p.N_KV
    for j in range(p.N_KV):
        a = st[f"kv_ack{j}"].pop(0)
        ack_bad[j] = (a & 0xFF) != 0
    for j in range(p.N_KV):
        if not quiet:
            held[(l, j)] = None if ack_bad[j] else work["held"][j]
    stub_rest = quiet or any(ack_bad)       # an ack with a status stubs the later frames
    for j in range(p.N_KV):
        e = j % p.E
        if stub_rest:
            run.put(f"frame{e}", [STUB_BEAT])
            run.put("asig", [SV_STUB])
            if probe:
                run.put("pr_q", [STUB_BEAT])
        else:
            run.put(f"frame{e}", work["frame"][j])
            run.put("asig", [bits(work["sigma"][j])])
            if probe:
                run.put("pr_q", work["prq"][j])
    return status, quiet


def _compute(c, xw, tw, held, p: P) -> dict | None:
    """Every quantiser of the BUILD, or None when a result is non-finite or ``kappa`` cannot
    be given as ``(kappa_q, kf)``."""
    l, s = c["layer"], c["step"]
    lanes = np.array([(w >> (32 * i)) & 0xFFFFFFFF for w in xw for i in range(p.W_E)],
                     dtype=np.uint32)[:p.qkv_rows].view(f32)
    raw = bytes_of(tw)
    hd, gq = p.HEAD_DIM, p.G_Q
    grp = (gq + 2) * hd
    out = {"tok": [], "frame": [], "prq": [], "held": [], "sigma": []}
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            for j in range(p.N_KV):
                ent = entry_of(raw[j * p.stride:(j + 1) * p.stride], hd)
                y = lanes[j * grp:(j + 1) * grp]
                q, k, v = y[:gq * hd].reshape(gq, hd), y[gq * hd:(gq + 1) * hd], y[(gq + 1) * hd:]
                kc = k_codes(k, ent.inv_s_k)
                vc, sv = v_codes(v, ent.inv_sigma)
                qc, kappa = q_codes(q, ent.s_k, p.kappa_c)
                if not kappa_ok(kappa):
                    return None
                kq, kf = F.kappa_fixed(kappa)
                n_tail0 = struct.unpack_from("<H", ent.desc, D_N_TAIL)[0]
                t = n_tail0 - 1 + s
                page, slot = divmod(t, p.T)
                base = struct.unpack_from("<I", ent.desc, D_TAIL_BASE)[0] & PORT_MASK
                prev = ent.seed if s == 0 else held[(l, j)]
                hb = K.held_after(prev, slot, sv)
                out["tok"].append(tok_words(base + page * p.raw_page, slot, sv, l, s, kc, vc,
                                            hb, p))
                out["frame"].append(frame_words(ent.desc, s, kq, kf, qc, p))
                out["prq"].append(prq_words(qc))
                out["held"].append(hb)
                out["sigma"].append(ent.sigma)
    except F.NonFinite:
        return None
    return out


__all__ = ["Entry", "P", "Run", "cmd_word", "entry_bytes", "entry_of", "frame_words",
           "k_codes", "params", "q_codes", "qkv_task", "tok_words", "v_codes", "vec_words"]
