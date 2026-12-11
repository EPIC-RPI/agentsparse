"""Golden model of the decode kernel's memory tasks (kernel contract 2.2, 2.3, 3.2-3.5,
3.9; C8, C10, C27 as revised in K1). One function per task, each giving every stream the
task reads or writes, as integers (one stream word each), from the bytes of an image:

- the memory channels are what the task's TAPA module shows: a read-address channel of
  beat indices, a read-data channel of the beats at those indices in order, and for a
  writer the write-address and write-data channels and one write response per beat
  (TAPA's software simulation answers each beat; its RTL answers each AXI burst it
  formed, with ``beats - 1``, which the tasks count, so both are served);
- the task's own streams follow the contract's word layouts (S1, S2, S10, S17-S21, S25,
  S26, S35-S37, and the streams this study proposes by name).

The append bytes are the kernel's own golden (``dk_kv.append_bursts``, pinned), not a
copy: :func:`kv_app_job` takes the bursts from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from config import PARAMS

BEAT = 32
KB4 = 4096
OP_END = 0xFF
PH_END = 15
ST_OK, ST_CONTENT, ST_WRITE, ST_REFUSED, ST_FRAME = 0, 2, 5, 7, 8
UNIT = {"e_rd": PARAMS["UNIT_E_RD"], "kv_app": PARAMS["UNIT_KV_APP"],
        "kv_mem": PARAMS["UNIT_KV_MEM"], "g_rd": PARAMS["UNIT_G_RD"],
        "r_rd": PARAMS["UNIT_R_RD"], "rmux": PARAMS["UNIT_RMUX"], "p_wr": PARAMS["UNIT_PROBE"],
        "t_rd": PARAMS["UNIT_T_RD"]}
ST_BOUND = 9
FLAG_FORCED = 8
FLAG_VOID = 16  # provisional (a review): no memory access, stubs


def cmd_word(opcode: int, *, phase: int = 0, layer: int = 0, flags: int = 0, step: int = 0,
             arg0: int = 0, arg1: int = 0) -> int:
    """An S1 command word (contract 3.2)."""
    return ((opcode & 0xFF) | (phase & 0xFF) << 8 | (layer & 0xFF) << 16
            | (flags & 0xFF) << 24 | (step & 0xFFFFFFFF) << 32 | (arg0 & 0xFFFFFFFF) << 64
            | (arg1 & 0xFFFFFFFF) << 96)


def cmd_fields(w: int) -> dict[str, int]:
    return {"opcode": w & 0xFF, "phase": w >> 8 & 0xFF, "layer": w >> 16 & 0xFF,
            "flags": w >> 24 & 0xFF, "step": w >> 32 & 0xFFFFFFFF,
            "arg0": w >> 64 & 0xFFFFFFFF, "arg1": w >> 96 & 0xFFFFFFFF}


def done_word(unit: int, status: int, phase: int, layer: int, value: int) -> int:
    """An S2 done token (contract 3.2)."""
    return ((value & (2**64 - 1)) | (unit & 0xFF) << 64 | (status & 0xFF) << 72
            | (phase & 0xFF) << 80 | (layer & 0xFF) << 88)


def beats_of(image: bytes) -> list[int]:
    """An image as 256-bit beat values (zero-padded to a whole beat)."""
    b = bytes(image) + bytes(-len(image) % BEAT)
    return [int.from_bytes(b[i:i + BEAT], "little") for i in range(0, len(b), BEAT)]


@dataclass
class Job:
    """Every stream of one task run, by name, one integer a word."""

    streams: dict[str, list[int]] = field(default_factory=dict)

    def put(self, name: str, word: int) -> None:
        self.streams.setdefault(name, []).append(int(word))

    def __getitem__(self, name: str) -> list[int]:
        return self.streams.setdefault(name, [])


# ---------------------------------------------------------------------------- w_rd


def w_rd_ok(c: dict[str, int]) -> bool:
    return c["opcode"] == 1 and not c["flags"] & FLAG_VOID and c["arg1"] >= 1 and c["arg0"] + c["arg1"] <= 2**32


def w_rd_job(image: bytes, cmds: list[int]) -> Job:
    """w_rd (contract 2.3 ``w_rd STREAM``, 3.6, S10): per STREAM the beats ``arg0 ..
    arg0 + arg1 - 1`` of the port's image, ``last`` on the final one; a refused STREAM
    (no beats, or past 2^32 beats) reads nothing and sends one zero beat with ``last``;
    another opcode is ignored; END ends the task."""
    beats = beats_of(image)
    j = Job()
    for w in cmds:
        j.put("cmd", w)
        c = cmd_fields(w)
        if c["opcode"] == OP_END:
            break
        if c["opcode"] != 1:
            continue
        if not w_rd_ok(c):
            j.put("wb", 1 << 256)
            continue
        for i in range(c["arg1"]):
            a = c["arg0"] + i
            j.put("ra", a)
            j.put("rd", beats[a] if a < len(beats) else 0)
            j.put("wb", (beats[a] if a < len(beats) else 0) | (int(i == c["arg1"] - 1) << 256))
    return j


# ---------------------------------------------------------------------------- kv_mem


def mreq_word(addr: int, beats: int, tag: int = 0, eoc: bool = False) -> int:
    """An S25 request word: ``[63:0] addr``, ``[68:64] beats``, ``[70:69] tag``, ``[71] eoc``."""
    if eoc:
        return 1 << 71
    return (addr & (2**64 - 1)) | (beats & 0x1F) << 64 | (tag & 3) << 69


def kv_req_shape(addr: int, beats: int) -> bool:
    """A read request's shape a K/V port serves: 1 to KV_MAX_BEATS beats, beat aligned,
    inside one 4 KiB page (attn_rmux refuses on it, a review; kv_mem again as a
    backstop)."""
    end = addr + BEAT * beats
    return (1 <= beats <= PARAMS["KV_MAX_BEATS"] and addr % BEAT == 0
            and addr // KB4 == (end - 1) // KB4)


def kv_req_ok(addr: int, beats: int, kv_bytes: int) -> bool:
    """A read request kv_mem serves: its shape, and with ``KV_BOUND`` also inside the
    port's buffer (C10 gives that bound to attn_rmux, K1)."""
    return (kv_req_shape(addr, beats)
            and (not PARAMS["KV_BOUND"] or addr + BEAT * beats <= kv_bytes))


def kvaw_word(addr: int, beats: int = 1, end: bool = False) -> int:
    """An S19 burst word: ``[31:0] addr``, ``[39:32] beats - 1``, ``[40] end``."""
    return (1 << 40) if end else (addr & 0xFFFFFFFF) | ((beats - 1) & 0xFF) << 32


def kvw_word(data: int, last: bool, strb: int = 0xFFFFFFFF) -> int:
    """An S20 beat: ``[255:0] data``, ``[287:256] strobes``, ``[288] last``."""
    return data | strb << 256 | int(last) << 288


def kv_wr_ok(addr: int, beats: int, kv_bytes: int) -> bool:
    """A write burst kv_mem writes: beat aligned, inside one 4 KiB page and inside the
    port's buffer, always (a review: tail_base is host data)."""
    end = addr + BEAT * beats
    return addr % BEAT == 0 and addr // KB4 == (end - 1) // KB4 and end <= kv_bytes


def kv_mem_job(image: bytes, reqs: list[tuple[int, int, int]], bursts: list[tuple],
               kv_bytes: int) -> tuple[Job, bytearray]:
    """kv_mem (S19-S21, S25, S26, S35): ``reqs`` ``(addr, beats, tag)`` answered in order
    with the image's beats (zeros, with no read, for a refused request: ``beats`` of
    them, one when ``beats`` is 0), tag and ``last``; ``bursts`` ``(addr, [beats],
    strobes)`` of the appender written whole (a refused burst is dropped and answered
    SLVERR, a burst with a strobe not set is written and answered SLVERR); then the end
    words and the five counters. The read side runs on the image as it was before the
    writes (the kernel orders them by its acks, C7). Returns the job and the image after
    the writes."""
    img = bytearray(image)
    beats = beats_of(image)
    j = Job()
    nbeats = nreq = nref = 0
    for addr, nb, tag in reqs:
        j.put("mreq", mreq_word(addr, nb, tag))
        nreq += 1
        ok = kv_req_ok(addr, nb, kv_bytes)
        n = nb if (ok or nb != 0) else 1
        nref += not ok
        for i in range(n):
            if ok:
                a = addr // BEAT + i
                j.put("ra", a)
                j.put("rd", beats[a])
            data = beats[addr // BEAT + i] if ok else 0
            j.put("mrsp", data | (tag & 3) << 256 | int(i == n - 1) << 258)
            nbeats += 1
    j.put("mreq", mreq_word(0, 0, eoc=True))
    nerr = 0
    for bur in bursts:
        addr, data, strb = bur[:3]
        count = bur[3] if len(bur) > 3 else len(data)   # the burst word's count
        j.put("aw", kvaw_word(addr, count))
        ok = kv_wr_ok(addr, count, kv_bytes)
        bad = not ok or len(data) != count
        for i, (d, s) in enumerate(zip(data, strb, strict=True)):
            j.put("w", kvw_word(d, i == len(data) - 1, s))  # the frame ends at its last
            bad = bad or s != 0xFFFFFFFF
            if ok and i < count:
                j.put("wa", addr // BEAT + i)
                j.put("wd", d)
                j.put("wr", 0)
                img[addr + BEAT * i:addr + BEAT * (i + 1)] = d.to_bytes(BEAT, "little")
        nerr += bad
        j.put("b", 2 if bad else 0)
    j.put("aw", kvaw_word(0, end=True))
    for k, (v, st) in enumerate([(nbeats, 0), (nreq, 0), (nref, ST_REFUSED if nref else 0),
                                 (len(bursts), 0), (nerr, ST_WRITE if nerr else 0)]):
        j.put("mdone", done_word(UNIT["kv_mem"], st, PH_END, k, v))
    return j, img


def raw_page_requests(tail_base: int, n_tokens: int, T: int, D: int,
                      max_beats: int = 16) -> list[tuple[int, int, int]]:
    """The read requests of a frame's raw tail as the attention unit cuts them (unit
    contract: at most 16 beats a request, cut at 512 bytes and at 4 KiB): every raw page
    of ``n_tokens`` tail tokens, whole, tag 1."""
    page = 2 * T + 2 * T * D
    out = []
    for p in range(-(-n_tokens // T)):
        a, end = tail_base + p * page, tail_base + (p + 1) * page
        while a < end:
            nxt = min(end, (a // (BEAT * max_beats) + 1) * BEAT * max_beats,
                      (a // KB4 + 1) * KB4)
            out.append((a, (nxt - a) // BEAT, 1))
            a = nxt
    return out


# ---------------------------------------------------------------------------- attn_rmux


def rmux_route(addr: int, beats: int, eng: int, kv_bytes: int) -> tuple[bool, int]:
    """``(served, local port)`` of a request of engine ``eng`` (contract C10 as revised in
    K1): global port ``j = addr[30:28]``, local port ``j // E``; served when ``j < N_KV``
    and ``j % E == eng``, ``addr[63:31]`` is zero, ``addr[27:0] + 32 beats <=
    kv_bytes`` and the request has a shape the port serves (``kv_req_shape``: every
    refusal is the router's and carries its early token, a review)."""
    E = PARAMS["RMUX_E"]
    j = addr >> 28 & 7
    local = addr & (2**28 - 1)
    ok = (j < PARAMS["N_KV"] and j % E == eng and addr >> 31 == 0
          and kv_req_shape(local, beats) and local + BEAT * beats <= kv_bytes)
    return ok, j // E


def rmux_job(reqs: list[tuple[int, int, int]], images: list[bytes], eng: int,
             kv_bytes: int) -> tuple[Job, list[Job]]:
    """attn_rmux (S23-S26, S34) with a kv_mem on each of its ports (``images[k]``, no
    writes): every request forwarded to its port with bits 30:28 cleared, or refused
    (zeros, its tag and last; an early status-9 token on rdone at the call's first refusal,
    value its request number from 1, and status 9 at END); the responses in request order.
    Returns the router's job (``areq``, ``mreq<k>``, ``mrsp<k>``, ``arsp``, ``rdone``; the
    END counter 0's value, the cycles with a request outstanding, is ``None``: not
    predictable) and each port's kv_mem job."""
    j = Job()
    per = [[] for _ in images]
    nref = 0
    for addr, nb, tag in reqs:
        j.put("areq", mreq_word(addr, nb, tag))
        ok, k = rmux_route(addr, nb, eng, kv_bytes)
        if ok:
            per[k].append((addr & ~(7 << 28), nb, tag))
        nref += not ok
    j.put("areq", mreq_word(0, 0, eoc=True))
    mems = [kv_mem_job(img, per[k], [], kv_bytes)[0] for k, img in enumerate(images)]
    cursor = [0] * len(images)
    for addr, nb, tag in reqs:
        ok, k = rmux_route(addr, nb, eng, kv_bytes)
        if not ok:
            n = nb or 1
            for i in range(n):
                j.put("arsp", (tag & 3) << 256 | int(i == n - 1) << 258)
            continue
        rsp = mems[k]["mrsp"]
        while True:
            w = rsp[cursor[k]]
            cursor[k] += 1
            j.put("arsp", w)
            if w >> 258 & 1:
                break
    for k, m in enumerate(mems):
        j.streams[f"mreq{k}"] = m["mreq"]
        j.streams[f"mrsp{k}"] = m["mrsp"]
    first = next((i + 1 for i, (a, nb, _) in enumerate(reqs)
                  if not rmux_route(a, nb, eng, kv_bytes)[0]), None)
    early = [done_word(UNIT["rmux"], ST_BOUND, 0, 0, first)] if first else []
    j.streams["rdone"] = early + [None, done_word(UNIT["rmux"], 0, PH_END, 1, len(reqs)),
                                  done_word(UNIT["rmux"], ST_BOUND if nref else 0, PH_END, 2,
                                            nref)]
    return j, mems


# ---------------------------------------------------------------------------- kv_app


def kv_tok_words(t: int, word: np.ndarray, page_addr: int, layer: int, step: int,
                 held_before: bytes | None, T: int, D: int, dk_kv) -> list[int]:
    """The six S17 words of one append (contract 3.2 as revised in K1 at c9c7eee): the
    header, the keys and the values as two's-complement int8, and the held sv beat with
    the token's sv in it."""
    w = np.asarray(word, dtype=np.int64)
    sv, slot = int(w[0]), t % T
    hdr = (page_addr & 0xFFFFFFFF) | slot << 32 | (sv & 0xFFFF) << 40 | (layer & 0xFF) << 56 \
        | (step & 0xFFFFFFFF) << 64
    keys = w[1:1 + D].astype(np.int8).tobytes()
    vals = w[1 + D:1 + 2 * D].astype(np.int8).tobytes()
    held = dk_kv.held_after(held_before, slot, sv)
    out = [hdr]
    out += [int.from_bytes(keys[i:i + BEAT], "little") for i in range(0, D, BEAT)]
    out += [int.from_bytes(vals[i:i + BEAT], "little") for i in range(0, D, BEAT)]
    out.append(int.from_bytes(held, "little"))
    return out


def append_bursts_at(tail_base: int, t: int, word, T: int, D: int, held, dk_kv) -> list:
    """The kernel's ``dk_kv.append_bursts`` (at 227ac84 it takes any beat-aligned tail
    base: with the sink page on, the tail starts 2,080 bytes after the POS region)."""
    return dk_kv.append_bursts(tail_base, t, word, T, D, held)


def kv_app_job(appends: list[dict], dk_kv, T: int, D: int, bresp: list[int] | None = None,
               extra_cmds: list[int] = (), *, kv_bytes: int) -> Job:
    """kv_app (S17-S21, contract 3.5): per APPEND its six-word frame in, the bursts of
    ``dk_kv.append_bursts`` (every strobe set) out as burst words and beats, one response
    in per burst, then the ack and the done token; ``bresp`` gives the responses (default
    OKAY). Each append: ``{"t", "word", "tail_base", "layer", "step", "held"}`` (``held``
    the held beat before it). ``extra_cmds``: commands after the appends (refusals). An
    append whose page passes ``kv_bytes`` (``dk_kv.token_fits``, contract 3.9 at edc092d)
    is refused before any burst: status 5 on its ack and done token, nothing written."""
    j = Job()
    bresp = list(bresp or [])
    nbursts = 0
    first = 0
    for a in appends:
        c = cmd_word(1, phase=1, layer=a["layer"], step=a["step"])
        j.put("cmd", c)
        T_ = T
        page_addr = a["tail_base"] + (a["t"] // T_) * (2 * T_ + 2 * T_ * D)
        for w in kv_tok_words(a["t"], a["word"], page_addr, a["layer"], a["step"],
                              a["held"], T, D, dk_kv):
            j.put("tok", w)
        j.streams["tok"][-1] |= 1 << 256
        st = 0
        fits = dk_kv.token_fits(a["tail_base"], a["t"], T, D, kv_bytes)
        if not fits:
            st = ST_WRITE
        for addr, data, strb in (append_bursts_at(a["tail_base"], a["t"], a["word"], T, D,
                                                  a["held"], dk_kv) if fits else []):
            assert all(strb)
            bs = [int.from_bytes(data[i:i + BEAT], "little") for i in range(0, len(data), BEAT)]
            j.put("aw", kvaw_word(addr, len(bs)))
            for i, d in enumerate(bs):
                j.put("w", kvw_word(d, i == len(bs) - 1))
            r = bresp.pop(0) if bresp else 0
            j.put("b", r)
            if r != 0 and st == 0:
                st = ST_WRITE
            nbursts += 1
        j.put("ack", st | (a["layer"] & 0xFF) << 8 | (a["step"] & 0xFFFF) << 16)
        j.put("done", done_word(UNIT["kv_app"], st, 1, a["layer"], 0))
        first = first or st
    for c in extra_cmds:
        j.put("cmd", c)
        f = cmd_fields(c)
        j.put("done", done_word(UNIT["kv_app"], ST_REFUSED, f["phase"], f["layer"], 0))
        first = first or ST_REFUSED
    j.put("cmd", cmd_word(OP_END))
    j.put("aw", kvaw_word(0, end=True))
    j.put("done", done_word(UNIT["kv_app"], first, PH_END, 0, nbursts))
    return j


# ---------------------------------------------------------------------------- g_rd, r_rd


def row_rd_job(table: bytes, cmds: list[int], unit: str, length: int, by_step: bool,
               rows: int, refused9: bool = False) -> Job:
    """g_rd / r_rd (S36, S37, contract 3.4): per ROW the row (arg0, or the step for
    r_rd) of ``length`` float32 as 512-bit words of 16 lanes, ``last`` on the final one;
    status 7 (zero words, nothing read) for a count other than ``length`` (one word) or a
    row not below ``rows`` (``length / 16`` words); one token at END. ``refused9``: the
    small-buffer client form with a master that refuses every read (TB_DEFECT 10): an
    accepted row is ``length / 16`` zero words, the last with the stub mark (every lane
    0xFFFFFFFF), status 9 (contract 3.10)."""
    beats = beats_of(table)
    j = Job()
    W = PARAMS["W_E"]
    ran = first = 0
    for w in cmds:
        j.put("cmd", w)
        c = cmd_fields(w)
        if c["opcode"] == OP_END:
            break
        ran += 1
        if c["opcode"] != 1:
            j.put("done", done_word(UNIT[unit], ST_REFUSED, c["phase"], c["layer"], 0))
            first = first or ST_REFUSED
            continue
        row = c["step"] if by_step else c["arg0"]
        count_ok = c["arg1"] == length and not c["flags"] & FLAG_VOID
        ok = count_ok and (rows == 0 or row < rows)
        words = length // W if ok else 1               # else a one-word stub
        per = 512 // 256
        base = row * (length // 8)
        for k in range(words):
            v = 0
            for h in range(per):
                if ok and not refused9:
                    a = base + per * k + h
                    j.put("ra", a)
                    j.put("rd", beats[a])
                    v |= beats[a] << (256 * h)
            if ok and refused9 and k == words - 1:
                v = 2**512 - 1                          # the stub mark
            j.put("out", v | int(k == words - 1) << 512)
        vd = bool(c["flags"] & FLAG_VOID)        # a void command answers 0
        st = ST_OK if vd else ST_REFUSED if not ok else ST_BOUND if refused9 else ST_OK
        j.put("done", done_word(UNIT[unit], st, c["phase"], c["layer"], 0))
        first = first or st
    j.put("done", done_word(UNIT[unit], first, PH_END, 0, ran))
    return j


# ---------------------------------------------------------------------------- t_rd


def t_rd_job(kvtab: bytes, cmds: list[int], refused9: bool = False) -> Job:
    """t_rd (contract 3.7): per ROW (arg0 the layer, arg1 the beats) layer l's ``N_KV``
    kvtab entries as beats with ``last`` on the final one; status 7 and a one-beat zero
    stub with no read when arg1 is not ``N_KV KVTAB_STRIDE / 32``, the layer not below L,
    or the command void; one token at END. ``refused9``: every read refused by the
    small-buffer master (TB_DEFECT 10): the entries' beats as zeros without last, then one
    zero word with last (a stub by its length, contract 3.10), status 9."""
    P = PARAMS
    tab = P["N_KV"] * (96 + 8 * P["HEAD_DIM"] + 32) // BEAT
    beats = beats_of(kvtab)
    j = Job()
    ran = first = 0
    for w in cmds:
        j.put("cmd", w)
        c = cmd_fields(w)
        if c["opcode"] == OP_END:
            break
        ran += 1
        if c["opcode"] != 1:
            j.put("done", done_word(UNIT["t_rd"], ST_REFUSED, c["phase"], c["layer"], 0))
            first = first or ST_REFUSED
            continue
        ok = c["arg1"] == tab and c["arg0"] < P["N_LAYERS"] and not c["flags"] & FLAG_VOID
        if ok and refused9:
            j.streams.setdefault("tab", []).extend([0] * tab + [1 << 256])
        elif ok:
            for i in range(tab):
                a = c["arg0"] * tab + i
                j.put("ra", a)
                j.put("rd", beats[a])
                j.put("tab", beats[a] | int(i == tab - 1) << 256)
        else:
            j.put("tab", 1 << 256)
        vd = bool(c["flags"] & FLAG_VOID)
        st = ST_OK if vd else ST_REFUSED if not ok else ST_BOUND if refused9 else ST_OK
        j.put("done", done_word(UNIT["t_rd"], st, c["phase"], c["layer"], 0))
        first = first or st
    j.put("done", done_word(UNIT["t_rd"], first, PH_END, 0, ran))
    return j


# ---------------------------------------------------------------------------- e_rd


def e_rd_job(emb: bytes, forced: list[int], cmds: list[int], refused9: bool = False) -> Job:
    """e_rd (contract 3.4 ``emb``, ``tokin``; S33, the proposed stream ``emb_row``): per EMBED the token
    (arg0, or ``forced[step]`` with the FORCED flag), its row's ``1 + D_MODEL / 32``
    beats with ``last`` on the final one (zeros, nothing read, status 7, for a token not
    below VOCAB), the token on ``tokin`` and a done token whose value is the token.
    ``refused9``: every read refused by the small-buffer master (TB_DEFECT 10): a forced
    token's read gives token VOCAB, the stubs and status 9; an accepted row is its beats as
    zeros without last and one zero word with last, ``tokin`` the stub, status 9."""
    beats = beats_of(emb)
    rb = 1 + PARAMS["D_MODEL"] // 32
    j = Job()
    ran = first = 0
    for w in cmds:
        j.put("cmd", w)
        c = cmd_fields(w)
        if c["opcode"] == OP_END:
            break
        ran += 1
        if c["opcode"] != 1:
            j.put("done", done_word(UNIT["e_rd"], ST_REFUSED, c["phase"], c["layer"], 0))
            first = first or ST_REFUSED
            continue
        if c["flags"] & FLAG_VOID:
            tok = PARAMS["VOCAB"]                      # void: no read, refused
        elif c["flags"] & FLAG_FORCED and refused9:
            tok = PARAMS["VOCAB"]                      # the token read refused: stubs, 9
        elif c["flags"] & FLAG_FORCED:
            j.put("ta", c["step"])
            tok = forced[c["step"]] & 0xFFFFFFFF
            j.put("td", tok)
        else:
            tok = c["arg0"]
        ok = tok < PARAMS["VOCAB"]
        vd = bool(c["flags"] & FLAG_VOID)
        if refused9 and not vd and (ok or c["flags"] & FLAG_FORCED):
            if ok:
                j.streams.setdefault("row", []).extend([0] * rb + [1 << 256])
            else:
                j.put("row", 1 << 256)
            j.put("tokin", 0xFFFFFFFF)
            j.put("done", done_word(UNIT["e_rd"], ST_BOUND, c["phase"], c["layer"], tok))
            first = first or ST_BOUND
            continue
        if ok:
            for i in range(rb):
                j.put("ra", tok * rb + i)
                j.put("rd", beats[tok * rb + i])
                j.put("row", beats[tok * rb + i] | int(i == rb - 1) << 256)
            j.put("tokin", tok)
        else:                                          # refused or void: the stubs
            j.put("row", 1 << 256)
            j.put("tokin", 0xFFFFFFFF)
        j.put("done", done_word(UNIT["e_rd"], ST_OK if ok or vd else ST_REFUSED, c["phase"],
                                c["layer"], tok))
        first = first or (0 if ok or vd else ST_REFUSED)
    j.put("done", done_word(UNIT["e_rd"], first, PH_END, 0, ran))
    return j


# ---------------------------------------------------------------------------- p_wr

PROBE_MAGIC = 0x544B5244


def p_layout(probe: int) -> tuple[dict[tuple, tuple[int, int]], int]:
    """The step record of contract 3.8 as an ordered list of parts, each placed after the
    one before: ``{(part, layer): (offset, bytes)}`` and REC_BYTES. Parts: ``word0``;
    ``block_in`` l = 0 .. L (level 1); per layer at level 2 the ``attn_in`` tap (header
    word and D_MODEL codes), ``q_codes`` (N_KV G_Q HEAD_DIM), the ``o_in`` tap (N_HEADS
    HEAD_DIM), ``mlp_in`` (D_MODEL), ``down_in`` (D_FF); then the ``head_in`` tap."""
    P = PARAMS
    L, D, F = P["N_LAYERS"], P["D_MODEL"], P["D_FF"]
    parts = [(("word0", 0), 32)]
    if probe >= 1:
        parts += [(("block_in", ly), 4 * D) for ly in range(L + 1)]
    if probe >= 2:
        for ly in range(L):
            parts += [(("attn_in", ly), 32 + D),
                      (("q_codes", ly), P["N_KV"] * P["G_Q"] * P["HEAD_DIM"]),
                      (("o_in", ly), 32 + P["N_HEADS"] * P["HEAD_DIM"]),
                      (("mlp_in", ly), 32 + D), (("down_in", ly), 32 + F)]
        parts.append((("head_in", L), 32 + D))
    out, at = {}, 0
    for key, n in parts:
        out[key] = (at, n)
        at += n
    return out, at


SITES = ["attn_in", "o_in", "mlp_in", "down_in", "head_in"]


def p_wr_job(cmds: list[int], frames: dict[str, list[list[int]]], probe: int,
             steps: int, sb: bool = False) -> tuple[Job, bytearray]:
    """p_wr (contract 3.8, S29-S33): per command its input frame (``frames[stream]`` in
    order; every frame read to its last), its part of step s's record written as whole
    beats, a done token after the writes; returns the job (``wa`` / ``wd`` / ``wr`` one per
    beat) and the dump image of ``steps`` records. Status 7 for a command with no room at
    this level, 8 for a frame whose length is not its count (at most the count's beats
    written). ``sb``: the small-buffer client form (p_wr_task_sb), which holds a whole frame
    before it asks to write it and writes a frame only when its length is its count (a
    frame of another length, status 8, writes nothing)."""
    lay, rec = p_layout(probe)
    img = bytearray(rec * steps)
    j = Job()
    src = {k: list(v) for k, v in frames.items()}
    tin = 0
    nwr = 0
    first = 0
    W = PARAMS["W_E"]

    def put(addr: int, beat: int) -> None:
        nonlocal nwr
        j.put("wa", addr // BEAT)
        j.put("wd", beat)
        j.put("wr", 0)
        img[addr:addr + BEAT] = beat.to_bytes(BEAT, "little")
        nwr += 1

    def take(stream: str) -> list[int]:
        f = src[stream].pop(0)
        bits = 512 if stream == "pr_h" else 256
        for i, w in enumerate(f):
            j.put(stream, w | int(i == len(f) - 1) << bits)
        return f

    def wr(words: list[int], want: int) -> list[int]:
        """the words written: at most ``want``, none whose last comes early (a stub); the
        small-buffer form holds the whole frame first and writes it only when its length is
        ``want``"""
        if sb:
            return list(words) if len(words) == want else []
        return list(words[:want]) if len(words) >= want else list(words[:-1])

    for c in cmds:
        j.put("cmd", c)
        f = cmd_fields(c)
        op, ly, s0 = f["opcode"], f["layer"], f["step"] * rec
        live = not f["flags"] & FLAG_VOID
        if op == OP_END:
            break
        st = 0
        if op == 1:
            tin = src["pr_tokin"].pop(0)
            j.put("pr_tokin", tin)
            st = ST_FRAME if tin == 0xFFFFFFFF else 0      # S33's stub
        elif op == 5:
            t = src["pr_tok"].pop(0)
            j.put("pr_tok", t)
            stub = bool(t >> 255 & 1)                      # S32's stub bit: no record
            if not live or stub:
                st = 0 if not live else ST_FRAME
                j.put("done", done_word(UNIT["p_wr"], st, f["phase"], ly, 0))
                first = first or st
                continue
            w0 = (t & 0xFFFFFFFF) | (tin & 0xFFFFFFFF) << 32 | (t >> 32 & (2**128 - 1)) << 64 \
                | (f["step"] & 0xFFFFFFFF) << 192 | PROBE_MAGIC << 224
            put(s0, w0)
        elif op == 2:
            words = take("pr_h")
            ok = live and probe >= 1 and ly <= PARAMS["N_LAYERS"]
            want = PARAMS["D_MODEL"] // W
            if ok:
                off = lay[("block_in", ly)][0]
                for i, w in enumerate(wr(words, want)):
                    put(s0 + off + 64 * i, w & (2**256 - 1))
                    put(s0 + off + 64 * i + 32, w >> 256)
            st = ST_REFUSED if not ok else (ST_FRAME if len(words) != want else 0)
        elif op == 3:
            words = take("pr_tap")
            site = f["arg0"]
            ok = live and probe == 2 and site <= 4 and (site == 4 or ly < PARAMS["N_LAYERS"])
            if ok:
                off, n = lay[(SITES[site], PARAMS["N_LAYERS"] if site == 4 else ly)]
                want = n // 32
                for i, w in enumerate(wr(words, want)):
                    put(s0 + off + 32 * i, w)
                st = ST_FRAME if len(words) != want else 0
            else:
                st = ST_REFUSED
        elif op == 4:
            ok = live and probe == 2 and ly < PARAMS["N_LAYERS"]
            want = PARAMS["G_Q"] * PARAMS["HEAD_DIM"] // 32
            for fr in range(PARAMS["N_KV"]):
                words = take("pr_q")
                if ok:
                    off = lay[("q_codes", ly)][0] + fr * want * 32
                    for i, w in enumerate(wr(words, want)):
                        put(s0 + off + 32 * i, w)
                    if len(words) != want and st == 0:
                        st = ST_FRAME
            if not ok:
                st = ST_REFUSED
        else:
            st = ST_REFUSED
        if not live:
            st = 0                                      # a void command answers 0
        j.put("done", done_word(UNIT["p_wr"], st, f["phase"], ly, 0))
        first = first or st
    j.put("done", done_word(UNIT["p_wr"], first, PH_END, 0, nwr * BEAT))
    return j, img


# ---------------------------------------------------------------------------- sb_rd, sb_rw

SB_CLIENTS = 3
SB_BOUND, SB_FRAME = 9, 8


def sb_req_word(off: int, beats: int, write: bool = False, eoc: bool = False) -> int:
    """An S41 / S43 request header: ``[31:0]`` byte offset, ``[47:32]`` beats, ``[48]``
    write, ``[49]`` end of call, last (bit 256) unless a write (its data follows)."""
    return (off & 0xFFFFFFFF) | (beats & 0xFFFF) << 32 | int(write) << 48 | int(eoc) << 49 \
        | int(not write) << 256


def sb_status_word(st: int, client: int) -> int:
    """An S42 / S44 status word: ``[7:0]`` status, ``[23:16]`` client, last."""
    return st | client << 16 | 1 << 256


def sb_regions(m: int) -> dict[int, list[tuple[int, int]]]:
    """Each client's regions ``(base, bytes)`` on master ``m`` (0 sba, 1 sbb)."""
    P = PARAMS
    if m == 0:
        return {0: [(P["SBA_EMB_BASE"], P["SBA_EMB_BYTES"]), (P["SBA_TOK_BASE"], P["SBA_TOK_BYTES"])],
                1: [(P["SBA_GAIN_BASE"], P["SBA_GAIN_BYTES"])],
                2: [(P["SBA_TAB_BASE"], P["SBA_TAB_BYTES"])]}
    return {0: [(P["SBB_ROPE_BASE"], P["SBB_ROPE_BYTES"])],
            1: [(P["SBB_DUMP_BASE"], P["SBB_DUMP_BYTES"])],
            2: [(P["SBB_STAT_BASE"], P["SBB_STAT_BYTES"])]}


def sb_region_ok(m: int, client: int, off: int, beats: int) -> bool:
    """A request the mux serves: wholly inside one of the requesting client's regions,
    beat aligned, at least one beat (kernel design 2026-11-28; else status 9)."""
    end = off + BEAT * beats
    return (beats >= 1 and off % BEAT == 0
            and any(b <= off and end <= b + n for b, n in sb_regions(m)[client]))


def sb_mux_job(m: int, reqs: list[list[dict]], image: bytes) -> tuple[Job, bytearray]:
    """sb_rd (m 0) / sb_rw (m 1) with every client's requests waiting: ``reqs[c]`` the
    requests of client c in order, each ``{"off", "beats", "write"}`` and for a write its
    ``"data"`` words (the frame as sent: ``"lasts"`` the last bits, default last on the
    final word; ``"hdr_last"`` a header that carries last, no data), every client ending
    with an end-of-call request. Served one whole request at a time, round-robin from client
    0 over the clients with requests left; a read is ``beats`` data beats (zeros, nothing
    read, when refused) and a status word; a write its data words to their last, each
    within ``beats`` written when accepted, then the status word (9 refused, 8 a frame not
    ``beats`` long, else 0); a write to sba, and by sbb's reader (client 0), is refused:
    a status-8 write's beats can then land only in the stat and dump regions. Returns the job (``req<c>``,
    ``rsp<c>``, ``ra`` / ``rd`` and ``wa`` / ``wd`` / ``wr`` one per beat) and the image
    after."""
    img = bytearray(image)
    j = Job()

    def beat(a: int) -> int:  # the image as it is now (a read after a write sees it)
        return int.from_bytes(img[BEAT * a:BEAT * (a + 1)], "little")

    left = [list(r) + [{"eoc": True}] for r in reqs]
    for c, rs in enumerate(left):
        for r in rs:
            if r.get("eoc"):
                j.put(f"req{c}", sb_req_word(0, 0, eoc=True))
                continue
            hl = r.get("hdr_last", False)
            j.put(f"req{c}", sb_req_word(r["off"], r["beats"], r["write"])
                  | (int(hl) << 256 if r["write"] else 0))
            if r["write"] and not hl:
                data = r["data"]
                lasts = r.get("lasts", [i == len(data) - 1 for i in range(len(data))])
                for d, la in zip(data, lasts, strict=True):
                    j.put(f"req{c}", d | int(la) << 256)
    rr = 0
    while any(left):
        c = next(k % SB_CLIENTS for k in range(rr, rr + SB_CLIENTS) if left[k % SB_CLIENTS])
        r = left[c].pop(0)
        rr = (c + 1) % SB_CLIENTS
        if r.get("eoc"):
            left[c] = []
            continue
        ok = (sb_region_ok(m, c, r["off"], r["beats"]) and (m == 1 or not r["write"])
              and (m == 0 or c != 0 or not r["write"])
              and not (PARAMS["TB_DEFECT"] == 10 and not r["write"]))
        b0 = r["off"] // BEAT
        if not r["write"]:
            for i in range(r["beats"]):
                if ok:
                    j.put("ra", b0 + i)
                    j.put("rd", beat(b0 + i))
                j.put(f"rsp{c}", beat(b0 + i) if ok else 0)
            j.put(f"rsp{c}", sb_status_word(0 if ok else SB_BOUND, c))
            continue
        data = [] if r.get("hdr_last") else r["data"]
        lasts = [] if r.get("hdr_last") else r.get("lasts", [i == len(data) - 1 for i in range(len(data))])
        n = (lasts.index(True) + 1) if True in lasts else len(data)
        bad = n != r["beats"]
        for i, d in enumerate(data[:n]):
            if ok and i < r["beats"]:
                j.put("wa", b0 + i)
                j.put("wd", d)
                j.put("wr", 0)
                img[BEAT * (b0 + i):BEAT * (b0 + i + 1)] = d.to_bytes(BEAT, "little")
        j.put(f"rsp{c}", sb_status_word(SB_BOUND if not ok else (SB_FRAME if bad else 0), c))
    return j, img


# ------------------------------------------- sb_rd, sb_rw split: arbiter (above) and server (below)
#
# Each master is two tasks (2026-11-28, the floorplan's die crossing): the arbiter sb_arb_rd /
# sb_arb_rw takes its clients' request streams and gives the client streams their answers; the
# server sb_rd / sb_rw owns the AXI master. One tagged request stream (xreq) and one response
# stream (xrsp) join them. The clients see exactly the words of sb_mux_job.

SBX_CLIENT_LO = 50  # [51:50] the client index of a tagged request word
SBX_W = {0: 52, 1: 257}  # xreq word bits: sba one word a request; sbb a header, then a write's data


def sbx_req_word(m: int, hdr: int, client: int, last: bool = True) -> int:
    """A tagged request word (xreq): the client's header ``[49:0]`` (offset, beats, write,
    end of call), ``[51:50]`` the client; on sbb (m 1) ``last`` at bit 256, 0 when a
    write's data words follow on xreq; on sba 52 bits and no last: every request is one
    word, since sba takes no write (the arbiter drops a write's data; the server refuses
    it, status 9)."""
    w = (hdr & ((1 << SBX_CLIENT_LO) - 1)) | (client & 3) << SBX_CLIENT_LO
    return w | int(last) << 256 if m == 1 else w


def sbx_fields(m: int, w: int) -> dict[str, int]:
    """A tagged request word's fields (the server's view)."""
    return {"off": w & 0xFFFFFFFF, "beats": w >> 32 & 0xFFFF, "write": w >> 48 & 1,
            "eoc": w >> 49 & 1, "client": w >> SBX_CLIENT_LO & 3,
            "last": (w >> 256 & 1) if m == 1 else 1}


def sb_arb_grant(m: int, req: list[list[int]]) -> tuple[list[int], list[int]]:
    """The arbiter's request side, every client's words waiting (``req[c]`` the words client
    c sends, as sb_mux_job's ``req<c>``): one whole request at a time, round-robin from the
    client after the last one granted (client 0 first) over the clients not ended with words
    left. A header is forwarded tagged with its client; a write's data words to their last
    follow it on sbb and are read and dropped on sba; an end-of-call header ends its client
    and is not forwarded; after every client has ended, one end-of-call word (client 0).
    Returns the xreq words and the client of each forwarded request (the grant order)."""
    left = [list(r) for r in req]
    ended = [False] * SB_CLIENTS
    xreq, grants = [], []
    rr = 0
    while not all(ended):
        c = next(k % SB_CLIENTS for k in range(rr, rr + SB_CLIENTS)
                 if not ended[k % SB_CLIENTS] and left[k % SB_CLIENTS])
        rr = (c + 1) % SB_CLIENTS
        h = left[c].pop(0)
        if h >> 49 & 1:
            ended[c] = True
            continue
        last = bool(h >> 256 & 1)
        xreq.append(sbx_req_word(m, h, c, last))
        while not last:  # a write's data frame, to its last
            d = left[c].pop(0)
            last = bool(d >> 256 & 1)
            if m == 1:
                xreq.append(d)
        grants.append(c)
    xreq.append(sbx_req_word(m, sb_req_word(0, 0, eoc=True), 0))
    return xreq, grants


def sb_arb_route(grants: list[int], xrsp: list[int]) -> dict[int, list[int]]:
    """The arbiter's response side: the server's answers (``xrsp``), each a frame to the word
    with last (bit 256), the k-th to the client of the k-th grant; nothing else reaches a
    client."""
    out: dict[int, list[int]] = {c: [] for c in range(SB_CLIENTS)}
    k = 0
    for w in xrsp:
        out[grants[k]].append(w)
        k += w >> 256 & 1
    assert k == len(grants), "one answer a granted request"
    return out


def sb_srv_job(m: int, xreq: list[int], image: bytes) -> tuple[Job, bytearray]:
    """The server sb_rd (m 0) / sb_rw (m 1): tagged requests from xreq until the end of call,
    each served as sb_mux_job serves a request of the client in its tag (the same region
    check, the same refusals and statuses, the status word naming that client), its answer on
    xrsp. Returns the job (``xreq``, ``xrsp``, ``ra`` / ``rd`` and ``wa`` / ``wd`` / ``wr``)
    and the image after."""
    img = bytearray(image)
    j = Job()
    for w in xreq:
        j.put("xreq", w)

    def beat(a: int) -> int:
        return int.from_bytes(img[BEAT * a:BEAT * (a + 1)], "little")

    q = list(xreq)
    while True:
        f = sbx_fields(m, q.pop(0))
        if f["eoc"]:
            assert not q, "nothing after the end of call"
            break
        c, wr = f["client"], bool(f["write"])
        ok = (sb_region_ok(m, c, f["off"], f["beats"]) and (m == 1 or not wr)
              and (m == 0 or c != 0 or not wr)
              and not (PARAMS["TB_DEFECT"] == 10 and not wr))
        b0 = f["off"] // BEAT
        if not wr:
            for i in range(f["beats"]):
                if ok:
                    j.put("ra", b0 + i)
                    j.put("rd", beat(b0 + i))
                j.put("xrsp", beat(b0 + i) if ok else 0)
            j.put("xrsp", sb_status_word(0 if ok else SB_BOUND, c))
            continue
        data = []
        more = not f["last"]
        while more:
            d = q.pop(0)
            data.append(d & ((1 << 256) - 1))
            more = not d >> 256 & 1
        bad = len(data) != f["beats"]
        for i, d in enumerate(data):
            if ok and i < f["beats"]:
                j.put("wa", b0 + i)
                j.put("wd", d)
                j.put("wr", 0)
                img[BEAT * (b0 + i):BEAT * (b0 + i + 1)] = d.to_bytes(BEAT, "little")
        j.put("xrsp", sb_status_word(SB_BOUND if not ok else (SB_FRAME if bad else 0), c))
    return j, img


def sb_split_job(m: int, req: list[list[int]], image: bytes) -> tuple[Job, bytearray]:
    """Arbiter and server composed, every client's words waiting: the job has the clients'
    ``req<c>`` and ``rsp<c>``, the link ``xreq`` / ``xrsp`` and the memory channels."""
    xreq, grants = sb_arb_grant(m, req)
    j, img = sb_srv_job(m, xreq, image)
    for c, ws in enumerate(req):
        for w in ws:
            j.put(f"req{c}", w)
    for c, ws in sb_arb_route(grants, j["xrsp"]).items():
        for w in ws:
            j.put(f"rsp{c}", w)
    return j, img


__all__ = ["Job", "beats_of", "cmd_fields", "cmd_word", "done_word", "e_rd_job",
           "kv_app_job", "kv_mem_job", "kv_req_ok", "kv_tok_words", "kv_wr_ok", "kvaw_word",
           "kvw_word", "mreq_word", "raw_page_requests", "row_rd_job", "w_rd_job",
           "w_rd_ok"]
