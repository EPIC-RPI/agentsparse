"""The toy's packer: logical tensors to the byte images the kernel reads (contract.md
sections 3.3, 3.4, 3.6, 3.7). A stand-in for the framework's packer (the kernel study's question log, F7: none
exists); the stand-in kernel reads only these bytes.

- ``w_port[k]``, ``k < P``: for each layer the matrices qkv, o, gu, down, then the head;
  row ``r`` of a matrix on port ``r % P`` as local row ``r // P``, rows padded with zero
  rows (header ``pad = 1``) to a multiple of ``P``; each row a header word, its mantissa
  words and its code words (head rows: header with ``m_row``, hi words, lo words);
- ``emb``: per token a header word (``[15:0] m``, ``[23:16] e``) then ``D_MODEL`` int8;
- ``rope``, ``gains``: float32 rows; ``kvtab``: per (layer, KV head) 3.7's entry;
- ``sig_rom``: the sigmoid table (PROPOSED P3), a ROM of the kernel, as float32;
- ``kv{l}_{j}`` (:func:`pack_kv`, ``HEAD_DIM`` a multiple of 32 only): the raw-page tail of
  layer ``l``, KV head ``j`` holding the prompt state's history from ``tail_base = 0``,
  with room for the call's appends (`model/dk_kv.py`; the dense attention of R1 reads
  every token from the tail, so the image has no compressed pages, sink or boundary).

Every float table is refused when it holds a subnormal or non-finite value (contract 6.1
as revised in R1b: no op ever sees a subnormal input).
"""

from __future__ import annotations

import struct

import numpy as np

import dk_config as C
import dk_kv

MAGIC_ROW = 0xD4C1
WORD = 32                       # bytes per 256-bit beat


def _word(value: int) -> bytes:
    return int(value).to_bytes(WORD, "little")


def header(row: int, e: int, matrix: int, layer: int, *, d_in: int, pad: bool = False,
           head: bool = False, m_row: int = 0) -> bytes:
    v = (row & 0xFFFFFFFF) | ((e & 0xFF) << 32) | ((matrix & 0xFF) << 40) | \
        ((layer & 0xFF) << 48) | (int(pad) << 56) | (int(head) << 57) | \
        ((m_row & 0xFFFF) << 64) | (MAGIC_ROW << 80) | ((d_in & 0xFFFF) << 96)
    return _word(v)


def nibble_words(codes: np.ndarray) -> bytes:
    """64 nibbles a word, column ``c`` at bits ``4 (c % 64)`` of word ``c // 64``."""
    n = np.asarray(codes, dtype=np.int64) & 0xF
    pairs = (n[0::2] | (n[1::2] << 4)).astype(np.uint8)
    return pairs.tobytes()


def mantissa_words(m: np.ndarray, cfg) -> bytes:
    groups = len(m)
    nwords = -(-groups * cfg.M_W // cfg.BEAT_W)
    buf = np.zeros(nwords * WORD // 2, dtype="<u2")
    buf[:groups] = m
    return buf.tobytes()


def block_row(cfg, name: str, layer: int, r: int, w, m, e) -> bytes:
    return header(r, int(e[r]), C.MATRIX[name], layer, d_in=w.shape[1]) + \
        mantissa_words(m[r], cfg) + nibble_words(w[r])


def head_row(cfg, r: int, hi, lo, m, e, pad: bool) -> bytes:
    L, D = cfg.L, cfg.D_MODEL
    if pad:
        return header(r, 0, C.MATRIX["head"], L, d_in=D, pad=True, head=True) + bytes(D)
    return header(r, int(e[r]), C.MATRIX["head"], L, d_in=D, head=True,
                  m_row=int(m[r])) + nibble_words(hi[r]) + nibble_words(lo[r])


MAGIC_XQ = 0x58510001


def xq_words(codes, z: int, *, site: int, a4: bool = False, s_x_bits: int = 0,
             n: int | None = None, magic: int = MAGIC_XQ) -> list[int]:
    """The activation stream S8 (contract 3.2) of one quantised vector, as 256-bit word
    values: the header word (``[31:0] s_x`` bits, ``[39:32] z``, ``[40] a4``, ``[63:48]
    site``, ``[95:64] n``, ``[127:96] magic``), then ``ceil(n / 32)`` data words, code
    ``c`` at bits ``8 (c % 32)`` of data word ``c // 32``, the last word zero-padded. The
    site is the matrix the vector feeds (site ``s`` feeds matrix ``s`` of
    ``dk_config.MATRIX``). ``n`` and ``magic`` may be given to build a malformed frame
    (tests). The ``lin4`` study vendors this function."""
    c = [int(x) for x in codes]
    if any(not 0 <= x <= 255 for x in c) or (a4 and any(x > 15 for x in c)):
        raise ValueError("xq_words: a code outside its width")
    n = len(c) if n is None else int(n)
    words = [(s_x_bits & 0xFFFFFFFF) | ((z & 0xFF) << 32) | (int(bool(a4)) << 40)
             | ((site & 0xFFFF) << 48) | ((n & 0xFFFFFFFF) << 64)
             | ((magic & 0xFFFFFFFF) << 96)]
    per = WORD                                    # 32 one-byte codes a 256-bit word
    for i in range(0, len(c), per):
        words.append(int.from_bytes(bytes(c[i:i + per]), "little"))
    return words


def _no_subnormal(name: str, a: np.ndarray) -> None:
    a = np.asarray(a, dtype=np.float32)
    bad = (~np.isfinite(a)) | ((a != 0) & (np.abs(a) < np.float32(2.0 ** -126)))
    if np.any(bad):
        raise ValueError(f"packer: table {name} holds a subnormal or non-finite value "
                         f"at {np.argwhere(bad)[0].tolist()}")


#: the attention unit's descriptor (`spa_frame.DESC_FIELDS`, TIER_OFFSET, the flag bits)
DESC_FIELDS = (("cent_base", "I", 0), ("hdr_base", "I", 4), ("key_base", "I", 8),
               ("val_base", "I", 12), ("sink_base", "I", 16), ("tail_base", "I", 20),
               ("page_first", "H", 24), ("n_cand", "H", 26), ("n_tail", "H", 28),
               ("kappa_q", "H", 30), ("kf", "b", 32), ("g", "B", 33), ("flags", "B", 34),
               ("n_tiers", "B", 35))
DESC_TIER_OFFSET = 36
F_DENSE, F_SINK, F_LEVELS, F_SIGNMAG = 1, 2, 4, 8
PORT_TAG_LSB = 28                       # C10: the K/V port in address bits 30:28


def kv_img_stride(cfg, capacity: int) -> int:
    """``KV_IMG_STRIDE`` (contract 3.5): the bytes of one (layer, KV head) image, here the raw
    tail holding ``capacity`` tokens, rounded up to a multiple of 4 KiB that is not a
    multiple of 16 KiB."""
    n = -(-capacity // cfg.T) * cfg.RAW_PAGE
    s = -(-n // 4096) * 4096
    return s + 4096 if s % 16384 == 0 else s


def kv_desc(cfg, layer: int, j: int, n_prompt: int, stride: int) -> bytes:
    """The descriptor template ``kv_desc[l, j]`` (contract 3.5 "Frames", 3.7): the unit's
    descriptor of the first decode row (position ``n_prompt``) on the image the packer
    writes, every token in the raw tail (no pages, no sink): every region base the image's
    absolute base ``l * KV_IMG_STRIDE`` with the port tag ``j`` in bits 30:28 (C10),
    ``n_tail = n_prompt + 1`` (the current token included, C7), no candidates, one tier
    ``(4, 4, 0)``, flags DENSE, LEVELS, SIGNMAG (the unit's ``KVImage.descriptor`` of
    ``write_kv_image(boundary = 0, sink = False)``); ``kappa_q``, ``kf`` 0 and ``g = G_Q``
    (``d_qkv`` sets the step's ``n_tail``, ``kappa_q`` and ``kf``)."""
    base = layer * stride | j << PORT_TAG_LSB
    vals = {"cent_base": base, "hdr_base": base, "key_base": base, "val_base": base,
            "sink_base": base, "tail_base": base, "page_first": 0, "n_cand": 0,
            "n_tail": n_prompt + 1, "kappa_q": 0, "kf": 0, "g": cfg.G_Q,
            "flags": F_DENSE | F_LEVELS | F_SIGNMAG, "n_tiers": 1}
    buf = bytearray(64)
    for name, code, off in DESC_FIELDS:
        struct.pack_into("<" + code, buf, off, vals[name])
    struct.pack_into("<BBH", buf, DESC_TIER_OFFSET, 4, 4, 0)
    return bytes(buf)


def kv_ports(history: np.ndarray, cfg, capacity: int) -> tuple[dict[str, bytes], int]:
    """The ``N_KV`` K/V port buffers ``kv_{j}`` (contract 2.1, 3.5) and ``kv_bytes``: port
    ``j`` holds layer ``l``'s image at ``base(l) = l * KV_IMG_STRIDE``, each the raw tail of
    ``history[l, :, j]`` with room for ``capacity`` tokens (the image the descriptor
    templates :func:`kv_desc` describe); ``kv_bytes = L * KV_IMG_STRIDE`` (a review
    B2)."""
    stride = kv_img_stride(cfg, capacity)
    out = {}
    for j in range(cfg.N_KV):
        buf = bytearray(cfg.L * stride)
        for ly in range(cfg.L):
            tail = dk_kv.pack_tail(history[ly, :, j], cfg.T, cfg.HEAD_DIM, capacity)
            buf[ly * stride:ly * stride + len(tail)] = tail
        out[f"kv_{j}"] = bytes(buf)
    return out, cfg.L * stride


def pack_kv(history: np.ndarray, cfg, capacity: int,
            kvtab: bytes | None = None) -> dict[str, bytes]:
    """The K/V tails ``kv{l}_{j}`` of a prompt state's history ``[L, n, N_KV, 1 + 2 HD]``;
    with ``kvtab``, also that image with each entry's descriptor template (bytes 0..63,
    :func:`kv_desc`, a review) and its 32 free bytes set to the held-beat seed of its prompt
    (contract 3.7 as revised K1)."""
    out = {}
    tab = bytearray(kvtab) if kvtab is not None else None
    stride = kv_img_stride(cfg, capacity)
    for ly in range(cfg.L):
        for j in range(cfg.N_KV):
            out[f"kv{ly}_{j}"] = bytes(dk_kv.pack_tail(history[ly, :, j], cfg.T,
                                                       cfg.HEAD_DIM, capacity))
            if tab is not None:
                e0 = (ly * cfg.N_KV + j) * cfg.KVTAB_STRIDE
                tab[e0:e0 + 64] = kv_desc(cfg, ly, j, history.shape[1], stride)
                o = e0 + 96 + 8 * cfg.HEAD_DIM
                tab[o:o + 32] = dk_kv.prompt_seed(history[ly, :, j], cfg.T)
    if tab is not None:
        out["kvtab"] = bytes(tab)
    return out


def pack(t: dict, cfg) -> tuple[dict[str, bytes], dict]:
    """``(images, index)``: the images by name and, per ``(matrix, layer, row)``, the
    ``(port, byte offset)`` of the row's header (for planting layout defects)."""
    for name in ("gain", "rope", "s_k", "inv_s_k", "sigma", "inv_sigma", "sig_table"):
        _no_subnormal(name, t[name])
    P = cfg.P
    ports = [bytearray() for _ in range(P)]
    index: dict = {}
    for ly in range(cfg.L):
        for name, rows, d_in, _ in cfg.matrices():
            w, m, e = t[f"w_{name}{ly}"], t[f"m_{name}{ly}"], t[f"e_{name}{ly}"]
            for r in range(cfg.padded(rows)):
                k = r % P
                index[(name, ly, r)] = (k, len(ports[k]))
                if r < rows:
                    ports[k] += block_row(cfg, name, ly, r, w, m, e)
                else:
                    ports[k] += header(r, 0, C.MATRIX[name], ly, d_in=d_in, pad=True) + \
                        mantissa_words(np.zeros(d_in // cfg.GROUP, np.uint16), cfg) + \
                        bytes(d_in // 2)
    for r in range(cfg.padded(cfg.VOCAB)):
        k = r % P
        index[("head", cfg.L, r)] = (k, len(ports[k]))
        ports[k] += head_row(cfg, r, t["w_head_hi"], t["w_head_lo"], t["m_head"],
                             t["e_head"], r >= cfg.VOCAB)
    images = {f"w_port{k}": bytes(p) for k, p in enumerate(ports)}
    emb = bytearray()
    for tok in range(cfg.VOCAB):
        emb += _word(int(t["m_emb"][tok]) | ((int(t["e_emb"][tok]) & 0xFF) << 16))
        emb += t["emb"][tok].astype(np.int8).tobytes()
    images["emb"] = bytes(emb)
    images["rope"] = t["rope"].astype("<f4").tobytes()
    images["gains"] = t["gain"].astype("<f4").tobytes()
    kv = bytearray()
    HD = cfg.HEAD_DIM
    for ly in range(cfg.L):
        for j in range(cfg.N_KV):
            ent = bytearray(cfg.KVTAB_STRIDE)
            ent[64:68] = np.float32(t["sigma"][ly, j]).astype("<f4").tobytes()
            ent[68:72] = np.float32(t["inv_sigma"][ly, j]).astype("<f4").tobytes()
            ent[96:96 + 4 * HD] = t["s_k"][ly, j].astype("<f4").tobytes()
            ent[96 + 4 * HD:96 + 8 * HD] = t["inv_s_k"][ly, j].astype("<f4").tobytes()
            kv += ent
    images["kvtab"] = bytes(kv)
    images["sig_rom"] = t["sig_table"].astype("<f4").tobytes()
    return images, index


def swap_lanes(images: dict[str, bytes], index: dict, cfg, matrix: str, layer: int,
               row: int, a: int, b: int) -> dict[str, bytes]:
    """A copy of ``images`` with the code nibbles of columns ``a`` and ``b`` of one block
    row swapped in its port's bytes (a lane mapping error in the stream)."""
    port, off = index[(matrix, layer, row)]
    d_in = dict((n, d) for n, _, d, _ in cfg.matrices())[matrix]
    code0 = off + WORD + -(-(d_in // cfg.GROUP) * cfg.M_W // cfg.BEAT_W) * WORD
    buf = bytearray(images[f"w_port{port}"])

    def get(c: int) -> int:
        byte = buf[code0 + c // 2]
        return (byte >> 4) if c & 1 else (byte & 0xF)

    def put(c: int, v: int) -> None:
        i = code0 + c // 2
        buf[i] = (buf[i] & 0x0F) | (v << 4) if c & 1 else (buf[i] & 0xF0) | v

    va, vb = get(a), get(b)
    put(a, vb)
    put(b, va)
    out = dict(images)
    out[f"w_port{port}"] = bytes(buf)
    return out


__all__ = ["DESC_FIELDS", "kv_desc", "kv_img_stride", "kv_ports", "MAGIC_ROW", "MAGIC_XQ", "WORD", "header", "pack", "pack_kv", "swap_lanes",
           "xq_words"]
