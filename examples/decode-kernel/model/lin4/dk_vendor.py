"""Verbatim copies of the decode-kernel study's arithmetic, row writer and activation-stream
writer (contract 6.2).

The lane group's golden arithmetic is the kernel emulator's ``lin``, the weight rows are
the kernel packer's (with the ``d_in`` header field the kernel draft adopted from this
study's proposal, U10) and the activation frames are the kernel packer's S8 writer
``xq_words`` (U9, adopted). The framework has no mechanism for a golden function of
another study (a framework limitation noted by the study), so the functions below are copied unchanged from the
kernel study at ``SOURCE_COMMIT``; ``SOURCE_FILES`` records the sha256 of each file at that
commit. ``model/test_dk_vendor.py`` fails when a copy differs from the kernel study's
committed source, when a recorded digest does not match the file at the commit, or when
the copies, run on the kernel's own tensors and packer output, disagree with the kernel
emulator.

Do not edit the copied functions: re-vendor them (and update the digests) instead.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np

#: the kernel study the copies come from (decode-kernel, a git repository)
SOURCE_STUDY = "decode-kernel"
SOURCE_COMMIT = "bc5ad25dc5dd67198c69279d91470d0ef0de38fc"
#: sha256 of each source file at SOURCE_COMMIT (``git show <commit>:<path> | sha256sum``)
SOURCE_FILES = {
    "model/dk_emu.py": "76675f38c6737bdc41e1fa19509a64bf58e48ab54d12bb7c1bd0762489b7c454",
    "model/dk_pack.py": "7c68a7a1bc0cf3e50e7e5af71a43e48c23f1c36425f8745294e0278504a692a0",
}
#: which function comes from which file (the drift test compares each one's source)
COPIED = {
    "model/dk_emu.py": ["scale_format", "quant_block", "quant_row8", "lin_acc"],
    "model/dk_pack.py": ["_word", "header", "nibble_words", "mantissa_words", "block_row",
                         "head_row", "xq_words"],
}

# constants the copies read, as the kernel defines them (dk_pack.py, dk_config.py)
MAGIC_ROW = 0xD4C1
WORD = 32
MAGIC_XQ = 0x58510001
#: the kernel's ``dk_config`` as the copies name it (``C.MATRIX``)
C = SimpleNamespace(MATRIX={"qkv": 0, "o": 1, "gu": 2, "down": 3, "head": 4})


# ---- copied from model/dk_emu.py ------------------------------------------------------


def scale_format(s: np.ndarray, m_w: int = 16, e_bits: int = 8) -> tuple[np.ndarray, int]:
    """Group mantissas and the row exponent of one row's non-negative group scales ``s``
    (contract 3.1, C3, as corrected by PROPOSED P1): the **largest** ``e`` in the int8
    range with ``max_g rne(s_g 2^e) <= 2^m_w - 1``; ``m_g = rne(s_g 2^e)``."""
    s = np.asarray(s, dtype=np.float64)
    top = (1 << m_w) - 1
    lo, hi = -(1 << (e_bits - 1)), (1 << (e_bits - 1)) - 1
    smax = float(np.max(s)) if s.size else 0.0
    if smax == 0.0:
        return np.zeros(s.shape, dtype=np.uint16), 0
    e = int(math.floor(math.log2(top / smax)))
    while e < hi and np.rint(smax * 2.0 ** (e + 1)) <= top:
        e += 1
    while np.rint(smax * 2.0 ** e) > top:
        e -= 1
    e = max(lo, min(hi, e))
    return np.rint(s * 2.0 ** e).astype(np.uint16), e


def quant_block(w: np.ndarray, group: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RTN 4-bit export of float rows ``w`` (the toy's export, model side): per group of
    ``group`` columns ``s = absmax / 7``, codes ``clamp(rne(w / s), -8, 7)``; then the
    hardware scale format. Returns int8 codes, uint16 mantissas, int8 exponents."""
    rows, cols = w.shape
    wg = w.reshape(rows, cols // group, group)
    s = np.max(np.abs(wg), axis=2) / 7.0
    safe = np.where(s == 0, 1.0, s)
    codes = np.clip(np.rint(wg / safe[:, :, None]), -8, 7).astype(np.int8).reshape(rows, cols)
    m = np.zeros(s.shape, dtype=np.uint16)
    e = np.zeros(rows, dtype=np.int8)
    for r in range(rows):
        m[r], e[r] = scale_format(s[r])
    return codes, m, e


def quant_row8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """8-bit per-row export (head, embedding): ``s = absmax / 127``, codes in [-127, 127],
    one mantissa and exponent per row."""
    s = np.max(np.abs(w), axis=1) / 127.0
    safe = np.where(s == 0, 1.0, s)
    codes = np.clip(np.rint(w / safe[:, None]), -127, 127).astype(np.int8)
    m = np.zeros(len(w), dtype=np.uint16)
    e = np.zeros(len(w), dtype=np.int8)
    for r in range(len(w)):
        mm, e[r] = scale_format(s[r:r + 1])
        m[r] = mm[0]
    return codes, m, e


def lin_acc(w: np.ndarray, m: np.ndarray, xd: np.ndarray, group: int) -> np.ndarray:
    """Contract 3.3 / 6.1 ``lin``: ``acc[r] = sum_g m[r, g] sum_{c in g} w[r, c] xd[c]``,
    exact (int64); ``xd = code - z``."""
    wm = w.astype(np.int64) * np.repeat(m.astype(np.int64), group, axis=1)
    return wm @ xd.astype(np.int64)


# ---- copied from model/dk_pack.py -----------------------------------------------------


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
