"""Verbatim copy of the decode-kernel packer's S8 writer (``model/dk_pack.py`` at
``SOURCE_COMMIT``): the golden word layout of ``d_quant``'s ``xq`` output (kernel contract
3.2, S8). Do not edit: re-vendor instead (``model/test_dk_vendor.py``).
"""

from __future__ import annotations

SOURCE_STUDY = "decode-kernel"
SOURCE_COMMIT = "ba32df0c223830dfe2dd3464e68e73666f749172"
SOURCE_FILE = "model/dk_pack.py"
SOURCE_SHA256 = "a4c48e0f53609d334e7aa068e3285fa074931eb13bd7bed8b235e6b6d06b9091"
COPIED = ['WORD', 'MAGIC_XQ', 'xq_words']


WORD = 32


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
