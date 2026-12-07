"""Golden model of ``rtl/st_checksum.sv``: the order-sensitive checksum of an output stream.

Each word is folded to 32 bits (XOR of its 32-bit chunks, the word zero-extended to whole
chunks); two running sums modulo 2**32 follow: ``s1 += fold``, ``s2 += s1``. The checksum
is ``s2 << 32 | s1``, the memory-path harness's Fletcher form on words of any width.

**What it cannot see**: the fold is an XOR of the word's 32-bit
chunks, so a word whose chunks are permuted (the two halves of a 64-bit word swapped) or
that has the same bit flipped in two chunks folds to the same value and the checksum does
not change. Words out of order and single-bit errors are seen. A stream-kernel
``bit_exact`` that rests on this checksum (the unit-side status window, on the card) means
checksum-equal; the simulations compare the words themselves as well
(``sim/test_st_top.py``, and the memory-path tap in ``sim/test_st_krnl.py``).
"""

from __future__ import annotations

MASK32 = 0xFFFFFFFF


def fold(word: int, width: int) -> int:
    """XOR of the word's 32-bit chunks, low chunk first."""
    acc = 0
    for k in range(-(-width // 32)):
        acc ^= (word >> (32 * k)) & MASK32
    return acc


def fletcher(words: list[int], width: int) -> int:
    """Checksum of a stream of ``width``-bit words."""
    s1 = s2 = 0
    for w in words:
        s1 = (s1 + fold(w, width)) & MASK32
        s2 = (s2 + s1) & MASK32
    return (s2 << 32) | s1
