"""Golden model of ``rtl/mp_checksum.sv``: the order-sensitive checksum of an output stream.

Each beat is folded to 32 bits (XOR of its little-endian 32-bit words); two running sums
modulo 2**32 follow (Fletcher style): ``s1 += fold``, ``s2 += s1``. The checksum is
``s2 << 32 | s1``. ``s2`` weights every beat by its distance from the end, so reordering
beats with different folds changes it; ``s1`` alone would not see order.

**What it cannot see**: the fold is an XOR of the beat's 32-bit
words, so any change that leaves every beat's XOR unchanged leaves the checksum unchanged:
32-bit words swapped (permuted) inside a beat, the same bit flipped in two words of one
beat, a beat's 64-bit halves swapped. Beats out of order and single-bit errors are seen.
A sink-mode or throttled ``bit_exact`` on the card therefore means *checksum-equal* (and
counters equal), not output-equal: :func:`basis` is what a record says it rests on. The
simulation compares every output beat as well (``sim/test_mp_krnl.py``). A
position-sensitive fold needs the RTL changed (``rtl/mp_checksum.sv``) and every bitstream
holding it rebuilt; it has not been done.
"""

from __future__ import annotations

MASK32 = 0xFFFFFFFF


def fold(beat: bytes) -> int:
    """XOR of the beat's 32-bit little-endian words."""
    acc = 0
    for i in range(0, len(beat), 4):
        acc ^= int.from_bytes(beat[i:i + 4], "little")
    return acc


def fletcher64(stream: bytes, beat_bytes: int) -> int:
    """Checksum of ``stream`` (whole beats of ``beat_bytes``)."""
    if len(stream) % beat_bytes:
        raise ValueError("stream is not whole beats")
    s1 = s2 = 0
    for i in range(0, len(stream), beat_bytes):
        s1 = (s1 + fold(stream[i:i + beat_bytes])) & MASK32
        s2 = (s2 + s1) & MASK32
    return (s2 << 32) | s1


def basis(mode: str, *, full_stream: bool = False) -> str:
    """What a job's ``bit_exact`` rests on, in the words its record's note uses: in
    ``drain`` mode the output region read back byte for byte; in ``sink`` and
    ``throttled`` mode the checksum (and counters) only, unless the run compared the full
    output stream as well (``full_stream``: the simulation's tap)."""
    if mode == "drain":
        return "output region read back and compared byte for byte, checksum and counters"
    if full_stream:
        return ("every output beat compared with the golden output (simulation), checksum "
                "and counters")
    return ("checksum-equal only: the XOR-folded Fletcher-64 of the output and the "
            "counters equal the golden ones; the output itself was not compared (the "
            "checksum is blind to 32-bit words swapped inside a beat and to the same bit "
            "flipped in two words of a beat)")
