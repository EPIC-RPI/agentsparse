"""Golden model of ``rtl/op_rd_probe.sv``, the plain reader that calibrates memory: per
frame, the XOR of the beats it reads, and the descriptors that make its read patterns.

A frame is one 32-byte beat: ``OFFSET`` (u32, byte offset into the image), ``COUNT``
(bursts), ``STRIDE`` (bytes between bursts, before the mask), ``MASK`` (u32: burst i
starts at OFFSET + ((i * STRIDE) & MASK)), ``BEATS`` (u8, 1..16 beats a burst). Every
burst must lie in the image, start on a beat and not cross 4 KiB (the shell's port
rules); :func:`rd_probe` refuses a descriptor that breaks one, as the card would read
another engine's memory or hang.
"""

from __future__ import annotations

import numpy as np

from . import config

BEAT = config.params()["BEAT_BYTES"]  # the slot's beat (model/config.py), not a literal
PAGE = 4096


def descriptor(offset: int, count: int, stride: int, mask: int = 0xFFFFFFFF,
               beats: int = 16) -> np.ndarray:
    """One frame of the stream operand (32 bytes)."""
    row = np.zeros(BEAT, dtype=np.uint8)
    row[0:16] = np.frombuffer(np.array([offset, count, stride, mask], dtype="<u4").tobytes(),
                              dtype=np.uint8)
    row[16] = beats
    return row


def sequential(nbytes: int, offset: int = 0, beats: int = 16) -> np.ndarray:
    """A frame that reads ``nbytes`` in order from ``offset`` in bursts of ``beats``."""
    step = beats * BEAT
    if nbytes % step:
        raise ValueError(f"{nbytes} bytes: a multiple of {step}")
    return descriptor(offset, nbytes // step, step, 0xFFFFFFFF, beats)


def scattered(span: int, pages: int, page: int = 512, offset: int = 0,
              step_pages: int = 40503) -> np.ndarray:
    """A frame that reads ``pages`` pages of ``page`` bytes (one burst each) scattered over
    ``span`` bytes (a power of two): page i at ((i * step_pages) mod (span / page)), an
    odd step, so a full sweep visits every page once in a scrambled order."""
    if span & (span - 1) or page & (page - 1) or page > 16 * BEAT:
        raise ValueError("span and page powers of two, a page at most 16 beats")
    if step_pages % 2 == 0:
        raise ValueError("an odd step visits every page")
    return descriptor(offset, pages, step_pages * page, span - 1, page // BEAT)


def addresses(row: np.ndarray) -> tuple[np.ndarray, int]:
    """Byte offsets into the image of one frame's bursts, and their beats."""
    w = np.asarray(row, dtype=np.uint8)[:16].view("<u4").astype(np.uint64)
    off, count, stride, mask = (int(v) for v in w)
    i = np.arange(count, dtype=np.uint64)
    starts = np.uint64(off) + ((i * np.uint64(stride)) & np.uint64(0xFFFFFFFF) & np.uint64(mask))
    return starts.astype(np.int64), int(row[16]) & 0x1F


def rd_probe(x: np.ndarray, img: np.ndarray, **_: object) -> np.ndarray:
    """Per frame of ``x`` (``[frames, 32]`` uint8): the XOR of the 32-byte beats its
    bursts read from ``img`` (uint8), as a 32-byte row."""
    mem = np.asarray(img, dtype=np.uint8).reshape(-1)
    words = mem[:len(mem) - len(mem) % BEAT].view("<u8").reshape(-1, BEAT // 8)
    out = np.zeros((len(x), BEAT), dtype=np.uint8)
    for f, row in enumerate(np.asarray(x, dtype=np.uint8)):
        starts, beats = addresses(row)
        if not len(starts):
            continue
        bad = (starts % BEAT != 0) | ((starts % PAGE) + beats * BEAT > PAGE) \
            | (starts + beats * BEAT > len(mem))
        if not 1 <= beats <= 16 or bad.any():
            a = int(starts[np.argmax(bad)]) if bad.any() else int(starts[0])
            raise ValueError(f"frame {f}: a burst of {beats} beats at {a:#x} is outside "
                             f"the {len(mem)}-byte image, unaligned or crosses 4 KiB")
        acc = np.zeros(BEAT // 8, dtype=np.uint64)
        for b in range(beats):  # beat b of every burst
            acc ^= np.bitwise_xor.reduce(words[starts // BEAT + b], axis=0)
        out[f] = acc.view(np.uint8)
    return out
