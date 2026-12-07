"""Words of a stream as the harness handles them: Python ints of a stated width, lane 0 (the
first byte) in the low bits, and their re-cut between widths (the library's ``asp_width``,
``harness/lib/model/asp_width.py``, works on bytes; these helpers convert)."""

from __future__ import annotations

import random

from agentsparse.harness.lib.model.asp_width import adapt


def to_bytes(words: list[int], width: int) -> list[bytes]:
    """Each word as ``width / 8`` little-endian bytes."""
    nb = width // 8
    return [int(w).to_bytes(nb, "little") for w in words]


def from_bytes(chunks: list[bytes]) -> list[int]:
    return [int.from_bytes(c, "little") for c in chunks]


def recut(words: list[int], in_w: int, out_w: int) -> list[int]:
    """A frame of ``in_w``-bit words re-cut to ``out_w``-bit words (``last`` on the frame's
    final word): packing zero-fills a partial last word, serialising leaves the low lane
    first, equal widths change nothing."""
    if not words:
        return []
    out, _ = adapt(to_bytes(words, in_w), [False] * (len(words) - 1) + [True],
                   in_w // 8, out_w // 8)
    return from_bytes(out)


def random_words(n: int, width: int, seed: int) -> list[int]:
    rng = random.Random(seed)
    return [rng.getrandbits(width) for _ in range(n)]
