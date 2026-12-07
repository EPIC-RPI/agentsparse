"""The stream harness's traffic: when the source offers words and when the consumer is ready.

Source modes (``SOURCE_MODES``) decide in which cycles the source may **start** offering
its next word; once offered, a word stays on ``in_data`` with ``in_valid`` high until the
unit takes it (the valid/ready rule):

- ``full``: every cycle (full rate);
- ``pattern``: the cycles whose bit ``k % 32`` of a 32-bit pattern is set (gaps by pattern);
- ``random``: each cycle with probability ``prob``, seeded.

What the words are is the job's business (random words, or a captured tensor replayed
through ``bridge``: ``model/capture.py``).

Consumer modes (``CONSUMER_MODES``) set ``out_ready``:

- ``sink``: always ready;
- ``throttled``: bit ``k % 32`` of a pattern (a narrower consumer);
- ``check``: random with probability ``prob``, seeded (back-pressure at every phase).

The output is compared word for word with the golden model in every mode.
Cycle 0 is the first cycle after the job's ``start`` pulse.
"""

from __future__ import annotations

import random

from .config import CONSUMER_MODES, SOURCE_MODES

DEFAULT_PATTERN = 0xAAAAAAAA  # every other cycle
DEFAULT_PROB = 0.7


def _bits(pattern: int, n: int) -> list[bool]:
    return [bool((pattern >> (k % 32)) & 1) for k in range(n)]


def offer_pattern(mode: str, n: int, *, pattern: int = DEFAULT_PATTERN,
                  prob: float = DEFAULT_PROB, seed: int = 0) -> list[bool]:
    """For the first ``n`` cycles: may the source start offering a new word?"""
    if mode not in SOURCE_MODES:
        raise ValueError(f"source mode {mode!r}: one of {SOURCE_MODES}")
    if mode == "full":
        return [True] * n
    if mode == "pattern":
        if not pattern & 0xFFFFFFFF:
            raise ValueError("a source pattern needs at least one bit set")
        return _bits(pattern, n)
    rng = random.Random(seed)
    return [rng.random() < prob for _ in range(n)]


def ready_pattern(mode: str, n: int, *, pattern: int = DEFAULT_PATTERN,
                  prob: float = DEFAULT_PROB, seed: int = 0) -> list[bool]:
    """``out_ready`` for the first ``n`` cycles."""
    if mode not in CONSUMER_MODES:
        raise ValueError(f"consumer mode {mode!r}: one of {CONSUMER_MODES}")
    if mode == "sink":
        return [True] * n
    if mode == "throttled":
        if not pattern & 0xFFFFFFFF:
            raise ValueError("a throttle pattern needs at least one bit set")
        return _bits(pattern, n)
    rng = random.Random(seed + 104729)  # independent of a random source with the same seed
    return [rng.random() < prob for _ in range(n)]


def spec_of(run: dict) -> dict:
    """The traffic settings of one points-file entry, defaults filled in (for records)."""
    src = run.get("source", "full")
    con = run.get("consumer", "sink")
    out = {"source": src, "consumer": con}
    if src == "pattern":
        out["source_pattern"] = int(run.get("source_pattern", DEFAULT_PATTERN))
    if src == "random":
        out["source_prob"] = float(run.get("source_prob", DEFAULT_PROB))
    if con == "throttled":
        out["throttle"] = int(run.get("throttle", DEFAULT_PATTERN))
    if con == "check":
        out["ready_prob"] = float(run.get("ready_prob", DEFAULT_PROB))
    return out
