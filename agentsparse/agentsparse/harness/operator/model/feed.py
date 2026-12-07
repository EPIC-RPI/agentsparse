"""Golden models of the shell's stream ends: ``rtl/op_feed.sv`` (the stream operand as
framed input beats) and ``rtl/op_out_gate.sv`` (the output beats the drain writes)."""

from __future__ import annotations

from typing import Any


def frames(stream: bytes, frame_bytes: int, beat_bytes: int) -> list[tuple[bytes, bool]]:
    """The input stream ``op_feed`` presents: every beat of ``stream`` in order, with
    ``in_last`` on the last beat of every ``frame_bytes``-byte frame."""
    if len(stream) % beat_bytes or frame_bytes % beat_bytes or frame_bytes <= 0:
        raise ValueError("the stream and its frames must be whole beats")
    per = frame_bytes // beat_bytes
    beats = [stream[i:i + beat_bytes] for i in range(0, len(stream), beat_bytes)]
    return [(b, (k % per) == per - 1) for k, b in enumerate(beats)]


def gate(out_beats: list[tuple[bytes, bool]], n_frames: int, out_bytes: int,
         beat_bytes: int) -> dict[str, Any]:
    """What ``op_out_gate`` passes to the drain: the first ``out_bytes // beat_bytes``
    beats (the rest are dropped), and the beat the drain treats as last (the call's last
    frame ends, or the region fills)."""
    cap = out_bytes // beat_bytes
    written: list[bytes] = []
    last_at: int | None = None
    frame = 0
    for k, (beat, last) in enumerate(out_beats):
        if k < cap:
            written.append(beat)
            if last_at is None and ((last and frame == n_frames - 1) or k == cap - 1):
                last_at = k
        frame += int(last)
    return {"written": b"".join(written), "dropped": max(0, len(out_beats) - cap),
            "last_at": last_at}
