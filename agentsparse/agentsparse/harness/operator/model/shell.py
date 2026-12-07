"""Golden model of the operator shell: the call state of ``rtl/op_control.sv`` and what
one call must produce (output bytes, result word, checksum, the counters that are a
function of the call alone). The simulation and the card runtime judge a call with
:func:`judge`, so both tiers are checked the same way."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from agentsparse.harness.memory_path.model.checksum import fletcher64


def control(cycles: Iterable[dict[str, Any]], calls_bits: int = 16) -> list[dict[str, int]]:
    """Per cycle: ``start`` (a START write that is not ignored), ``run``, ``busy`` and the
    completed-call count, from the inputs ``csr_start``, ``done``, ``drain_idle``,
    ``csum_idle`` (missing keys: ``csr_start``/``done`` 0, idles 1). Values are those
    seen during the cycle (registers before the edge). A START is tested against busy as
    it was the cycle before, or the cycle of a start (``busy_q``)."""
    run = calls = busy_q = 0
    out = []
    for ev in cycles:
        busy = int(run or not ev.get("drain_idle", 1) or not ev.get("csum_idle", 1))
        start = int(bool(ev.get("csr_start")) and not busy_q)
        out.append({"start": start, "run": run, "busy": busy, "calls": calls})
        done = int(bool(ev.get("done")))
        calls = (calls + (run & done)) % (1 << calls_bits)
        run = int(start or (run and not done))
        busy_q = int(busy or start)
    return out


def checksum(beats: list[bytes], beat_bytes: int) -> int:
    """Golden model of ``rtl/op_checksum.sv``: the memory-path checksum of the output beats
    in order (the shell's extra register delays it, it does not change it)."""
    return fletcher64(b"".join(beats), beat_bytes)


def active_cycles(cycles: Iterable[dict[str, Any]]) -> int:
    """Golden model of ``rtl/op_active.sv``: the cycles of a call (``run`` high) in which
    the resident port is in use: ``occupancy`` > 0, ``arvalid`` or ``rvalid``; ``clear``
    (the call's start) zeroes the count."""
    n = 0
    for ev in cycles:
        if ev.get("clear"):
            n = 0
        elif ev.get("run") and (ev.get("occupancy", 0) or ev.get("arvalid")
                                or ev.get("rvalid")):
            n += 1
    return n


def read_requests(base: int, nbytes: int, p: dict[str, Any]) -> list[tuple[int, int]]:
    """The feeder's read requests for a stream operand (``mp_passthrough``: maximum-length
    sequential requests cut at page ends)."""
    bb, page = p["BEAT_BYTES"], p["PAGE_BYTES"]
    out, addr, left = [], base, nbytes // bb
    while left:
        n = min(p["MAX_BURST"], left, (page - addr % page) // bb)
        out.append((addr, n))
        addr += n * bb
        left -= n
    return out


@dataclass
class Call:
    """One call of a unit in the slot, as bytes: the stream operand, the frame size, the
    output region's capacity and the output the unit must produce (whole beats)."""

    unit: str
    frames: int
    frame_bytes: int
    cfg_user: int
    stream: bytes  # operand 0, whole beats
    expected: bytes  # the unit's full output stream, whole beats
    out_bytes: int  # capacity of the output region
    requests: list[tuple[int, int]] | None = None  # golden resident requests (absolute)
    point: dict[str, Any] = field(default_factory=dict)


def expected_counters(call: Call, p: dict[str, Any], stream_base: int = 0) -> dict[str, int]:
    """Counters, result and checksum that are a function of the call alone (the rest are
    timing)."""
    bb = p["BEAT_BYTES"]
    feed = read_requests(stream_base, len(call.stream), p)
    out: dict[str, int] = {
        "in_beats": len(call.stream) // bb,
        "in_requests": len(feed),
        "in_beats_requested": len(call.stream) // bb,
        "in_beats_delivered": len(call.stream) // bb,
        "out_beats": len(call.expected) // bb,
        "result": len(call.expected),
        "checksum": fletcher64(call.expected, bb),
    }
    if call.requests is not None:
        beats = sum(n for _, n in call.requests)
        out.update(res_requests=len(call.requests), res_beats_requested=beats,
                   res_beats_delivered=beats)
    return out


def judge(call: Call, raw: dict[str, Any], p: dict[str, Any],
          written: bytes | None) -> dict[str, Any]:
    """Compare one call's hardware read-back (``raw``: ``counters``, ``result``,
    ``checksum``, ``status``) and the output region (``written``) with the golden call."""
    want = expected_counters(call, p)
    got = {**raw["counters"], "result": raw["result"], "checksum": raw["checksum"]}
    mismatches = [f"{k}: hardware {got.get(k)} != golden {v}" for k, v in want.items()
                  if k != "in_requests" and got.get(k) != v]
    c = raw["counters"]
    if c.get("busy_cycles") != c.get("in_busy_cycles"):
        mismatches.append("the two counter sets disagree on busy_cycles")
    act = c.get("res_active_cycles")
    if act is not None and not c.get("res_beats_delivered", 0) <= act <= c["busy_cycles"]:
        mismatches.append(f"res_active_cycles {act} outside [resident beats, busy cycles]")
    keep = min(len(call.expected), call.out_bytes)
    if written is not None and written[:keep] != call.expected[:keep]:
        bad = next(i for i in range(keep) if written[i] != call.expected[i])
        mismatches.append(f"output differs from golden at byte {bad}")
    if not raw.get("status", 0) & 8:
        mismatches.append("the feeder still holds input (the unit took fewer beats)")
    return {"bit_exact": not mismatches, "mismatches": mismatches,
            "counters": raw["counters"], "result": raw["result"],
            "checksum": raw["checksum"], "expected": want}
