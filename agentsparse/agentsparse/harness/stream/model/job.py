"""What one run of a unit in the stream harness is: the frame a unit's golden model is fed,
its expected output, and the coefficients the wrapper's counters turn into.

A unit that runs in this harness ships ``job(point, p) -> StreamJob``: from a point (the
unit's knobs) and the harness parameters it builds the input frame (``words``, ``IN_W``
bits each, ``in_last`` on the final one), ``cfg_user`` and the golden output frame
(``OUT_W``-bit words, ``out_last`` on the final one). Simulation and the memory-path kernel
(``host/protocol.py``) consume the same StreamJob.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .checksum import fletcher


@dataclass
class StreamJob:
    unit: str  # the unit's top module name
    words: list[int]  # input frame, IN_W-bit words
    cfg_user: int
    expected: list[int]  # golden output frame, OUT_W-bit words
    point: dict[str, Any] = field(default_factory=dict)  # the knobs, for records
    workload: str | None = None  # names the data when it is not synthetic (a capture)

    def checksum(self, p: dict[str, Any]) -> int:
        return fletcher(self.expected, p["OUT_W"])


def check(job: StreamJob, p: dict[str, Any]) -> None:
    """Reject a job the harness cannot run as stated."""
    if not job.words:
        raise ValueError("a frame has at least one input word (in_last marks its end)")
    if not job.expected:
        raise ValueError("a job ends with the out_last handshake: the golden output needs "
                         "at least one word (a unit with empty output sends a framing word)")
    if any(not 0 <= w < 1 << p["IN_W"] for w in job.words):
        raise ValueError(f"an input word does not fit IN_W={p['IN_W']}")
    if any(not 0 <= w < 1 << p["OUT_W"] for w in job.expected):
        raise ValueError(f"an expected word does not fit OUT_W={p['OUT_W']}")
    if not 0 <= job.cfg_user < 1 << p["CFG_W"]:
        raise ValueError("cfg_user out of range")


def expected_counters(job: StreamJob) -> dict[str, int]:
    """The counters that are a function of the job alone (the rest are timing)."""
    return {"in_beats": len(job.words), "out_beats": len(job.expected)}


def derived(counters: dict[str, int], p: dict[str, Any], clk_mhz: float | None = None
            ) -> dict[str, float]:
    """The contract's coefficients from the wrapper's counters: words per busy cycle in and
    out, the first-in to first-out latency, time and bandwidth at the clock."""
    cyc = counters["busy_cycles"]
    mhz = clk_mhz or p["CLK_MHZ"]
    seconds = cyc / (mhz * 1e6) if cyc else 0.0
    return {
        "in_beats_per_cycle": counters["in_beats"] / cyc if cyc else 0.0,
        "out_beats_per_cycle": counters["out_beats"] / cyc if cyc else 0.0,
        "latency_cycles": counters["latency_cycles"],
        "time_us": seconds * 1e6,
        "in_gbps": counters["in_beats"] * p["IN_BYTES"] / seconds / 1e9 if seconds else 0.0,
        "out_gbps": counters["out_beats"] * p["OUT_BYTES"] / seconds / 1e9 if seconds else 0.0,
    }


def input_frame(point: dict[str, Any], p: dict[str, Any], default_n: int = 4096
                ) -> tuple[list[int], str | None]:
    """The input frame a point asks for, and its workload name: a captured tensor replayed
    through ``bridge`` (knobs ``capture``, ``role``, ``spec``, ``limit``; paths relative to
    the study root are resolved by the caller) or ``n`` seeded random words (``seed``)."""
    from . import capture, words

    if point.get("capture"):
        return capture.words(point["capture"], p, role=point.get("role", "input"),
                             spec=point.get("spec"), limit=point.get("limit"))
    return words.random_words(int(point.get("n", default_n)), p["IN_W"],
                              int(point.get("seed", 0))), None
