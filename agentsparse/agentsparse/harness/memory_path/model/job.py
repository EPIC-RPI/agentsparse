"""What one run of a unit in the memory-path harness is: the job a unit's golden model
produces, and the expectations the wrapper and the host check against.

A unit that wants to run in this harness ships a ``job(point, p) -> Job`` function (see
``passthrough.job`` and ``index_gather.job``): from a point (a dict of the unit's knobs) and
the harness parameters it builds the data image, the side-table words, ``cfg_len`` and
``cfg_user``, and the golden output stream. The simulation environment and the card host
both consume a Job the same way, so the unit is checked identically on both tiers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .checksum import fletcher64


@dataclass
class Job:
    unit: str  # the unit's top module name
    image: bytes  # job data; placed at cfg_base, which is page aligned
    cfg_len: int
    cfg_user: int
    expected: bytes  # golden output stream, out_last on its last beat
    table: list[int] = field(default_factory=list)  # side-table words from address 0
    requests: list[tuple[int, int]] | None = None  # golden (byte offset from base, beats)
    point: dict[str, Any] = field(default_factory=dict)  # the knobs, for records
    # A unit with several streams states its requests per tag (each tag's list in issue
    # order); the order across tags is the unit's timing, not part of its function.
    tag_requests: dict[int, list[tuple[int, int]]] | None = None

    def out_beats(self, p: dict[str, Any]) -> int:
        """Output beats: handshakes of the ``OUT_W``-bit output stream."""
        return len(self.expected) // p["OUT_BYTES"]

    def checksum(self, p: dict[str, Any]) -> int:
        return fletcher64(self.expected, p["OUT_BYTES"])

    def all_requests(self) -> list[tuple[int, int]] | None:
        """Every golden request (tags in order, when stated per tag)."""
        if self.tag_requests is not None:
            return [r for t in sorted(self.tag_requests) for r in self.tag_requests[t]]
        return self.requests


def pad_out(stream: bytes, p: dict[str, Any]) -> bytes:
    """A unit's output stream as the harness sees it: whole ``OUT_W`` beats, the last one
    zero-filled above the stream's end (what the library's ``asp_width`` emits for a
    partial beat)."""
    ob = p["OUT_BYTES"]
    return stream + bytes(-len(stream) % ob)


def check(job: Job, p: dict[str, Any]) -> None:
    """Reject a job the harness cannot run as stated."""
    bb = p["BEAT_BYTES"]
    if len(job.image) % bb:
        raise ValueError("the image must be whole beats")
    if len(job.expected) % p["OUT_BYTES"]:
        raise ValueError(f"expected output must be whole {p['OUT_W']}-bit output beats "
                         "(model/job.py::pad_out)")
    if job.requests is not None and job.tag_requests is not None:
        raise ValueError("state requests or tag_requests, not both")
    for tag in job.tag_requests or {}:
        if not 0 <= tag < 1 << p["TAG_W"]:
            raise ValueError(f"tag {tag} does not fit TAG_W={p['TAG_W']}")
    if len(job.table) > 1 << p["TBL_AW"]:
        raise ValueError(f"side table holds {1 << p['TBL_AW']} words, job has {len(job.table)}")
    if not 0 <= job.cfg_len < 1 << p["LEN_W"] or not 0 <= job.cfg_user < 1 << p["CFG_W"]:
        raise ValueError("cfg_len or cfg_user out of range")
    for word in job.table:
        if not 0 <= word < 1 << p["TBL_DW"]:
            raise ValueError("side-table word out of range")
    for off, beats in job.all_requests() or []:
        if not 1 <= beats <= p["MAX_BURST"] or off % bb:
            raise ValueError(f"golden request ({off}, {beats}) breaks the interface")
        if off % p["PAGE_BYTES"] + beats * bb > p["PAGE_BYTES"]:
            raise ValueError(f"golden request ({off}, {beats}) crosses a page")


def expected_counters(job: Job, p: dict[str, Any]) -> dict[str, int]:
    """The counters that are a function of the job alone (the rest are timing)."""
    out = {"out_beats": job.out_beats(p), "checksum": job.checksum(p)}
    reqs = job.all_requests()
    if reqs is not None:
        beats = sum(b for _, b in reqs)
        out.update(requests=len(reqs), beats_requested=beats, beats_delivered=beats)
    return out


def derived(counters: dict[str, int], p: dict[str, Any], clk_mhz: float | None = None
            ) -> dict[str, float]:
    """The contract's coefficients from the wrapper's counters."""
    cyc = counters["busy_cycles"]
    mhz = clk_mhz or p["CLK_MHZ"]
    beats = counters["beats_delivered"]
    reqs = counters["requests"]
    seconds = cyc / (mhz * 1e6) if cyc else 0.0
    return {
        "port_efficiency": beats / cyc if cyc else 0.0,
        "beats_per_request": beats / reqs if reqs else 0.0,
        "requests": reqs,
        "gbps": beats * p["BEAT_BYTES"] / seconds / 1e9 if seconds else 0.0,
        "time_us": seconds * 1e6,
        "occ_mean": counters.get("occ_sum", 0) / cyc if cyc else 0.0,
        "out_efficiency": counters["out_beats"] / cyc if cyc else 0.0,
    }
