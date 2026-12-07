"""Shared cocotb drivers for the memory-path module testbenches. They move signals and log
what crossed each interface; every expected value comes from a golden function in
``model/`` (hardware-style G5), never from here."""

from __future__ import annotations

import json
import os
import random
from collections import deque
from typing import Any

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.memory_path.model import config
from agentsparse.harness.memory_path.model.tag_policy import TagPolicy

P = config.params(json.loads(os.environ.get("ASP_TB_PARAMS", "{}")))


async def start_clock_and_reset(dut: Any, clk: str = "clk", rst: str = "rst_n") -> None:
    cocotb.start_soon(Clock(getattr(dut, clk), 10, unit="ns").start())
    getattr(dut, rst).value = 0
    for _ in range(3):
        await RisingEdge(getattr(dut, clk))
    getattr(dut, rst).value = 1


class UnitEnv:
    """Surrounds a unit: a synchronous-read side table, a request responder with random
    ready and latency, and a consumer with random ready. Logs requests (``reqs`` as
    ``(addr, beats)``, ``tagged`` as ``(tag, addr, beats)``), response beats (``rsp_log``
    as ``(cycle, tag)``), output beats, out_last positions and done pulses.

    Responses are **tag-aware** (harness.md): one in-order queue per tag, and whenever the
    response stream is free a seeded :class:`~agentsparse.harness.memory_path.model.
    tag_policy.TagPolicy` (``policy``: ``"random"`` by default, ``"round_robin"``,
    ``"starve:TAG:CYCLES"``, a dict or a policy) picks which ready tag sends the next beat,
    so beats of different tags interleave (mid-request with ``switch = "beat"``) while
    each tag stays in request order. A beat stays offered, unchanged, until ``rsp_ready``.
    ``max_lat`` bounds the random latency of a request; ``p_rsp`` is the chance that the
    stream offers a ready beat in a cycle (gaps). With one tag this is the in-order
    responder of earlier versions, and its random draws are the same."""

    def __init__(self, dut: Any, mem: dict[int, bytes], table: list[int], seed: int,
                 p_req: float = 0.7, p_out: float = 0.8, max_lat: int = 12,
                 policy: Any = None, p_rsp: float = 1.0) -> None:
        self.dut, self.mem, self.table = dut, mem, table
        self.rng = random.Random(seed)
        self.p_req, self.p_out, self.max_lat, self.p_rsp = p_req, p_out, max_lat, p_rsp
        self.policy = TagPolicy.from_spec(policy, seed=seed) or TagPolicy("random", seed)
        self.gap_rng = random.Random(seed + 7919)  # offer gaps; independent of the others
        self.reqs: list[tuple[int, int]] = []
        self.tagged: list[tuple[int, int, int]] = []
        self.rsp_log: list[tuple[int, int]] = []
        self.out: list[bytes] = []
        self.lasts: list[int] = []
        self.dones = 0
        self.cycle = 0

    def _offer(self, queues: dict[int, deque[tuple[int, int, bool]]],
               lock: int | None) -> int | None:
        ready = [t for t, q in queues.items() if q and q[0][0] <= self.cycle]
        if lock is not None:  # switch = "burst": finish the request being returned
            ready = [t for t in ready if t == lock]
        if not ready or (self.p_rsp < 1.0 and self.gap_rng.random() >= self.p_rsp):
            return None
        return self.policy.pick(ready, self.cycle)

    async def run(self, cycles: int) -> None:
        d, bb = self.dut, P["BEAT_BYTES"]
        ob = P["OUT_BYTES"]
        queues: dict[int, deque[tuple[int, int, bool]]] = {}  # tag -> (ready, addr, last)
        cur: int | None = None  # tag whose head beat is offered
        lock: int | None = None
        tbl_next = 0
        for name in ("req_ready", "rsp_valid", "out_ready", "rsp_last", "rsp_tag"):
            getattr(d, name).value = 0
        for _ in range(cycles):
            d.tbl_data.value = tbl_next
            d.req_ready.value = int(self.rng.random() < self.p_req)
            d.out_ready.value = int(self.rng.random() < self.p_out)
            if cur is None:
                cur = self._offer(queues, lock)
            d.rsp_valid.value = int(cur is not None)
            if cur is not None:
                head = queues[cur][0]
                d.rsp_data.value = int.from_bytes(self.mem[head[1]], "little")
                d.rsp_last.value = int(head[2])
                d.rsp_tag.value = cur
            await ReadOnly()
            addr = int(d.tbl_addr.value)
            tbl_next = self.table[addr] if addr < len(self.table) else 0
            if int(d.req_valid.value) and int(d.req_ready.value):
                a, n, t = int(d.req_addr.value), int(d.req_beats.value), int(d.req_tag.value)
                self.reqs.append((a, n))
                self.tagged.append((t, a, n))
                lat = self.cycle + self.rng.randint(1, self.max_lat)
                q = queues.setdefault(t, deque())
                for k in range(n):
                    q.append((lat, a + k * bb, k == n - 1))
            if cur is not None and int(d.rsp_ready.value):
                last = queues[cur].popleft()[2]
                self.rsp_log.append((self.cycle, cur))
                lock = None if last or self.policy.switch == "beat" else cur
                cur = None
            if int(d.out_valid.value) and int(d.out_ready.value):
                self.out.append(int(d.out_data.value).to_bytes(ob, "little"))
                if int(d.out_last.value):
                    self.lasts.append(len(self.out) - 1)
            self.dones += int(d.done.value)
            self.cycle += 1
            await RisingEdge(d.clk)

    def by_tag(self) -> dict[int, list[tuple[int, int]]]:
        """The logged requests per tag, each in issue order."""
        out: dict[int, list[tuple[int, int]]] = {}
        for t, a, n in self.tagged:
            out.setdefault(t, []).append((a, n))
        return out

    def interleaved(self) -> bool:
        """Beats of different tags alternated at least once in the response log."""
        tags = [t for _, t in self.rsp_log]
        return any(a != b for a, b in zip(tags, tags[1:], strict=False))

    async def start_job(self, base: int, cfg_len: int, cfg_user: int) -> None:
        d = self.dut
        d.cfg_base.value, d.cfg_len.value, d.cfg_user.value = base, cfg_len, cfg_user
        d.start.value = 1
        await RisingEdge(d.clk)
        d.start.value = 0
