"""Shared cocotb drivers of the stream harness: a traffic source on ``in_*`` and a consumer
on ``out_*``, in the modes of ``model/traffic.py``. They move signals and log what crossed
each interface; every expected value comes from a golden function in ``model/``
(hardware-style G5). The protocol monitor (``harness/lib/monitor.py``) is attached to both
streams by :meth:`StreamEnv.watch`."""

from __future__ import annotations

from typing import Any

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness import reset
from agentsparse.harness.lib.monitor import Monitor, attach
from agentsparse.harness.stream.model import config, traffic

P = config.env_params()


async def start_clock_and_reset(dut: Any, clk: str = "clk", rst: str = "rst_n") -> None:
    cocotb.start_soon(Clock(getattr(dut, clk), 10, unit="ns").start())
    for name in ("in_valid", "out_ready", "start"):
        if hasattr(dut, name):
            getattr(dut, name).value = 0
    reset.follow(dut, clk, rst)  # a unit's rst_ni, as the shell drives it
    getattr(dut, rst).value = 0
    for _ in range(3):
        await RisingEdge(getattr(dut, clk))
    getattr(dut, rst).value = 1


class StreamEnv:
    """Feeds one frame (``words``, ``in_last`` on the final one) into ``in_*`` and takes
    the unit's output from ``out_*`` until the ``out_last`` handshake. ``source`` /
    ``consumer`` and their ``pattern`` / ``prob`` are the modes of ``model/traffic.py``,
    seeded by ``seed``. Logs ``out`` (words), ``lasts`` (indices with ``out_last``),
    ``in_cycles`` / ``out_cycles`` (cycle of each handshake, 0 = the first driven
    cycle)."""

    def __init__(self, dut: Any, words: list[int], *, source: str = "full",
                 consumer: str = "sink", seed: int = 0, source_pattern: int | None = None,
                 source_prob: float | None = None, throttle: int | None = None,
                 ready_prob: float | None = None, max_cycles: int | None = None) -> None:
        self.dut, self.words = dut, list(words)
        self.max_cycles = max_cycles or 64 * len(words) + 256
        n = self.max_cycles
        self.offers = traffic.offer_pattern(
            source, n, pattern=source_pattern or traffic.DEFAULT_PATTERN,
            prob=source_prob or traffic.DEFAULT_PROB, seed=seed)
        self.readies = traffic.ready_pattern(
            consumer, n, pattern=throttle or traffic.DEFAULT_PATTERN,
            prob=ready_prob or traffic.DEFAULT_PROB, seed=seed)
        self.out: list[int] = []
        self.lasts: list[int] = []
        self.in_cycles: list[int] = []
        self.out_cycles: list[int] = []
        self.cycles = 0

    def watch(self, **kw: Any) -> Monitor:
        """The valid/ready rules on ``in`` and ``out`` (and anything ``kw`` adds)."""
        return attach(self.dut, streams=["in", "out"], **kw)

    async def run(self) -> None:
        """Drive until the out_last handshake (then one more edge); raises on timeout."""
        d = self.dut
        nxt = 0
        offered = False
        for k in range(self.max_cycles):
            if not offered and nxt < len(self.words) and self.offers[k]:
                offered = True
            d.in_valid.value = int(offered)
            if offered:
                d.in_data.value = self.words[nxt]
                d.in_last.value = int(nxt == len(self.words) - 1)
            d.out_ready.value = int(self.readies[k])
            await ReadOnly()
            if offered and int(d.in_ready.value):
                self.in_cycles.append(k)
                nxt += 1
                offered = False
            ended = False
            if int(d.out_valid.value) and self.readies[k]:
                self.out.append(int(d.out_data.value))
                self.out_cycles.append(k)
                if int(d.out_last.value):
                    self.lasts.append(len(self.out) - 1)
                    ended = True
            await RisingEdge(d.clk)
            if ended:
                d.in_valid.value = 0
                d.out_ready.value = 0
                self.cycles = k + 1
                return
        raise AssertionError(f"no out_last within {self.max_cycles} cycles "
                             f"({nxt}/{len(self.words)} words in, {len(self.out)} out)")
