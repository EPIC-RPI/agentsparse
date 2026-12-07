"""cocotb helpers of the sequencer's module benches (``tb/op_seq_*``): a clock and reset
with every AXI-Lite master and slave already idle, cocotbext-axi AXI-Lite masters and RAMs
on flat-port prefixes with random pauses on every channel, and a valid/ready source that
holds an item until it is taken (inputs written after the falling edge, handshakes decided
at ReadOnly, as every bench of the harness)."""

from __future__ import annotations

import json
import os
import random
from typing import Any

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly, RisingEdge
from cocotbext.axi import AxiLiteBus, AxiLiteMaster, AxiLiteRam

CFG: dict[str, Any] = json.loads(os.environ.get("ASP_TB_SEQ", "{}"))


def rng(seed: int) -> random.Random:
    return random.Random(int(os.environ.get("ASP_SEED", "1")) * 7919 + seed)


def _pause(r: random.Random, p: float):
    while True:
        yield r.random() < p


def pauses(port: Any, r: random.Random, p: float) -> None:
    """Random pauses (probability ``p`` per cycle) on every channel of a cocotbext port."""
    for side in ("write_if", "read_if"):
        part = getattr(port, side, None)
        for ch in ("aw_channel", "w_channel", "b_channel", "ar_channel", "r_channel"):
            chan = getattr(part, ch, None) if part is not None else None
            if chan is not None and p > 0:
                chan.set_pause_generator(_pause(random.Random(r.random()), p))


def master(dut: Any, prefix: str) -> AxiLiteMaster:
    return AxiLiteMaster(AxiLiteBus.from_prefix(dut, prefix), dut.clk, dut.rst_n,
                         reset_active_level=False)


def ram(dut: Any, prefix: str, size: int = 4096) -> AxiLiteRam:
    return AxiLiteRam(AxiLiteBus.from_prefix(dut, prefix), dut.clk, dut.rst_n,
                      reset_active_level=False, size=size)


async def reset(dut: Any, low: tuple[str, ...] = (), cycles: int = 4) -> None:
    """Clock, ``low`` inputs at 0, reset for ``cycles`` cycles (``rst_ni``, when the
    module has one, follows ``rst_n`` as the shell drives it); returns after a rising
    edge."""
    from agentsparse.harness import reset as rst

    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for name in low:
        getattr(dut, name).value = 0
    rst.follow(dut, "clk", "rst_n")
    dut.rst_n.value = 0
    for _ in range(cycles):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    for _ in range(2):
        await RisingEdge(dut.clk)


async def source(dut: Any, prefix: str, items: list[dict[str, int]], r: random.Random,
                 idle_p: float = 0.3, taken: list[tuple[int, dict[str, int]]] | None = None,
                 clock: list[int] | None = None) -> None:
    """Offer ``items`` (``{field: value}``) on ``<prefix>_valid`` / ``_ready`` /
    ``<prefix>_<field>`` one at a time, held until taken; ``taken`` gets ``(cycle,
    item)`` for each transfer (``clock[0]``: a cycle count the caller keeps)."""
    valid = getattr(dut, f"{prefix}_valid")
    ready = getattr(dut, f"{prefix}_ready")
    valid.value = 0
    for item in items:
        await FallingEdge(dut.clk)
        while r.random() < idle_p:
            await FallingEdge(dut.clk)
        for k, v in item.items():
            getattr(dut, f"{prefix}_{k}").value = v
        valid.value = 1
        while True:  # decided after the falling edge, when every input of the cycle is set
            await ReadOnly()
            ok = int(ready.value)
            await RisingEdge(dut.clk)
            if ok:
                if taken is not None:
                    taken.append((clock[0] if clock else 0, item))
                break
            await FallingEdge(dut.clk)
        await FallingEdge(dut.clk)
        valid.value = 0


async def count_cycles(dut: Any, clock: list[int]) -> None:
    while True:
        await RisingEdge(dut.clk)
        clock[0] += 1
