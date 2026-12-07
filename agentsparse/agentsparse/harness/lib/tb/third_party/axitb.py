"""AXI4 helpers for the benches of the vendored PULP axi cells: a cocotbext-axi master on
the fixture's ``s_axi`` port, a cocotbext-axi RAM on its ``m_axi`` port, random pauses on
every channel of both, and a shadow memory every read is checked against."""

from __future__ import annotations

import random
from typing import Any

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ClockCycles, RisingEdge
from cocotbext.axi import AxiBus, AxiMaster, AxiRam

RAM_BYTES = 1 << 16


def _pause(r: random.Random, p: float):
    while True:
        yield r.random() < p


def set_pauses(port: Any, r: random.Random, p: float) -> None:
    for side in ("write_if", "read_if"):
        part = getattr(port, side, None)
        for ch in ("aw_channel", "w_channel", "b_channel", "ar_channel", "r_channel"):
            chan = getattr(part, ch, None) if part is not None else None
            if chan is not None and p > 0:
                chan.set_pause_generator(_pause(random.Random(r.random()), p))


async def setup(dut: Any, *, period_ns: int = 10) -> tuple[AxiMaster, AxiRam]:
    cocotb.start_soon(Clock(dut.clk, period_ns, unit="ns").start())
    master = AxiMaster(AxiBus.from_prefix(dut, "s_axi"), dut.clk, dut.rst_n,
                       reset_active_level=False)
    ram = AxiRam(AxiBus.from_prefix(dut, "m_axi"), dut.clk, dut.rst_n,
                 reset_active_level=False, size=RAM_BYTES)
    dut.rst_n.value = 0
    await ClockCycles(dut.clk, 4)
    dut.rst_n.value = 1
    await ClockCycles(dut.clk, 2)
    return master, ram


async def traffic(master: AxiMaster, r: random.Random, shadow: bytearray, *, ops: int,
                  max_len: int, bus_bytes: int, concurrent: int = 4) -> int:
    """Random writes (unaligned starts, any length up to ``max_len`` bytes, never crossing
    a 4 KiB boundary) and reads, ``concurrent`` at a time, each read checked against
    ``shadow`` (a ``bytearray(RAM_BYTES)`` the caller keeps across calls, as the RAM
    keeps its contents). Returns the bytes moved."""
    moved = 0

    async def one(k: int) -> None:
        nonlocal moved
        for _ in range(ops):
            length = r.randint(1, max_len)
            base = 0x1000 * (k + 1)  # each worker its own 4 KiB page: no read/write race
            start = base + r.randint(0, 0x1000 - length)
            if r.random() < 0.5:
                data = bytes(r.getrandbits(8) for _ in range(length))
                await master.write(start, data)
                shadow[start:start + length] = data
            else:
                got = await master.read(start, length)
                assert bytes(got.data) == bytes(shadow[start:start + length]), (
                    f"read {start:#x}+{length}: data differs from the shadow memory")
            moved += length

    tasks = [cocotb.start_soon(one(k)) for k in range(concurrent)]
    for t in tasks:
        await t
    return moved


async def watch_lengths(dut: Any, prefix: str, seen: list[tuple[str, int]]) -> None:
    """Record (channel, len) of every AW and AR transfer on ``prefix``."""
    while True:
        await RisingEdge(dut.clk)
        for ch in ("aw", "ar"):
            if int(getattr(dut, f"{prefix}_{ch}valid").value) and int(
                    getattr(dut, f"{prefix}_{ch}ready").value):
                seen.append((ch, int(getattr(dut, f"{prefix}_{ch}len").value)))
