"""Behavioural environment of ``replay_core`` for cocotb tests.

The host side of the core: write RAM words through the load port, pulse ``start``, count
cycles to ``done``, read the result RAM. Nothing here computes an expected value.
"""

from __future__ import annotations

from typing import Any

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer


def to_signed(raw: int, width: int) -> int:
    return raw - (1 << width) if raw >= 1 << (width - 1) else raw


async def _drive_edge(dut: Any) -> None:
    """Advance to just after the next rising edge, where inputs may be changed."""
    await RisingEdge(dut.clk)
    await Timer(1, unit="ns")


async def reset(dut: Any) -> None:
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    for sig in (dut.ld_en, dut.ld_wt, dut.ld_addr, dut.ld_data, dut.start, dut.cfg_chunks,
                dut.cfg_rows, dut.res_addr):
        sig.value = 0
    dut.rst_n.value = 0
    for _ in range(3):
        await _drive_edge(dut)
    dut.rst_n.value = 1
    await _drive_edge(dut)


async def load(dut: Any, words: list[int], *, weights: bool) -> None:
    """Write ``words`` from address 0 into the weight or the activation RAM."""
    dut.ld_wt.value = int(weights)
    for addr, word in enumerate(words):
        dut.ld_en.value = 1
        dut.ld_addr.value = addr
        dut.ld_data.value = word
        await _drive_edge(dut)
    dut.ld_en.value = 0


async def run_job(dut: Any, chunks: int, rows: int, *, timeout: int = 1 << 20) -> int:
    """Start one job and return the cycles from the cycle ``start`` is high to the cycle
    ``done`` is high (the quantity of model/replay.py::job_cycles)."""
    dut.cfg_chunks.value = chunks
    dut.cfg_rows.value = rows
    dut.start.value = 1
    await RisingEdge(dut.clk)  # the start cycle ends here
    await Timer(1, unit="ns")
    dut.start.value = 0
    cycles = 1
    while True:
        await ReadOnly()
        if int(dut.done.value):
            await Timer(1, unit="ns")  # leave the read-only phase, still in the done cycle
            return cycles
        await RisingEdge(dut.clk)
        await Timer(1, unit="ns")
        cycles += 1
        if cycles > timeout:
            raise TimeoutError(f"no done after {timeout} cycles")


async def read_results(dut: Any, rows: int, width: int) -> list[int]:
    """Read result words 0 .. rows-1 (signed)."""
    out = []
    for addr in range(rows):
        dut.res_addr.value = addr
        await _drive_edge(dut)
        await ReadOnly()
        out.append(to_signed(int(dut.res_data.value), width))
        await Timer(1, unit="ns")
    return out
