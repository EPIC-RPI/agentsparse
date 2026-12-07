"""Shared cocotb helpers for the benches of the vendored cells (tb/third_party/).

Every driver keeps the grid of :class:`agentsparse.flow.tb.Bench`: inputs are written just
after a falling edge, sampled at ``ReadOnly``, and a transfer happens at the next rising
edge when valid and ready were both high at that sample. Parameters come from
``ASP_TB_PARAMS`` (JSON), as for the library's own benches.
"""

from __future__ import annotations

import json
import os
import random
from typing import Any

from cocotb.triggers import FallingEdge, ReadOnly

from agentsparse.flow.tb import Bench, value_of

P: dict[str, Any] = json.loads(os.environ.get("ASP_TB_PARAMS", "{}"))


def rng(seed: int = 1) -> random.Random:
    return random.Random(int(os.environ.get("ASP_SEED", "1")) * 7919 + seed)


def bits(value: Any, lo: int, width: int) -> int:
    return (int(value) >> lo) & ((1 << width) - 1)


async def vec_source(dut: Any, prefix: str, lanes: list[list[int]], width: int, *,
                     idle_p: float, r: random.Random) -> list[list[int]]:
    """Drive ``<prefix>_valid[k]`` / ``<prefix>_data[k*width +: width]`` for every lane k
    from ``lanes[k]`` until each lane's items are accepted (``<prefix>_ready[k]``);
    returns the cycle stamps per lane. A held item stays offered until accepted."""
    n = len(lanes)
    valid = getattr(dut, f"{prefix}_valid")
    ready = getattr(dut, f"{prefix}_ready")
    data = getattr(dut, f"{prefix}_data")
    idx = [0] * n
    held = [False] * n
    stamps: list[list[int]] = [[] for _ in range(n)]
    cyc = 0
    while any(idx[k] < len(lanes[k]) for k in range(n)):
        v = 0
        d = 0
        for k in range(n):
            if idx[k] >= len(lanes[k]):
                continue
            if held[k] or r.random() >= idle_p:
                v |= 1 << k
                d |= (lanes[k][idx[k]] & ((1 << width) - 1)) << (k * width)
        valid.value = v
        data.value = d
        await ReadOnly()
        rd = value_of(ready)
        for k in range(n):
            held[k] = bool(v >> k & 1)
            if held[k] and rd >> k & 1:
                stamps[k].append(cyc)
                idx[k] += 1
                held[k] = False
        await FallingEdge(dut.clk)
        cyc += 1
    valid.value = 0
    return stamps


async def vec_sink(dut: Any, prefix: str, lanes: int, counts: list[int], *, stall_p: float,
                   r: random.Random, data: str | None = "data",
                   timeout: int = 200_000) -> list[list[int]]:
    """Drive ``<prefix>_ready[k]`` at random and collect ``counts[k]`` transfers per lane k
    (the shared ``<prefix>_<data>`` value at each transfer, or the cycle when ``data`` is
    None)."""
    valid = getattr(dut, f"{prefix}_valid")
    ready = getattr(dut, f"{prefix}_ready")
    got: list[list[int]] = [[] for _ in range(lanes)]
    for cyc in range(timeout):
        if all(len(got[k]) >= counts[k] for k in range(lanes)):
            break
        rd = 0
        for k in range(lanes):
            if len(got[k]) < counts[k] and r.random() >= stall_p:
                rd |= 1 << k
        ready.value = rd
        await ReadOnly()
        v = value_of(valid)
        for k in range(lanes):
            if v >> k & 1 and rd >> k & 1:
                got[k].append(value_of(getattr(dut, f"{prefix}_{data}")) if data else cyc)
        await FallingEdge(dut.clk)
    else:
        raise AssertionError(f"{prefix}: {[len(g) for g in got]} of {counts} transfers "
                             f"in {timeout} cycles")
    ready.value = 0
    return got


async def hold_checker(dut: Any, prefix: str, fields: tuple[str, ...] = ("data",),
                       stop: list[bool] | None = None) -> None:
    """The ready/valid rule on an output stream, every cycle: once ``<prefix>_valid`` is
    high and ``<prefix>_ready`` low, the next cycle shows valid still high and every field
    unchanged. Runs until ``stop[0]`` is set."""
    valid = getattr(dut, f"{prefix}_valid")
    ready = getattr(dut, f"{prefix}_ready")
    prev: tuple[int, ...] | None = None
    cyc = 0
    while not (stop and stop[0]):
        await ReadOnly()
        v, rd = value_of(valid), value_of(ready)
        now = tuple(value_of(getattr(dut, f"{prefix}_{f}")) for f in fields)
        if prev is not None:
            assert v == 1, f"{prefix}: valid dropped while stalled (cycle {cyc})"
            assert now == prev, f"{prefix}: payload changed while stalled (cycle {cyc})"
        prev = now if (v and not rd) else None
        await FallingEdge(dut.clk)
        cyc += 1


async def stream_through(dut: Any, bench: Bench, items: list[int], width: int, *,
                         idle_p: float, stall_p: float, r: random.Random,
                         out_fields: tuple[str, ...] = ("data",)) -> tuple[list[int], list[int],
                                                                          list[int]]:
    """Send ``items`` on ``in_*`` and receive as many on ``out_*`` with random gaps and
    stalls, checking the output hold rule; returns (received data, send stamps, receive
    stamps)."""
    import cocotb

    stop = [False]
    mon = cocotb.start_soon(hold_checker(dut, "out", out_fields, stop))
    tx = cocotb.start_soon(bench.send("in", items, idle_p=idle_p, rng=r, width=width))
    got, rx_stamps = await bench.receive("out", len(items), fields=out_fields,
                                         stall_p=stall_p, rng=r)
    tx_stamps = await tx
    stop[0] = True
    await mon
    return [g[out_fields[0]] for g in got], tx_stamps, rx_stamps
