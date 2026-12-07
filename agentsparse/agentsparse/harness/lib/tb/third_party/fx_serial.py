"""Shared cocotb bench of the two serial fable5_llm cells, ``fx_recip`` and ``fx_rsqrt``
(fixtures ``rtl/tbw_fx_recip.sv``, ``rtl/tbw_fx_rsqrt.sv``): a ``start`` pulse takes
``v``/``p``, ``done`` pulses once with ``r``/``e`` a fixed number of cycles later.

Expected values come from :mod:`agentsparse.harness.lib.model.fable5_fx` only. Cases:
every ROM segment's first and last mantissa, every power of two and its neighbours over
the 48 input bits, every ``p`` from 0 to 63, then ``N`` random inputs of random bit length
(``ASP_TB_PARAMS``: ``N``, default 1500). Checked besides the value: the latency is the
same for every input; ``done`` is one cycle wide; ``v``/``p`` are sampled at ``start`` only
(they carry junk otherwise); a ``start`` while busy is ignored (the cell drops it: the
caller must wait for ``done``); a ``start`` in the cycle ``done`` is high is taken (one job
every LATENCY cycles); ``v = 0`` (outside the domain) still ends with ``done`` at the same
latency; a reset in the middle of a job leaves no ``done`` and the next job is exact.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from cocotb.triggers import FallingEdge, ReadOnly
from tbx import P, rng

from agentsparse.flow.tb import Bench, report, value_of

LATENCY = {"fx_recip": 22, "fx_rsqrt": 31}  # start high in cycle t -> done high in t + LATENCY
SEG_SHIFT = {"fx_recip": [(1 << 30, 22, 256)],
             "fx_rsqrt": [(1 << 30, 22, 256), (1 << 31, 23, 256)]}


def cases(cell: str, n_random: int, r: Any) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    for base, shift, count in SEG_SHIFT[cell]:  # first and last mantissa of each segment
        for i in range(count):
            lo = base + (i << shift)
            out += [(lo, 0), (lo + (1 << shift) - 1, 0)]
            if cell == "fx_rsqrt":  # the same mantissas reached from wide v, odd shift
                out += [(lo << 16, 1), ((lo + (1 << shift) - 1) << 15, 3)]
    for k in range(48):
        for v in (1 << k, (1 << k) - 1, (1 << k) + 1, ((1 << 48) - 1) >> k):
            if 0 < v < 1 << 48:
                out.append((v, r.randrange(64)))
    out += [(1, p) for p in range(64)] + [((1 << 48) - 1, p) for p in range(64)]
    out += [(r.randrange(1, 1 << 48), p) for p in range(64)]
    for _ in range(n_random):
        bits = r.randint(1, 48)
        out.append((r.getrandbits(bits) | 1 << (bits - 1), r.randrange(64)))
    return out


async def run_job(dut: Any, v: int, p: int, *, latency: int, busy_starts: Any = None,
                  r: Any = None) -> tuple[int, int, int]:
    """One job from just after a falling edge: start high for one cycle, then wait for
    done. With ``busy_starts`` (a random generator), start is pulsed with junk inputs at
    random cycles while the cell is busy (before the done cycle). Returns (r, e signed,
    cycles from the start cycle to the cycle done is high)."""
    dut.start.value = 1
    dut.v.value = v
    dut.p.value = p
    await FallingEdge(dut.clk)
    for cyc in range(1, latency + 50):
        # junk starts only while busy (cycles 1 .. latency - 1): in the done cycle the
        # cell is idle again and would take one
        if busy_starts is not None and cyc < latency and busy_starts.random() < 0.3:
            dut.start.value = 1
        else:
            dut.start.value = 0
        dut.v.value = r.getrandbits(48) if r else 0
        dut.p.value = r.getrandbits(6) if r else 0
        await ReadOnly()
        if value_of(dut.done):
            got = (value_of(dut.r), value_of(dut.e, signed=True), cyc)
            await FallingEdge(dut.clk)
            dut.start.value = 0
            return got
        await FallingEdge(dut.clk)
    raise AssertionError(f"no done within {latency + 50} cycles of start (v={v:#x}, p={p})")


async def bench_cell(dut: Any, cell: str, golden: Callable[[int, int], tuple[int, int]]
                     ) -> None:
    bench = Bench(dut)
    lat = LATENCY[cell]
    await bench.start(idle={"start": 0, "v": 0, "p": 0})
    r = rng()
    n = int(P.get("N", 1500))
    todo = cases(cell, n, r)
    cycles = 0
    for k, (v, p) in enumerate(todo):
        # every fourth job: junk starts while busy (must be dropped)
        got_r, got_e, cyc = await run_job(dut, v, p, latency=lat, r=r,
                                          busy_starts=r if k % 4 == 1 else None)
        want = golden(v, p)
        assert (got_r, got_e) == want, f"v={v:#x} p={p}: got {(got_r, got_e)} want {want}"
        assert cyc == lat, f"v={v:#x} p={p}: done after {cyc} cycles, expected {lat}"
        await ReadOnly()
        assert not value_of(dut.done), "done wider than one cycle"
        await FallingEdge(dut.clk)
        cycles += cyc + 1
    report(cycles=cycles, elems=len(todo), vectors=len(todo), latency_cycles=lat)


Golden = Callable[[int, int], tuple[int, int]]


async def back_to_back(dut: Any, cell: str, golden: Golden) -> None:
    """start in the cycle done is high: the cell is idle then and takes it, so a job
    every LATENCY cycles."""
    bench = Bench(dut)
    lat = LATENCY[cell]
    await bench.start(idle={"start": 0, "v": 0, "p": 0})
    r = rng(2)
    jobs = [(r.randrange(1, 1 << 48), r.randrange(64)) for _ in range(40)]
    dut.start.value = 1
    dut.v.value, dut.p.value = jobs[0]
    await FallingEdge(dut.clk)  # job 0 taken at this cycle's edge (cycle 0)
    done_cycles: list[int] = []
    results: list[tuple[int, int]] = []
    nxt = 1
    for cyc in range(1, lat * len(jobs) + 10):
        if nxt < len(jobs) and cyc == lat * nxt:  # the cycle job nxt-1's done is high
            dut.start.value = 1
            dut.v.value, dut.p.value = jobs[nxt]
            nxt += 1
        else:
            dut.start.value = 0
            dut.v.value, dut.p.value = r.getrandbits(48), r.getrandbits(6)
        await ReadOnly()
        if value_of(dut.done):
            results.append((value_of(dut.r), value_of(dut.e, signed=True)))
            done_cycles.append(cyc)
        await FallingEdge(dut.clk)
        if len(results) == len(jobs):
            break
    dut.start.value = 0
    assert done_cycles == [lat * (k + 1) for k in range(len(jobs))], done_cycles
    assert results == [golden(v, p) for v, p in jobs], "back-to-back results"


async def zero_and_reset(dut: Any, cell: str, golden: Golden) -> None:
    bench = Bench(dut)
    lat = LATENCY[cell]
    await bench.start(idle={"start": 0, "v": 0, "p": 0})
    r = rng(3)
    # v = 0 is outside the domain: no hang, done at the usual latency (value not defined)
    _, _, cyc = await run_job(dut, 0, 0, latency=lat, r=r)
    assert cyc == lat
    # reset in the middle of a job: no done during or after it; the next job is exact
    dut.start.value = 1
    dut.v.value, dut.p.value = 12345, 7
    await FallingEdge(dut.clk)
    dut.start.value = 0
    for _ in range(lat // 2):
        await FallingEdge(dut.clk)
    dut.rst_n.value = 0
    for _ in range(2):
        await FallingEdge(dut.clk)
    dut.rst_n.value = 1
    for _ in range(lat + 5):
        await ReadOnly()
        assert not value_of(dut.done), "done after a reset that abandoned the job"
        await FallingEdge(dut.clk)
    for v, p in [(3, 0), ((1 << 48) - 1, 63), (r.randrange(1, 1 << 48), r.randrange(64))]:
        got_r, got_e, cyc = await run_job(dut, v, p, latency=lat, r=r)
        assert (got_r, got_e) == golden(v, p) and cyc == lat


def rom_param(cell: str) -> str:
    """The fixture's ROM_FILE value (a quoted string for -G)."""
    from agentsparse.harness.lib.model import fable5_fx

    return f'"{fable5_fx.rom_file(cell)}"'

