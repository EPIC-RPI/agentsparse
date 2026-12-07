"""Shared cocotb drivers of the mem-ctrl module testbenches: they move signals and
compare; every expected value comes from a golden function in ``model/`` (G5)."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from typing import Any

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge, Timer

from agentsparse.harness.mem_ctrl.model import config

P = config.params(json.loads(os.environ.get("ASP_TB_PARAMS", "{}")))
MP = json.loads(os.environ.get("ASP_TB_MODULE_PARAMS", "{}"))


def pack(values: Iterable[int], width: int) -> int:
    """A list as a packed SystemVerilog array value, entry 0 in the low bits."""
    out = 0
    for k, v in enumerate(values):
        out |= (int(v) & ((1 << width) - 1)) << (k * width)
    return out


def after_mask(head: int, depth: int) -> int:
    """The entries at or after ``head`` (stimulus for modules that take mc_queue's age
    mask: it is a function of the head they are also given)."""
    return sum(1 << e for e in range(head, depth))


def drive(dut: Any, x: dict[str, Any], widths: dict[str, int] | None = None) -> None:
    for name, v in x.items():
        if isinstance(v, list):
            v = pack(v, (widths or {})[name])
        getattr(dut, name).value = int(v)


def check(dut: Any, want: dict[str, Any], cyc: int, widths: dict[str, int] | None = None,
          skip: Callable[[str], bool] = lambda k: False) -> None:
    for name, v in want.items():
        if v is None or skip(name):
            continue
        if isinstance(v, list):
            v = pack(v, (widths or {})[name])
        got = int(getattr(dut, name).value)
        assert got == int(v), f"cycle {cyc}: {name} = {got:#x}, golden {int(v):#x}"


async def reset(dut: Any, idle: dict[str, Any]) -> None:
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    drive(dut, idle)
    dut.rst_n.value = 0
    for _ in range(3):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1


async def clocked(dut: Any, inputs: list[dict[str, Any]],
                  expected: list[dict[str, Any]], widths: dict[str, int] | None = None,
                  skip: Callable[[dict[str, Any], str], bool] = lambda x, k: False) -> None:
    """Per cycle: drive inputs, then compare the outputs before the clock edge. Cycle 0 is
    the first cycle out of reset (call right after :func:`reset`)."""
    for cyc, (x, want) in enumerate(zip(inputs, expected, strict=True)):
        drive(dut, x, widths)
        await ReadOnly()
        check(dut, want, cyc, widths, lambda k, x=x: skip(x, k))
        await RisingEdge(dut.clk)


async def combinational(dut: Any, cases: list[dict[str, Any]],
                        golden: Callable[[dict[str, Any]], dict[str, Any]],
                        widths: dict[str, int] | None = None) -> None:
    for k, x in enumerate(cases):
        drive(dut, x, widths)
        await Timer(1, unit="ns")
        check(dut, golden(x), k, widths)
