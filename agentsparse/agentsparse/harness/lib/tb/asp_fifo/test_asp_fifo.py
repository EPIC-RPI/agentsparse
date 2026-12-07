"""cocotb test of rtl/asp_fifo.sv against model/asp_fifo.py::fifo_trace (seeded random
pushes and pops, including full and empty corners; a refused push is held until taken, as
the bound stream checker requires), and a reset while words are inside, after which the
FIFO must behave as a fresh one. Parameters come from ASP_TB_PARAMS."""

import json
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.lib.model.asp_fifo import fifo_trace

P = json.loads(os.environ.get("ASP_TB_PARAMS", '{"WIDTH": 16, "DEPTH": 4}'))


async def _reset(dut):
    dut.rst_n.value = 0
    dut.push_valid.value = 0
    dut.pop_ready.value = 0
    dut.push_data.value = 0
    for _ in range(2):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1


def _stimulus(rng, phases):
    """Per-cycle (push_valid, push_data, pop_ready) for ``phases`` of 300 cycles each."""
    inputs = []
    for p_push, p_pop in phases:
        for _ in range(300):
            pv, pd = rng.random() < p_push, rng.getrandbits(P["WIDTH"])
            # the stream rule the bound checker assumes of the pushing side: a word
            # offered and not taken stays offered, unchanged, until push_ready takes it
            if inputs and inputs[-1][0] and not fifo_trace(inputs, P["DEPTH"])[-1][0]:
                pv, pd = True, inputs[-1][1]
            inputs.append((pv, pd, rng.random() < p_pop))
    return inputs


async def _check(dut, inputs, label=""):
    """Drive ``inputs`` from an empty FIFO and compare every cycle with the golden
    trace; returns (saw_full, saw_empty)."""
    expected = fifo_trace(inputs, P["DEPTH"])
    saw_full = saw_empty = False
    for cyc, ((pv, pd, pr), (e_ready, e_valid, e_data, e_count)) in enumerate(
        zip(inputs, expected, strict=True)
    ):
        await RisingEdge(dut.clk)
        dut.push_valid.value = int(pv)
        dut.push_data.value = pd
        dut.pop_ready.value = int(pr)
        await ReadOnly()
        assert int(dut.push_ready.value) == e_ready, f"{label}cycle {cyc}: push_ready"
        assert int(dut.pop_valid.value) == e_valid, f"{label}cycle {cyc}: pop_valid"
        assert int(dut.count.value) == e_count, f"{label}cycle {cyc}: count"
        if e_valid:
            assert int(dut.pop_data.value) == e_data, f"{label}cycle {cyc}: pop_data"
        saw_full |= not e_ready
        saw_empty |= not e_valid
    return saw_full, saw_empty


# push-heavy, pop-heavy, balanced, bursts
PHASES = [(0.9, 0.2), (0.2, 0.9), (0.5, 0.5), (0.7, 0.7)]


@cocotb.test()
async def fifo_matches_golden(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await _reset(dut)
    saw_full, saw_empty = await _check(dut, _stimulus(random.Random(1), PHASES))
    assert saw_full and saw_empty, "stimulus did not reach both corners"


@cocotb.test()
async def reset_with_words_inside(dut):
    """A reset while the FIFO holds words and both sides are moving: it must come out
    empty (pop_valid low, count 0, push_ready high) in the reset cycle and the one after,
    whatever the inputs do meanwhile, and then behave as a fresh FIFO: nothing of the
    words inside before the reset may reappear."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await _reset(dut)
    rng = random.Random(3)
    first = _stimulus(rng, [(0.9, 0.3)])  # push-heavy: words inside when the reset hits
    cut = next(k for k in range(len(first))
               if fifo_trace(first[:k + 1], P["DEPTH"])[-1][3] >= min(3, P["DEPTH"] - 1)
               and k > 20)
    await _check(dut, first[:cut + 1], "before the reset: ")
    for k in range(2):  # pushes and pops offered in reset are ignored
        await RisingEdge(dut.clk)
        dut.rst_n.value = 0
        dut.push_valid.value = 1
        dut.push_data.value = rng.getrandbits(P["WIDTH"])
        dut.pop_ready.value = k
    await ReadOnly()
    assert int(dut.count.value) == 0 and not int(dut.pop_valid.value), "in reset: not empty"
    assert int(dut.push_ready.value), "in reset: push_ready low"
    await RisingEdge(dut.clk)
    dut.rst_n.value = 1
    dut.push_valid.value = 0
    dut.pop_ready.value = 0
    await ReadOnly()
    assert int(dut.count.value) == 0 and not int(dut.pop_valid.value), "after reset: not empty"
    saw_full, saw_empty = await _check(dut, _stimulus(rng, PHASES), "after the reset: ")
    assert saw_full and saw_empty, "stimulus did not reach both corners"
