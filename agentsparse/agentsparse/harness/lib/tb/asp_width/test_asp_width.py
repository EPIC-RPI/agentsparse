"""cocotb test of rtl/asp_width.sv against model/asp_width.py::adapt, at the widths the
testbench is built with (``ASP_TB_PARAMS`` IN_W / OUT_W: packing, serialising or
equal): frames of random length (1 word, partial last output words, long), random input
gaps and random output back-pressure; and a reset in the middle of a frame, after which
the adapter must behave as a fresh one."""

import json
import os
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import ReadOnly, RisingEdge

from agentsparse.harness.lib.model.asp_width import adapt

MP = json.loads(os.environ.get("ASP_TB_PARAMS", '{"IN_W": 256, "OUT_W": 1024}'))
IN_B, OUT_B = MP.get("IN_W", 256) // 8, MP.get("OUT_W", 256) // 8


async def _stream(dut, rng, frames, *, stop_after=None):
    """Offer ``frames`` (word counts) of random words with random gaps and output
    stalls and compare the output with the golden model; ``stop_after``: return after
    that many cycles without checking (the words are then abandoned mid-stream)."""
    words = [rng.randbytes(IN_B) for n in frames for _ in range(n)]
    lasts = [k == n - 1 for n in frames for k in range(n)]
    want, want_last = adapt(words, lasts, IN_B, OUT_B)
    got, got_last = [], []
    k = 0
    held = False  # a word offered and not taken stays offered (the bound stream checker)
    dut.in_valid.value = 0
    for cyc in range(40 * len(words) + 100):
        if stop_after is not None and cyc == stop_after:
            return k
        offer = k < len(words) and (held or rng.random() < 0.75)
        dut.in_valid.value = int(offer)
        if offer:
            dut.in_data.value = int.from_bytes(words[k], "little")
            dut.in_last.value = int(lasts[k])
        dut.out_ready.value = int(rng.random() < 0.7)
        await ReadOnly()
        held = offer and not int(dut.in_ready.value)
        if offer and int(dut.in_ready.value):
            k += 1
        if int(dut.out_valid.value) and int(dut.out_ready.value):
            got.append(int(dut.out_data.value).to_bytes(OUT_B, "little"))
            got_last.append(bool(int(dut.out_last.value)))
        await RisingEdge(dut.clk)
        if k == len(words) and len(got) == len(want):
            break
    assert k == len(words), "input not consumed"
    assert got == want, "output words"
    assert got_last == want_last, "last flags"
    return k


async def _reset(dut, cycles=3):
    dut.rst_n.value = 0
    dut.in_valid.value = 0
    dut.out_ready.value = 0
    for _ in range(cycles):
        await RisingEdge(dut.clk)
    dut.rst_n.value = 1


FRAMES = [1, 3, 4, 7, 64, 2, 1]


@cocotb.test()
async def width_matches_golden(dut):
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await _reset(dut)
    await _stream(dut, random.Random(21), FRAMES)


@cocotb.test()
async def reset_in_the_middle_of_a_frame(dut):
    """Resets in the middle of a frame, with a word offered through the reset: first with
    a word half packed (one lane past a complete output word) or half serialised (one
    lane sent), then with a packed output word held by a stalled output (out_ready low
    through the reset). Each time out_valid
    is low in reset and in the cycle after it, and the next frames come out as from a
    fresh adapter: no lane of the abandoned word leaks into them, the lane count starts
    again at lane 0 and no held word is offered again."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    await _reset(dut)
    rng = random.Random(22)
    k = max(OUT_B // IN_B, IN_B // OUT_B)
    for held in (False, True):
        n_in = n_out = 0
        dut.in_last.value = 0
        word, taken = 0, True
        for _ in range(8 * k + 8):  # a frame without in_last
            if held:  # the output never ready: the first packed word stays held
                done = n_in == (k if OUT_B > IN_B else 1)
            else:  # full rate on both sides
                done = ((OUT_B > IN_B and n_in == k + 1) or (OUT_B < IN_B and n_out == 1)
                        or (OUT_B == IN_B and n_in == 3))
            if done:
                break
            if taken:  # a word offered and not taken stays offered, unchanged
                word = int.from_bytes(rng.randbytes(IN_B), "little")
            dut.in_valid.value = 1
            dut.in_data.value = word
            dut.out_ready.value = int(not held)
            await ReadOnly()
            taken = bool(int(dut.in_ready.value))
            n_in += int(taken)
            n_out += int(dut.out_valid.value) & int(dut.out_ready.value)
            await RisingEdge(dut.clk)
        else:
            if not (held and OUT_B <= IN_B):  # nothing is taken with no output ready
                raise AssertionError("the frame did not reach the point to reset at")
        dut.rst_n.value = 0
        # a word offered through the reset: the reset wins over it (a lane counter that
        # resets only while no word is offered fails here)
        dut.in_valid.value = 1
        dut.in_data.value = int.from_bytes(rng.randbytes(IN_B), "little")
        dut.out_ready.value = int(not held)
        for _ in range(3):
            await RisingEdge(dut.clk)
        # packing: out_valid is a register and must read low in reset; serialising and
        # equal widths pass in_valid through, so they are checked after the release
        await ReadOnly()
        if OUT_B > IN_B:
            assert not int(dut.out_valid.value), f"out_valid high in reset (held {held})"
        await RisingEdge(dut.clk)  # the last reset edge, the word still offered
        dut.rst_n.value = 1
        dut.in_valid.value = 0
        await ReadOnly()
        assert not int(dut.out_valid.value), f"out_valid high after reset (held {held})"
        await RisingEdge(dut.clk)
        await _stream(dut, rng, [1, k + 1, 2 * k - 1, 3])
