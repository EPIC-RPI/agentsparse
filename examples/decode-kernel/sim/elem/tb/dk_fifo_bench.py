"""cocotb bench of one element task's generated RTL in its wrapper (hw/rtl/<task>.sv):
every case of the task (model/dk_cases.py, golden words from model/dk_elem.py) through
FIFO models on every port, with seeded gaps on the inputs and a two-word output FIFO whose
reader stalls at random, and every output word and done token compared with the golden
ones (rule G5: nothing is derived here).

The timing discipline is the framework's (docs/testbench.md): drive just after the falling
edge, decide at ReadOnly. An input FIFO shows a word (`<s>_empty_n` = 1, `<s>_dout`) after a
random gap and holds it until the task reads it; an output FIFO takes a word when the task
writes while `<s>_full_n` = 1 (fewer than two words held), and its reader takes one word a
cycle with probability 1 - stall. One call per case (`blk_start` until `blk_accept`).
"""

from __future__ import annotations

import os
import random
import shutil
from pathlib import Path

import dk_cases
import dk_elem as D
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly
from config import PARAMS

DEPTH = 2  # output FIFO words
NO_LAST = ("xs", "pr_tok", "done")


def rom_files() -> list[str]:
    """Vitis HLS writes a ROM's contents to `<rom>.dat` beside its Verilog and reads it with
    `$readmemh("./<rom>.dat")`, relative to the simulator's working directory, where the
    flow does not put it (a framework limitation noted by the study): copy the point's exported `.dat` files there.
    Done at import, before the simulator's initial blocks run. The point's build directory
    is the one holding this run's results file (`build/<point>/sim/<module>/results.xml`)."""
    res = os.environ.get("COCOTB_RESULTS_FILE")
    if not res:
        return []
    rtl = Path(res).resolve().parents[2] / "hls" / "rtl"
    copied = []
    for f in sorted(rtl.glob("*.dat")):
        shutil.copy(f, Path.cwd() / f.name)
        copied.append(f.name)
    return copied


ROMS = rom_files()


async def run_case(dut, task: str, case, stall: float, seed: int, limit: int,
                   reset: bool = True) -> int:
    """One call of the task on one case; returns the cycles from start to done. Without
    ``reset`` the call starts from where the previous call left the task (a kernel's next
    call on the card, where nothing pulses the reset between calls)."""
    rng = random.Random(seed)
    ins = {s: list(case.inputs.get(s, [])) for s, d in D.PORTS[task] if d == "in" and s != "cmd"}
    ins["cmd"] = list(case.cmds)
    outs = {s: [] for s, d in D.PORTS[task] if d == "out"}
    pos = {s: 0 for s in ins}
    shown = {s: False for s in ins}
    held = {s: 0 for s in outs}
    dut.blk_start.value = 0
    for s in ins:
        getattr(dut, f"{s}_empty_n").value = 0
        getattr(dut, f"{s}_dout").value = 0
    for s in outs:
        getattr(dut, f"{s}_full_n").value = 1
    if reset:
        dut.rst_n.value = 0
        for _ in range(4):
            await FallingEdge(dut.clk)
        dut.rst_n.value = 1
    await FallingEdge(dut.clk)
    dut.blk_start.value = 1
    for cycle in range(limit):
        for s in ins:  # drive: a word shown is held until read
            if not shown[s] and pos[s] < len(ins[s]) and rng.random() >= stall:
                shown[s] = True
            getattr(dut, f"{s}_empty_n").value = int(shown[s])
            getattr(dut, f"{s}_dout").value = ins[s][pos[s]] if shown[s] else 0
        for s in outs:
            getattr(dut, f"{s}_full_n").value = int(held[s] < DEPTH)
        await ReadOnly()
        for s in ins:
            if shown[s] and getattr(dut, f"{s}_read").value == 1:
                pos[s] += 1
                shown[s] = False
        for s in outs:
            if held[s] < DEPTH and getattr(dut, f"{s}_write").value == 1:
                outs[s].append(int(getattr(dut, f"{s}_din").value))
                held[s] += 1
            if held[s] and rng.random() >= stall:
                held[s] -= 1
        accepted = dut.blk_accept.value == 1
        finished = dut.blk_done.value == 1
        await FallingEdge(dut.clk)
        if accepted:
            dut.blk_start.value = 0
        if finished:
            break
    else:
        raise AssertionError(f"{task}: no blk_done within {limit} cycles")
    left = {s: len(v) - pos[s] for s, v in ins.items() if len(v) - pos[s]}
    assert not left, f"{task}: input words left unread {left}"
    w_e = PARAMS["W_E"]
    for s, got in outs.items():
        want = case.run.done if s == "done" else case.run.outputs[s]
        care = case.run.done_care if s == "done" else case.run.care[s]
        assert len(got) == len(want), f"{task} {s}: {len(got)} words, {len(want)} expected"
        for k, (g, w, c) in enumerate(zip(got, want, care)):
            if s == "done" and not c:
                g, w = g >> 64, w >> 64  # the value field is not defined
            elif not c:
                if s in NO_LAST:
                    continue
                lb = D.width(s, w_e) - 1
                g, w = g >> lb & 1, w >> lb & 1
            assert g == w, f"{task} {s}[{k}]: got {g:#x}, want {w:#x}"
    return cycle


async def run_task(dut, task: str, stall: float = 0.3, seed: int = 1,
                   rounds: int = 1) -> None:
    """Every case of the task, one call each. With ``rounds`` = 2 the case list runs twice
    and only the first call follows a reset: every later call starts from the previous
    call's end state (a review, item 6)."""
    import cocotb

    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    import kernel_caps

    caps = ({cfg: kernel_caps.load(cfg) for cfg in kernel_caps.MANIFESTS}
            if kernel_caps.kernel_root() is not None else {})
    cases = dk_cases.CASES[task](PARAMS, caps)
    first = True
    for rnd in range(rounds):
        for name, case in cases.items():
            words = sum(len(v) for v in case.inputs.values()) + len(case.cmds)
            cycles = await run_case(dut, task, case, stall, seed + rnd, limit=20 * words + 20000,
                                    reset=first or rounds == 1)
            first = False
            dut._log.info(f"{task} {name} (round {rnd + 1}): pass in {cycles} cycles")
