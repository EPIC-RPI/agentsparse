"""cocotb bench of d_qkv's generated RTL in its wrapper (hw/rtl/d_qkv.sv): every case of
model/dk_cases.py (golden words from model/dk_qkv.py) through FIFO models on every port,
with seeded gaps on the inputs and two-word output FIFOs whose readers stall at random;
then the case list twice with one reset before the first call only (calls of one kernel
run, from the previous call's end state). Registers start at random (the framework's RTL
simulation). Every output word and done token is compared with the golden one (rule G5).

Responses withheld until their requests are seen (``gated``, the default; the kernel's
RTL co-simulation found a hang no up-front bench shows, 2026-11-28): an input word exists
only once the kernel could have produced it. ``kv_ack_j``'s n-th word only after the task
has written its n-th whole ``kv_tok_j`` frame (``kv_app`` answers a token it has); command
i only after done token i - 1 (``dk_seq`` waits for a phase's tokens before the next
phase's commands); a BUILD's ``qkv_r`` and ``kvtab_rd`` frames only after the task has
read that BUILD (they come from the same phase's ``d_rope`` and ``t_rd``). The engines'
frames are taken round by round, as ``d_anorm`` reads them: a frame from engine e only
after one from every engine before it in the round (frame j on engine j % E; DRAIN's stub
frames too, kernel contract 3.9 point 6 as revised 2026-11-28). One test keeps every input
there from the start and takes every output at once (``up_front``), the concurrency the
gated runs lack.

Timing discipline (docs/testbench.md): drive just after the falling edge, decide at
ReadOnly. An input FIFO shows a word after a random gap and holds it until read; an output
FIFO takes a word when the task writes while ``full_n`` = 1 (fewer than two words held)."""

from __future__ import annotations

import random
import sys
from pathlib import Path

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, ReadOnly

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "model"))
import dk_cases  # noqa: E402
from config import PARAMS  # noqa: E402

DEPTH = 2
KV, NE = PARAMS["N_KV"], PARAMS["N_ENG"]
LAST = {"qkv_r": 32 * PARAMS["W_E"], "kvtab_rd": 256}   # the last bit of a frame's word
OP_BUILD, TOK_LAST = 1, 256
INS = ["cmd", "qkv_r", "kvtab_rd"] + [f"kv_ack_{j}" for j in range(KV)]
OUTS = (["done"] + [f"kv_tok_{j}" for j in range(KV)] + [f"frame_{e}" for e in range(NE)]
        + ["asig", "pr_q"])


def golden_name(port: str) -> str:
    return port.replace("kv_ack_", "kv_ack").replace("kv_tok_", "kv_tok").replace("frame_", "frame")


def frame_ends(words: list[int], bit: int) -> list[int]:
    """The word count after each frame (a frame ends at the word with ``bit`` set)."""
    return [i + 1 for i, w in enumerate(words) if (w >> bit) & 1]


def allowed(case, ins, outs, pos, builds, ends) -> dict[str, int]:
    """How many words of each input the kernel could have produced by now (module
    docstring): the responses withheld until their requests are seen."""
    n_done = len(outs["done"])
    n = {"cmd": min(len(ins["cmd"]), n_done + 1)}
    took = sum(1 for b in builds if b < pos["cmd"])            # BUILDs the task has read
    for s in ("qkv_r", "kvtab_rd"):
        n[s] = ends[s][took - 1] if took else 0
    for j in range(KV):
        toks = sum(1 for w in outs[f"kv_tok_{j}"] if (w >> TOK_LAST) & 1)
        n[f"kv_ack_{j}"] = min(len(ins[f"kv_ack_{j}"]), toks)
    return n


async def run_case(dut, case, stall: float, seed: int, limit: int, reset: bool,
                   gated: bool = True, pace: int = 0, tails: list | None = None) -> int:
    """One case; with ``pace`` the qkv_r words come at most one every ``pace`` cycles (the
    kernel's QKV stream, about 23 at l1b), and ``tails`` gets, per BUILD, the cycles from the
    task taking its frame's last qkv_r word to its done token."""
    rng = random.Random(seed)
    ins = {s: list(case.cmds) if s == "cmd" else list(case.inputs.get(golden_name(s), []))
           for s in INS}
    builds = [i for i, w in enumerate(case.cmds) if w & 0xFF == OP_BUILD]
    ends = {s: frame_ends(ins[s], b) for s, b in LAST.items()}
    for s in LAST:
        assert len(ends[s]) == len(builds) and (not ends[s] or ends[s][-1] == len(ins[s])), \
            f"{case.name} {s}: {len(ends[s])} frames for {len(builds)} BUILDs"
    outs = {s: [] for s in OUTS}
    pos = {s: 0 for s in ins}
    shown = {s: False for s in ins}
    held = {s: 0 for s in outs}
    taken = {s: 0 for s in outs}
    turn = 0                                   # the engine whose frame is taken next
    t_read, t_end, t_done = -pace, [], []      # pace: last qkv_r take; frame ends; dones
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
        cap = allowed(case, ins, outs, pos, builds, ends) if gated else \
            {s: len(v) for s, v in ins.items()}
        for s in ins:
            paced = s == "qkv_r" and cycle < t_read + pace
            if not shown[s] and pos[s] < cap[s] and not paced and rng.random() >= stall:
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
                if s == "qkv_r":
                    t_read = cycle
                    if pos[s] in ends[s]:
                        t_end.append(cycle)
        for s in outs:
            if held[s] < DEPTH and getattr(dut, f"{s}_write").value == 1:
                outs[s].append(int(getattr(dut, f"{s}_din").value))
                held[s] += 1
                if s == "done":
                    t_done.append(cycle)
            mine = not gated or not s.startswith("frame_") or s == f"frame_{turn}"
            if held[s] and mine and rng.random() >= stall:
                held[s] -= 1
                w = outs[s][taken[s]]
                taken[s] += 1
                if s.startswith("frame_") and (w >> TOK_LAST) & 1:
                    turn = (turn + 1) % NE
        accepted = dut.blk_accept.value == 1
        finished = dut.blk_done.value == 1
        await FallingEdge(dut.clk)
        if accepted:
            dut.blk_start.value = 0
        if finished:
            break
    else:
        cap = allowed(case, ins, outs, pos, builds, ends) if gated else {}
        raise AssertionError(f"{case.name}: no blk_done within {limit} cycles; inputs taken "
                             f"{pos}, offered up to {cap}, outputs "
                             f"{ {s: len(v) for s, v in outs.items()} }")
    if tails is not None:
        tails += [t_done[i] - t_end[k] for k, i in enumerate(
            i for i, w in enumerate(case.cmds) if w & 0xFF == OP_BUILD)]
    left = {s: len(v) - pos[s] for s, v in ins.items() if len(v) - pos[s]}
    assert not left, f"{case.name}: input words left unread {left}"
    for s, got in outs.items():
        want = case.run.done if s == "done" else case.run.outputs[golden_name(s)]
        k = next((k for k, (a, b) in enumerate(zip(got, want)) if a != b), None)
        assert got == want, (f"{case.name} {s}: {len(got)} words, {len(want)} expected; first "
                             f"difference at {k}: got {got[k]:#x}, want {want[k]:#x}"
                             if k is not None else f"{case.name} {s}: {len(got)} words, "
                             f"{len(want)} expected")
    return cycle


async def run_all(dut, stall: float, seed: int, rounds: int, gated: bool = True) -> None:
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    cases = dk_cases.cases(PARAMS)
    first = True
    for rnd in range(rounds):
        for case in cases:
            words = sum(len(v) for v in case.inputs.values()) + len(case.cmds)
            cyc = await run_case(dut, case, stall, seed + rnd, 40 * words + 20000,
                                 reset=first or rounds == 1, gated=gated)
            first = False
            dut._log.info(f"{case.name} (round {rnd + 1}): pass in {cyc} cycles")


@cocotb.test()
async def every_case_under_stalls(dut):
    await run_all(dut, stall=0.3, seed=1, rounds=1)


@cocotb.test()
async def back_to_back_without_reset(dut):
    """The case list twice, one reset before the first call only."""
    await run_all(dut, stall=0.3, seed=11, rounds=2)


@cocotb.test()
async def up_front(dut):
    """Every input there from the start (the acks before their tokens): the concurrency the
    gated runs cannot have."""
    await run_all(dut, stall=0.3, seed=21, rounds=1, gated=False)


@cocotb.test()
async def paced_tail(dut):
    """Cycles, not a pass rule beyond the words: the trace's BUILDs with qkv_r paced at one
    word every 23 cycles (the QKV stream at l1b) and no other stall; logs the cycles from a
    BUILD's last qkv_r word to its done token (the quantisers' work left after the frame)."""
    cocotb.start_soon(Clock(dut.clk, 10, unit="ns").start())
    case = dk_cases.cases(PARAMS)[0]
    words = sum(len(v) for v in case.inputs.values()) + len(case.cmds)
    tails: list = []
    cyc = await run_case(dut, case, 0.0, 31, 40 * words + 20000, reset=True, pace=23,
                         tails=tails)
    dut._log.info(f"paced_tail: {case.name} in {cyc} cycles; after the last qkv_r word, per "
                  f"BUILD: {tails} (min {min(tails)}, max {max(tails)})")
