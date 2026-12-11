# Notes: what we learned building hardware with agents

These pages record what was learned while coding agents, directed by a person who wrote no
code, built AgentSparse and, with it, a decode kernel for a small LLM on an AMD Alveo U280.
They are background reading for FPGA and co-design researchers: findings stated with their
evidence and their limits, not a manual. For how to use the framework, start from the
repository's README and the guides in [`docs/`](../).

The code these notes describe was written by AI agents under human direction, and the
release is experimental. The notes claim no first and no best; where we looked for prior
work and found none, they say "we are not aware of".

## The pages

| Page | What it says |
|---|---|
| [Methods that paid off](methods.md) | Nine working methods that changed outcomes: composed RTL co-simulation before a link, an executable reference with planted defects, accuracy on the hardware's own arithmetic, failing-endpoint post-mortems (with a corrected link stop rule), out-of-sample tests of models, independent review |
| [Floorplanning a multi-SLR dataflow kernel](floorplanning.md) | What the links of our kernel showed about the open floorplanning recipe: density of SLR0 rather than crossings, no DDR master, budgeting in slices, usable crossing columns. Complements [`docs/floorplan.md`](../floorplan.md) |
| [Hangs in HLS dataflow designs](hls-hangs.md) | Four classes of hang met in a TAPA task graph, what evidence each needs to show, and the order of checks that caught all of them before a link |
| [What the U280's HBM ports gave us](u280-hbm.md) | Measured port rates, the 32-master limit, why no DDR, and how the decode kernel's weight and K/V streams fared |
| [Design rationale of the decode kernel](decode-kernel-design.md) | The kernel's architecture and the reason for each choice: one bit-defining emulator, integer linear layers, port-bound weight streaming, an HLS and RTL task graph, sparse attention for long context |
| [Timing closure at 300 MHz](timing-closure.md) | From 189 MHz to about 295 MHz on the card: what moved the clock, what did not, and which router messages are stop signals |
| [What the agents got wrong](agent-failures.md) | A taxonomy of 94 agent mistakes in 13 classes, who caught each, and the safeguards that were themselves wrong |
| [Related work](related-work.md) | Dataflow HLS and floorplanning, HBM benchmarks, LLM accelerators on HBM FPGA cards, quantisation and sparse attention, agent-built hardware |

## Where to start

- **You are linking a large TAPA or dataflow kernel on a multi-SLR card:** read
  [floorplanning](floorplanning.md), then [timing closure](timing-closure.md), then
  [`docs/floorplan.md`](../floorplan.md) for the commands.
- **Your HLS dataflow design hangs, or might:** read [HLS hangs](hls-hangs.md), then
  [`docs/verification.md`](../verification.md) for the two detectors.
- **You are planning memory traffic on the U280:** read [U280 memory](u280-hbm.md), then
  [`docs/memplan.md`](../memplan.md).
- **You are deciding how far to trust agent-written hardware, or how to run agents on it:**
  read [what the agents got wrong](agent-failures.md) and [methods](methods.md).
- **You want the kernel's architecture:** read the [design rationale](decode-kernel-design.md)
  and [related work](related-work.md).

## Where these notes come from

The pages were written for outside readers from the project's internal working notes,
review reports and run logs, which are not published. Every number on them was traced to
the note, log line or report it came from; statements those sources did not support were
cut or softened. Where a page and a guide in `docs/` overlap, the guide describes the
command and the page describes what was found while using it.

## How numbers are labelled

Every number carries what it was measured on and at which tier:

- **simulation**: software, C, RTL or co-simulation;
- **out of context**: one module synthesised or routed alone in Vivado;
- **link**: the reports of a routed `v++` link of the whole design;
- **card**: measured on the U280;
- **derived** or **model**: arithmetic or a model built on measured numbers, said where used;
- **published**: from a cited paper or vendor document.

## Limits that apply to every page

- **One board.** One Alveo U280 with the `xilinx_u280_gen3x16_xdma_1_202211_1` shell. No
  other board or shell was tried.
- **One toolchain.** Vitis and Vivado 2023.2.2, XRT 2.16, TAPA 0.1.20250815.
- **Small models.** The decode kernel runs a 1B-parameter model at batch 1; nothing here was
  tested on larger models.
- **Not repeated.** Links were each run once; Vivado's run-to-run variation was not
  measured. Most findings rest on one design family (a memory-side skeleton, a toy kernel
  and the 1B kernel), built by one project.
- **The kernel's sources** are in `examples/decode-kernel/`, a frozen snapshot: its card
  numbers can be recomputed from the committed card outputs, but re-running them needs the
  vendor tools, the card and Meta's weights (its reproduction page says which).
