# decode-kernel: a Llama-3.2-1B decode kernel on one Alveo U280

An HBM-only decode kernel for Meta's Llama-3.2-1B (its SpinQuant INT4 export: 4-bit
weights, 8-bit activations), with exact integer linear layers and binary32 element-wise
stages between them, on one AMD Alveo U280, at batch 1 with greedy decoding,
up to 65,536 positions, with a dense and a sparse attention mode. It was built with the
[AgentSparse](../../agentsparse/README.md) tools. The code and documents were written by AI
coding agents, directed and reviewed by people (AI-generated, human-orchestrated). It is
experimental: read it as an example of what the tools carried to a bitstream, not as a
tuned accelerator.

This directory is a **frozen snapshot**. The design was developed in eight separate
studies (the kernel definition and emulator, the integration, the element-wise tasks, the
memory tasks, the K/V quantiser, the attention unit, the linear engine, and the weight
export); their files are assembled here in one tree, without their history, at the
commits the released bitstream was linked from. No further work on it is planned.

## What is here

| Directory | What |
|---|---|
| `hw/` | the hardware: the sequencer, the glue and the TAPA program `dk_top` (`hw/tapa/`), the stream and memory-layout definition (`hw/streams.toml`, `hw/layout/`), and each unit under `hw/<unit>/` (`attn` and `lin4` in RTL, `elem`, `mem`, `qkv` in HLS C++), each with its walkthrough |
| `model/` | the kernel's executable definition: the NumPy emulator, packer and graph model, with their tests; each unit's golden model under `model/<unit>/`; the weight export, the GPU mirror of the emulator and the card call definitions under `model/export/` |
| `sim/` | the TAPA software simulation and co-simulation of the whole kernel; each unit's benches under `sim/<unit>/` |
| `link/` | the link and floorplan scripts, the link's committed inputs (`link/link_1b_n2/`) and the repeat-link script with its page `link/RELINK.md` |
| `card/` | the host scripts that build, check, run, compare and record card calls |
| `evidence/` | every published number with its source (`numbers.csv`, `derive.py`), the card outputs per call, link extracts, the 22 card records of the bitstream (`records.jsonl`) |
| `provenance/` | the breakdown of the routed design's LUT by origin |
| `docs/` | the pages below |

## Design browsers

The two RTL units each have a generated design browser, a single self-contained page with
the module hierarchy, schematics drawn from the netlist, state machines, waveforms from
the benches and the walkthrough beside the code:

- the linear engine: [`hw/lin4/design.html`](hw/lin4/design.html) (35 modules)
- the sparse attention unit: [`hw/attn/design.html`](hw/attn/design.html) (42 modules)

GitHub shows `.html` files as source: download a page, or open it from a clone, in a
browser. Both were generated from this snapshot with `asp doc` (`docs/reproduce.md`). The
generator reported 22 and 17 check problems (places where a walkthrough's claim did not
match the RTL or the records); they were not examined (`docs/limits.md`). The HLS units
and the kernel as a whole have no such page; their walkthroughs are `hw/walkthrough.md`
and `hw/<unit>/walkthrough.md`.

## The evidence in four lines

- 22 card records on the released bitstream: 21 calls, from 16 to 65,535 positions, dense
  and sparse at two page budgets, 2,447 decode steps in all, whose every step's token,
  fed-back token, top-two ids and values and appended K/V words equal, bit for bit, the
  reference runs of a GPU mirror of the emulator's integer arithmetic (the block inputs
  too in the 19 calls run with probes on); and one refused call with the expected status
  (`evidence/numbers.csv` rows `exact-01` to `exact-04`; `evidence/records.jsonl`). The
  quantisers' codes were not compared on the card, and the status block was checked only
  for its status, step count and echoed scalars (`docs/evidence.md`, "What 'equal'
  means"). The mirror itself was compared with the NumPy emulator directly on two calls, on
  earlier bitstreams.
- Kernel clock measured on the card: 294.96 MHz on average (300 MHz requested, 299.8 MHz
  after v++ scaled it) (`clock-01`, `clock-02`).
- 4.567 ms a token at a 16-token context, dense; 9.368 ms at 65,528 tokens, sparse budget
  B70; 63.084 ms at 65,528 tokens, dense (`cycles-02`, `cycles-14`, `rate-08`).
- A second link from the committed inputs reproduced the floorplanned top byte for byte
  and the utilisation exactly, at 299.3 MHz; its card runs matched the same references,
  with cycle counts within 0.033 % (`docs/evidence.md`, "The repeat link").

What is not shown (no independent audit, no fault cases on this bitstream, accuracy
measured on GPU emulators rather than on the card) is in [`docs/limits.md`](docs/limits.md).

## Pages

| Page | What |
|---|---|
| [`docs/definition.md`](docs/definition.md) | what the kernel computes: units, task graph, number formats, memory plan, interface, what "bit-exact" is measured against |
| [`docs/evidence.md`](docs/evidence.md) | the card evidence set call by call, clock, utilisation, the repeat link, with a source for every number |
| [`docs/limits.md`](docs/limits.md) | what is not shown, and numbers stated elsewhere without a source here |
| [`docs/reproduce.md`](docs/reproduce.md) | what can be run again, by tier: Python, open tools, vendor tools, the card, Meta's weights |
| [`docs/licences.md`](docs/licences.md) | this snapshot's licence and the third-party material it uses or cites |

The design rationale is in the framework's
[decode kernel note](../../agentsparse/docs/notes/decode-kernel-design.md).

Comments and documents in this tree refer in places to working documents of the studies
that are not published: the kernel contract and its section numbers, the studies' design
logs, question logs and run notes, and the project's notes. `docs/definition.md` is the
condensed, published form of the contract.

## What you can run

Before publication, from copies of this tree and without a card or vendor licence: the
emulator's, the sequencer's and the host's tests; the recomputation of every published
number from the committed card outputs; the RTL units exported as TAPA tasks; the TAPA
software simulation of the toy-D kernel program (both RTL units Verilated); the linear
engine's and the K/V quantiser's benches through the framework, the attention unit's module
by module, the element tasks' and the sequencer's only with a lint step waived; and the
floorplan applied from its committed solution, on a TAPA work directory from the vendor
tier. The memory tasks' golden tests need the kernel study's history, which is not
published. With Vitis and Vivado 2023.2 and TAPA: the link (not repeated from this tree).
With Meta's weights and a GPU: the export and the reference runs. With all of these and an
Alveo U280: the card evidence set. `docs/reproduce.md` has the commands and, at its end,
exactly what was run and with what result.

Unlike the two other examples, this is not one `asp` study: it joins eight studies' units
in one TAPA task graph, built and checked by its own scripts (the framework has no record
tier yet for such a composed kernel). `asp next` and `asp dossier` do not apply to this
directory. A unit's benches run under the framework's commands after
`python sim/study_view.py <unit> OUT` rebuilds that unit's study shape.

## Weights and bitstream

No model weights are included. The export scripts read Meta's checkpoint
`meta-llama/Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8`, which you obtain from Hugging Face
under the Llama 3.2 Community License; the card images are made from it. Built with Llama.

The bitstream is not in the tree. It is to be published as a release asset of this
repository and may not be there yet; the file the card ran is
`dk_top.xclbin`, 75,589,167 bytes, sha256
`fe78d8d2b8863b8961b2bdd1796e4b29fb414d441d4066f70ca1d61c751e52ec`
(`evidence/link/xclbin.sha256`), for the platform `xilinx_u280_gen3x16_xdma_1_202211_1`.
It holds no weights; they are uploaded to the card's memory with each call's images. As
built (the file with this sha256), its embedded build metadata includes the v++ command
line, which names the build machine's directories. A published copy may have that
metadata removed; its sha256 then differs, and the release's notes give both.

## Licence

Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Third-party material and its
licences: [`docs/licences.md`](docs/licences.md).
