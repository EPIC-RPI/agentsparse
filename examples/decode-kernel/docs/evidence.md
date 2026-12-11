# Evidence

What was shown on the card, with the file or record behind each number. The bitstream is
`dk_top.xclbin`, sha256
`fe78d8d2b8863b8961b2bdd1796e4b29fb414d441d4066f70ca1d61c751e52ec`
(`evidence/link/xclbin.sha256`), linked on 2026-11-30 and run the same day on one Alveo
U280 (shell `xilinx_u280_gen3x16_xdma_base_1`, XRT 2.16.204). Every number below is a row
of `evidence/numbers.csv` (named by its `id`), a record of `evidence/records.jsonl` (named
by its record id), or a file named beside it. `evidence/derive.py --check` recomputes the
table from the committed card outputs and records and fails if a value moves.

## Verdict

- **Function.** 22 card records on this bitstream: 21 calls equal, bit for bit, to their
  references in what was compared (next section: not the quantisers' codes) and one refused call that returned the expected status (`exact-01` to
  `exact-03`). The compared calls cover positions from 16 to 65,535, dense attention and
  sparse attention at two page budgets, and 2,447 decode steps in all (`exact-04`), the
  longest calls 1,024 steps (`exact-05`, `exact-06`).
- **Clock.** 300 MHz was requested; timing failed by 0.002 ns after the last optimisation
  pass, v++ scaled the kernel clock to 299.8 MHz, and the clock measured on the card is
  294.96 MHz on average over the 12 timing pairs, from 294.86 to 295.12 MHz (`clock-01` to
  `clock-05`). "About 295 MHz" is the fair wording.
- **Speed.** 4.567 ms a token (219.0 tokens/s) at a 16-token context in dense mode;
  9.368 ms (106.7 tokens/s) at 65,528 tokens in sparse mode with budget B70; 63.084 ms
  (15.9 tokens/s) at the same context in dense mode (`cycles-02`, `rate-01`, `cycles-14`,
  `rate-14`, `rate-08`, `rate-07`).
- **Repeat.** A second link from the committed inputs gave the same floorplanned top byte
  for byte, the same utilisation and a 299.3 MHz clock; on the card its calls matched the
  same references and its cycle counts stayed within 0.033 % of the original bitstream's
  (section "The repeat link").
- **Not shown:** see `docs/limits.md`. In short: nobody outside the project has audited
  this; no fault case ran on this bitstream; accuracy was measured on GPU emulators, not
  on the card.

## What "equal" means

Each compared call is checked by `card/l1b_read.py` against the reference run of a GPU
mirror of the kernel's NumPy emulator. Compared bit for bit in every one of the 21 calls:
every step's token, the token fed back, the top-two ids and values, and the K/V words each
step appended (`k_new`, `v_new`, `sv_new`); in the 19 calls run at probe level 2 also the
block inputs (`block_in`). **Not compared on the card:** the quantisers' codes and zero
points (`q_codes`, `attn_in_*`, `o_in_*`, `mlp_in_*`, `down_in_*`, `head_*`); every probe-2
`read.log` prints "the reference has no such probe" for all eleven, because the reference
runs hold none. Of the status block only the magic word, the status (0), the step count
and five echoed scalars (`eos`, `mode`, `probe`, `n_steps`, `pos0`) are checked; the timing
words (cycle and loop-trip counters) are printed, not compared. The mirror itself was
compared with the NumPy emulator directly on two calls, on earlier bitstreams (sparse 4k
from the card's own buffers, and the sparse 16k reference). Sources: the 21 `read.log`
files under `evidence/card_n2/` and `evidence/card_short/`, and `card/l1b_read.py`.

## The card evidence set

Contexts are the call's `pos0`, the tokens already in the cache. "Steps" are the decode
steps compared. The compared runs are at probe level 2 (all probes) unless stated; the
timing figures come from separate probe-off runs of 8 steps and 1 step of the same call,
`(T8 - T1) / 7` (dense 64k: 7 and 1), so they exclude call start-up
(`evidence/README.md`, "How the per-token numbers are made").

| Call | Attention | Context | Steps | Record | ms a token | tokens/s | Rows |
|---|---|---|---|---|---|---|---|
| refused (`kv_cap` 16 < `pos0` + 1) | dense | 16 | 0 | `20261130T071715-92f0ca` | | | `exact-03` |
| dense16 | dense | 16 | 8 | `20261130T071719-f8bad2` | 4.567 | 219.0 | `cycles-02`, `rate-01` |
| dense200 | dense | 200 | 8 | `20261130T084321-381684` | 4.708 | 212.4 | `rate-19`, `rate-20` |
| dense512 | dense | 512 | 8 | `20261130T084326-acd488` | 4.991 | 200.4 | `rate-21`, `rate-22` |
| dense1024 | dense | 1,024 | 8 | `20261130T084330-862a3e` | 5.452 | 183.4 | `rate-23`, `rate-24` |
| dense2k | dense | 2,048 | 8 | `20261130T071727-d3ff7b` | 6.364 | 157.1 | `rate-03`, `rate-02` |
| dense4k | dense | 4,096 | 8 | `20261130T071731-672eb6` | 8.200 | 122.0 | `rate-05`, `rate-04` |
| dense16k | dense | 16,384 | 8 | `20261130T071737-43d1c6` | 19.179 | 52.1 | `cycles-05`, `rate-06` |
| dense64k | dense | 65,528 | 7 (to position 65,534, the dense limit) | `20261130T071944-1b462a` | 63.084 | 15.9 | `rate-08`, `rate-07`, `exact-08` |
| sparse200 | B70 | 200 | 8 | `20261130T084335-4512ee` | 4.811 | 207.8 | `rate-25`, `rate-26` |
| sparse512 | B70 | 512 | 8 | `20261130T084339-3d9455` | 5.183 | 192.9 | `rate-27`, `rate-28` |
| sparse1024 | B70 | 1,024 | 8 | `20261130T084343-76e580` | 5.645 | 177.1 | `rate-29`, `rate-30` |
| sparse2k | B70 | 2,048 | 8 | `20261130T071723-664407` | 5.859 | 170.7 | `rate-10`, `rate-09` |
| sparse4k | B70 | 4,096 | 8 | `20261130T071741-b17b84` | 5.955 | 167.9 | `rate-12`, `rate-11` |
| sparse16k | B70 | 16,384 | 8 | `20261130T071746-538296` | 6.565 | 152.3 | `cycles-08`, `rate-13` |
| sparse16k, long | B70 | 16,384 | 256 | `20261130T071919-0af628` | | | `exact-07` |
| sparse64k | B70 | 65,528 | 8 (to position 65,535) | `20261130T071927-7e46c6` | 9.368 | 106.7 | `cycles-14`, `rate-14` |
| sparse4k B140 | B140 | 4,096 | 8 | `20261130T071751-414985` | 7.08 | 141.2 | `rate-16`, `rate-15` |
| sparse16k B140 | B140 | 16,384 | 8 | `20261130T071756-e2374c` | 7.679 | 130.2 | `cycles-11`, `rate-17` |
| sparse64k B140 | B140 | 65,528 | 8 | `20261130T071936-d2bc13` | 10.214 | 97.9 | `cycles-17`, `rate-18` |
| generation from a 164-token prompt | dense | 164 | 1,024, probes off | `20261130T085332-fecf22` | | 194.8 over the whole call | `rate-31`, `exact-05` |
| generation from a 615-token prompt | dense | 615 | 1,024, probes off | `20261130T085342-6b23ec` | | 180.6 over the whole call | `rate-32`, `exact-06` |

The two 1,024-step calls' rates are taken over the whole call, start-up included, and are
not comparable with the per-token column. The cycles a token, and the cycles of the
attention phase alone, of the six main calls are rows `cycles-01` to `cycles-18`; for
example 1,347,127 cycles a token at context 16 dense, of which 179,923 in attention
(`cycles-01`, `cycles-03`). Per-call files: `evidence/card_n2/` (the main set) and
`evidence/card_short/` (the calls at 200, 512 and 1,024 tokens and the two 1,024-step
generations).

Where the time goes, in one line: the weights are read once a token as sequential streams
on 22 ports, so a short-context token costs about the same in dense and sparse mode
(4.708 and 4.811 ms at 200 tokens, `rate-19`, `rate-25`); at long context the attention phase dominates
(4,489,425 of 5,656,696 cycles at 16k dense, `cycles-04`, `cycles-06`), and sparse mode
reads a bounded number of pages, so at 65,528 tokens it is 6.7 times the dense rate
(`ratio-02`).

## The clock

| Quantity | Value | Row |
|---|---|---|
| requested | 300 MHz | `evidence/link/clock_from_link_log.txt` |
| worst negative slack after route | −0.093 ns | `clock-04` |
| worst negative slack of the netlist written to the bitstream (after a post-route physical optimisation) | −0.002 ns | `clock-05` |
| kernel clock chosen by v++ | 299.8 MHz | `clock-02` |
| clock in the xclbin's clock table and reported by `xbutil` | 299 MHz | `clock-03` |
| measured on the card, mean of 12 calls (cycle counter over kernel time) | 294.96 MHz (294.86 to 295.12) | `clock-01` |
| link wall time from placement | 6 h 09 min 03 s | `clock-06` |

## Utilisation and what wrote it

Routed, whole device (platform and kernel): 588,064 LUT, 695,261 registers, 552.5 block
RAM tiles, 874 DSPs (`util-12` to `util-15`, `evidence/link/util_routed.txt`). The kernel
cell: 415,841 LUT (`util-09`). By origin (`provenance/link_1b_n2/README.md`, LUT of the
kernel cell):

| Class | LUT | Row |
|---|---|---|
| A: HLS logic from agent-written C++ | 133,029 | `util-01` |
| B: agent-written RTL units (attention unit, linear engine) | 85,254 | `util-03` |
| C1: control inserted by the floorplan | 259 | `util-04` |
| C2: the framework's cell library inside the RTL units | 108,211 | `util-05` |
| F: HLS operator and control templates | 28,614 | `util-02` |
| D: TAPA templates (FIFOs, relay stations, memory adapters, control) | 57,605 | `util-06` |
| E: adopted open cells (PULP `common_cells`: `stream_fork`, `spill_register`) | 2,869 | `util-07` |

Classes A, B, C1 and C2 are 78.6 % of the kernel's LUT (`util-10`), 85.5 % with the HLS
templates counted with the C++ that instantiates them (`util-11`). "Agent-written" rests on
the project's records of who wrote what, not on a per-line proof, and the breakdown is of
the routed checkpoint, before the post-route optimisation that the bitstream was written
from (`provenance/link_1b_n2/README.md`, "Limits").

## The repeat link

The link was run a second time from the committed inputs, in an empty directory
(`link/relink.sh`; method and acceptance bands in `link/RELINK.md`, "What 'same
result' means"):

- **Before any vendor tool:** the floorplanned top and the pre-place script had the
  original's digests (`link/link_1b_n2/applied.sha256`), exactly.
- **Link:** v++ chose 299.3 MHz; the worst slack of the bitstream's netlist was −0.008 ns
  (the original −0.002 ns); routed LUT, registers, block RAM tiles and DSPs were identical
  to the original's. The new xclbin has sha256
  `2f398a647f1752803bae115d98dc54d3c0a6b3f9e145a9a8dd5ebd072ca3484e` (not expected to
  equal the original's: it carries build times and IDs). It is not released.
- **Card:** the refused call and the 13 calls of the main set (dense16 to dense64k and the
  sparse calls at 2k to 64k, both budgets, the 256-step call) were run on the new bitstream
  with the original's job files. The refused call returned status 1 with no step run; the
  13 others were equal to the same references. The K/V
  read-backs and the status block outside its timing and loop-trip words were byte-equal
  to the original runs'. Cycles a token over the 12 timing pairs differ from the original
  bitstream's by at most 0.033 % (attention phase at most 0.08 %); the measured clock was
  294.77 to 295.20 MHz.
- **Not repeated:** the calls at 200, 512 and 1,024 tokens and the two 1,024-step
  generations.

Files: `evidence/relink/compare.md` (the link comparison), `evidence/relink/compare_cycles.tsv`
and `evidence/relink/compare_bytes.tsv` (the card comparison).

## Accuracy

Task scores (multi-key needle retrieval, HotpotQA and 2WikiMQA at 4k to 16k tokens, dense
and the two budgets) were measured on GPU emulators of the same integer model, not on the
card: `model/export/lc/tables_lck1_hadq.md`, with the scripts beside it. They say how the integer
model and its sparse mode behave on those tasks; they are not a measurement of this
bitstream.

## How it was built

Eight studies made with the AgentSparse tools (`asp new`), each its own repository: the
kernel definition and emulator, the sequencer and integration, the element-wise tasks, the
memory tasks, the K/V quantiser, the attention unit, the linear engine, and the weight
export with its references. Each unit was checked against the emulator in its own study
(golden tests, simulation benches, planted defects, and for the RTL units mutation testing
and bounded formal properties) before the TAPA graph joined them. The code was written by
AI coding agents, directed and reviewed by people. This snapshot does not carry a
count of the reviews or planted defects behind it, so none is given here.
