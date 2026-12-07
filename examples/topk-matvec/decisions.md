# Decisions

The technical decisions of this study and their reasons, curated for publication from the
study's working log. Numbers that carry a record id are records of this repository;
numbers marked "measured during development" come from the study's earlier runs and were
not re-run for this snapshot.

## Starting point

The study began from an earlier single-module unit that selected the K largest activations
with a streaming insertion list (one 29-bit entry per kept element: magnitude, value,
index). It was ported into the study layout unchanged, then replaced (next entry). A first
sweep of that design at small sizes showed what the brief suspected: K drives its area
(the insertion list), N_IN barely does, and the critical path is the multiply, not the
selector.

## Architecture: magnitude histogram and threshold

Candidates and their predicted costs are in `contract.md` section 9 (insertion list,
sorting network, histogram threshold, bit-serial radix select, fixed threshold). Chosen:
the histogram threshold, because an int8 magnitude takes only 129 values, so the
selector's state is 129 counters whatever K is, where the insertion list keeps 29
flip-flops per kept element. It selects exactly the policy's set (`tie="low_index"`): the
second pass keeps the first `take` elements equal to the threshold T in index order. The
price is two passes over the activation buffer: selection takes 2·N_IN + (128 − T) + 4
cycles instead of N_IN + K.

The unit was split into eight modules, one job each (`walkthrough.md`), with a golden
function per module. Interface changes against the replaced design: the activation vector
is read from a buffer through a synchronous read port (twice) instead of streamed in once;
the K-wide index output is dropped, and the selection is observable as the column
addresses the unit reads.

The replaced insertion list, measured during development at the brief's size (N_IN =
5,632, N_OUT = 16, Vivado out-of-context synthesis, not routed): 42,957 LUT at
K = 704 and 83,300 LUT at K = 1,408; its ASAP7 pre-layout area at K = 704 was
18,402 um2 (165k cells; not routed). It was not re-run for this snapshot: its RTL is not part of this repository.
The brief's "about 57k LUT" was not reproduced at N_OUT = 16.

## The dense baseline is the same unit with a counter

`DENSE = 1` (with K = N_IN) instantiates `dense_select` instead of `topk_select`: the same
column port, the same MAC lanes, every column read once, no histogram pass. The brief's
literal "same unit with K = N_IN" would charge the dense case a useless first pass
(contract assumption 5). It is declared as a point of the unit (`study.toml [baseline]`),
so `asp sweep` and `asp asic --role baseline` build it and record it beside each candidate.

The dense baseline cannot replay the captures: the agreement step compares the capture's
policy (K kept columns) with the point (every column) and refuses by construction. Its
cycles are data-independent (N_IN + 4 per vector), so the paired run on the testbench's
vectors is the comparison.

## Testbenches

- The top testbench resets the unit in each phase of a job (pass 1, scan, pass 2, MAC
  tail), requires every output idle after reset and the next job bit-exact. This came
  from a mutation finding on the replaced design, where most survivors were reset mutants.
- It requires `busy` high on every cycle of a job and pulses `start` inside pass 1, the
  scan and pass 2, requiring it to be ignored. A first mutation run found that a unit
  whose `busy` dropped early passed; these checks were added for it.
- The histogram testbench returns to the falling edge after reading the bins: reading
  with 1 ns timer steps once put a `clear` between two falling edges with no rising edge
  (a testbench bug, not a design bug).
- The unit has no ready/valid interface (both memory ports are synchronous RAM ports), so
  there is no back-pressure behaviour to test; a landing spot with memory latency needs
  one (contract section 2).

## Mutation survivors that are kept

The surviving mutants of `asp mutate` are reset values of registers that are rewritten
before any use: the histogram counters (cleared at every start), the filter's tie counter,
the scan's registers loaded at scan start, the selector's index and count, the MAC lanes'
product registers and the top's column-valid and activation registers. The
reset-in-every-phase test makes the reset of every register that is used before being
rewritten observable, and no such mutant survives. These resets are kept: the style
contract asks for a reset, and they make power-up state deterministic for gate-level and
ASIC flows.

## Accuracy is scored in float32

Perplexity is computed from float32 log-likelihoods (`--softmax-dtype float32`). Scored
in bf16, every perplexity sat on a grid of about 0.0074; the brief's earlier figures
(14.81 / 17.35 / 26.03) were bf16-scored and moved by less than 0.05 when re-scored. The
ranking and the reading (the sparsity, not the int8 arithmetic, is the cost) did not
change.

## The linear law is `div`, stated in both spec files

The injector's int8 linear law is selectable: `vllm` (the default) or `div`, the law this
study's captures, simulations and evaluations were made with. Both `spec.json` and
`eval/spec_eval.json` state `"law": "div"`, so every record reads the law it ran under.
A spec without a law would mean `vllm` and mark the records "old law".

What moving to `vllm` would take: set the law in both files; re-capture the three
captures (`eval/run_capture.sh`, GPU); re-run the records that ran on data (the replays at
K = 704 / 1056 / 1408, the sweep through `sim_rtl`, the gate-level runs) and the four
fixed-point evaluations. The RTL would not change (the unit takes and returns integers;
only input codes on rounding ties, about one in 10^5, and the epilogue move). Synthesis,
place and route and ASIC records do not read the law.

## No memory-path harness

The unit's column port would become the memory-path harness's request interface (one
four-request column per kept activation, in ascending address order) and would need a FIFO
of pending (x, index) pairs. The calibrated port pricing already says such whole-column
bursts run at 0.98 port efficiency, so a harness simulation would mainly re-measure the
profile. What it would add is the stall behaviour of pass 2 under back-pressure, which
this unit (no handshake) cannot express: that is the next step if the study continues,
and why the contract lists it as a landing-spot difference.

## Projection

`scripts/record_traffic.py` turns the measured column counts into the landing spot's
request mix (2,048-byte int8 columns of the full `down_proj`, column-major, four
16-beat requests per column on the calibrated `axi3_hbm_pc_256` port), one candidate and
one dense record per K at the model tier, each with the `preamble_cycles` of the paired
`sim_rtl` record. `scripts/project.sh` runs the package's `request_pricing` with each
side's preamble as fixed cycles, then `end_to_end_share` with `down_proj`'s share of a
decoder layer's weight bytes (0.262, from the model's `config.json`) and of the MLP block's
(1/3). The model has no overlap of one vector's preamble with the previous vector's column
reads; overlapping them (double-buffered activations and a second histogram, not built)
would recover the preamble share.

## What every cost covers

- **Slice.** N_OUT = 16 MAC lanes: 1/128 of the 2,048-output `down_proj`. Area, LUT, power
  and `bytes_read` are per slice. A full layer would be 128 slices or 128 passes; neither,
  nor any sharing of the selector between slices, was built.
- **Activation buffer.** N_IN = 5,632 bytes in a synchronous RAM outside the unit, not
  costed. The candidate reads it twice per vector, the dense unit once; these reads are
  not in `bytes_read`.
- **Power** is reported where the flow measured it (ASAP7 post-route, gate-level activity
  on the study's own testbench). The dense unit finishes the same tests and vectors in
  about half the cycles, so its port stimulus differs; energy per vector is derived from
  power and cycles in the verdict, never recorded.

## ASAP7 flow notes

- The flow replaces the vendor TT liberty file for inverters and buffers with a copy
  carrying the LEF areas (the original states every INV/BUF area 16 times its footprint
  and the clock inverter as area 0, which distorted TT netlists). Records made before
  that correction were retracted during development; every ASAP7 record here is made
  with the corrected file.
- Hold is repaired at clock-tree synthesis on estimated parasitics only; there is no
  post-route hold repair. Read the routed hold slack in each record.
- Differences of a few per cent in routed area between flow versions with the same RTL
  were seen during development: read cross-version differences of that size as flow
  changes, not design changes.

## This snapshot

The study was re-run from its sources on the public release of the framework, in this
repository, so every record names a commit of it. What changed on the way:

- **Style contract.** `study.toml` uses `max_module_statements` (the old `max_module_lines`
  key is no longer read). Today's storage rule (hardware-style S9) found `count_q` in
  `mag_histogram` (129 x 13 = 1,677 flip-flops reset word by word) larger than the 1,024
  bits a computing module may hold. It is declared a register bank at its declaration:
  a comment only, no logic changed. The array must be flip-flops: `clear` empties all
  129 counters in one cycle and any one of them counts up, which no RAM does. All
  benches, the gate-level runs and the mutation run were repeated on it. The three
  `case (state_q)` statements without `unique` are lint notes (deferred to a later round
  of the style contract) and are left as they are.
- **Captures** were re-taken with the public injector (`eval/run_capture.sh`), keeping the
  first 16 weight rows (the unit's N_OUT) instead of 64. Their inputs, selections and
  integer outputs are identical to the development captures' (checked array by array).
  The injector writes the spec file's absolute path into each manifest; the script makes
  it relative to the study root.
- **Evaluation documents** (`eval/f32/`) had the absolute study path the injector writes
  replaced by the study-relative path before `asp results import`.
- `scripts/asic_baseline.py`, a workaround for an `asp asic --role baseline` defect of the
  development framework, is not included: `--role baseline` builds the baseline point now.
- **A negative control is declared** (`study.toml`, `[[negative_control]]` `mutant-count8`):
  the `cols_read` counter narrowed to 8 bits (`COUNT_W = 8`). The top testbench checks the
  counter by its increase over one job, so the fault shows only once 256 or more columns
  are read between two resets. At the base point (K = 704, every job reads 704 columns)
  the bench catches it (the counter rises by 192, 704 modulo 256); at the small point
  N_IN = 256, K = 32 that the gate-level and mutation runs use, the benches do NOT catch
  it: no test reads 256 columns without a reset in between. A job at the small point that
  reads every column (the dense baseline, 256 columns) or eight back-to-back K = 32 jobs
  without a reset would expose it there; neither is in the bench today. It is a finding
  about the benches' coverage, not about the design.
- **What the re-run reproduced.** Every number the development records gave came out the
  same here: perplexities to the last digit, routed LUT, cycles, cycles per element on the
  captures, ASAP7 areas, hold slacks and gate-level power, gate-level simulation (9,325
  cycles matched) and the mutation score (0.894; 152 killed, 18 survived, 13 equivalent,
  2 invalid, where development read 151 / 18 / 14 / 2: one mutant counted equivalent then
  is killed by a bench now; the 18 survivors are the same reset values). One difference: the projection's speedups read 7.12 / 4.93 / 3.77 instead of
  7.11 / 4.92 / 3.76, because `scripts/record_traffic.py` takes each side's preamble from
  the latest `sim_rtl` record at that K, which here is the testbench run on synthetic
  vectors (5,709 cycles at K = 704) and was the replay of the capture (5,763 cycles) during
  development. The layer-level figures (1.29 / 1.26 / 1.24) do not change at two digits.
- **The published records file is an export.** `results/records.jsonl` is the output of
  `asp results export` over the full file this snapshot was built with: the active records
  as stored, with host paths scrubbed (the ASAP7 flow writes absolute build paths into its
  artifacts). Left out: 96 runs retracted while the snapshot was built, because they had
  been recorded while untracked files sat in the working tree (marked dirty), each re-run
  on a clean tree, and their retraction records.
- **The skipped golden test.** `model/test_topk_matvec.py::test_golden_on_capture` needs a
  capture and runs only under `asp regress --replay captures/k<K>/...`; the replay runs at
  K = 704, 1056 and 1408 pass it (14 golden tests, agreement on all 50 vectors). A run
  without `--replay` skips it by design, and `asp next` reports the latest such run.
