# topk-matvec: exact top-K column selection for a sparse matrix-vector unit

A worked example study for [AgentSparse](https://github.com/EPIC-RPI/agentsparse). The code
and documents were written by AI coding agents, directed and reviewed by people
(AI-generated, human-orchestrated). It is experimental: read it as an example of the
framework's evidence trail, not as a tuned design.

## What it asks

TinyLlama-1.1B's `down_proj` input is made sparse per token: only the K activations of
largest magnitude are kept (K = 704, 1056, 1408 of 5,632), so the matrix-vector product
reads K weight columns. Can a hardware unit select exactly those K columns at a cost that
does not grow with K, what does it cost against the same unit reading every column, how
fast is it, and what does the accuracy cost? The full brief is `brief.md`; the interface
the researcher approved is `contract.md`.

## The answer in three lines

- **Yes, at a cost flat in K** (routed FPGA out of context, ASAP7 post-route): the
  histogram selector costs 2,249 to 2,264 LUT against 1,511 for the same unit reading every
  column, and 2.42 to 2.43x the dense unit's ASAP7 area, at every K; the replaced insertion list
  needed 42,957 to 83,300 LUT (measured during development).
- **It is about 2x slower per vector in the brief's harness** (RTL simulation): it reads
  the activation buffer twice, and reads only 12.5 % to 25 % of the weight bytes; a layer
  speedup of 1.24 to 1.29 is a *projection* on an HBM port model, not a measurement.
- **Accuracy is set by the sparsity** (GPU evaluation, TinyLlama on wikitext): perplexity
  14.79 dense, 17.32 / 19.55 / 26.07 at K = 1408 / 1056 / 704; the int8 arithmetic adds
  at most 0.21.

`verdict.md` has the full answers with a record id behind every number; `dossier.md` is
the generated one-page report; `design.html` is the design browser with a guided tour.

## How to re-run

You need the AgentSparse framework installed from this repository (the `agentsparse`
package and its RTL tools; the injector `torch-model-injector` for the accuracy tier),
then, from this directory:

```
asp check                       # which tools this host has
asp next                        # the study's state and the next step
asp regress --through sim_rtl --variant hist-threshold      # golden, lint, RTL simulation
asp regress --set K=704 --replay captures/k704/model.layers.10.mlp.down_proj \
            --through sim_rtl --variant hist-threshold      # on the real layer-10 capture
asp doc --check                 # the walkthrough and tour against the RTL
asp dossier                     # dossier.md and audit.md from the records
```

`asp dossier` writes `audit.md` beside `dossier.md`: it is generated and not committed
(it would be megabytes on a larger study), so the dossier's links to it resolve once you
have run `asp dossier`.

| Tier | Command | Needs |
|---|---|---|
| golden model, lint, RTL simulation, real-data replay | `asp regress`, `asp sweep --through sim_rtl` | Python, Verilator, cocotb, yosys (open tools) |
| yosys estimate (`est_fpga`), equivalence, mutation | `asp regress --through est_fpga`, `asp equiv`, `asp mutate` | open tools |
| projection | `scripts/record_traffic.py`, `scripts/project.sh` | open tools |
| FPGA synthesis and place and route, gate-level simulation | `asp sweep ... --through route_fpga`, `asp gls` | AMD Vivado (2023.2 here), part xcu280 |
| ASAP7 pre-layout and post-route, power | `asp asic`, `asp asic --route --activity gate` | yosys, OpenROAD and the ASAP7 platform (OpenROAD-flow-scripts) |
| accuracy | `eval/run_eval.sh`, then `asp results import --pair-on workload eval/f32` | the injector, a GPU, TinyLlama and wikitext from the Hugging Face Hub |
| captures | `eval/run_capture.sh` | the injector, a GPU |

The exact commands behind every record are in `decisions.md` and in each record's `tools`
and `note`.

## What `asp next` and the dossier still say, and why

This directory is a snapshot of a study that was developed as its own git repository, as
`asp new` makes them. Its history is not part of this repository, so:

- **Here, `asp next` begins "not a git repo"** and does not judge whether a record is
  stale: each record names a commit of the study's own history, which is not here. To
  work on the study, copy this directory out and commit it as a new repository; the
  records then read as "commit cannot be checked" until they are run again there.
- **"The framework moved since the last passing regression"**: the records were made on
  the framework as it was just before the fixes made for the release (see "Where the
  records come from"). `asp regress --through sim_rtl --no-record --keep-going` runs the
  regression on the framework you have.

In the study's own repository, at the commit this snapshot was taken from:

- **13 records whose commit cannot be checked**: the accuracy records imported from the
  injector's result documents (`eval/f32/`). The injector of this framework state does not
  write the study's commit into its documents, so `asp results import` records them with
  no commit, and `asp next` lists them as not fresh. They were made from the committed
  sources of the study (`eval/run_eval.sh`, `eval/*.json`); later framework
  versions record the commit.
- **Perplexity cells marked ≠ in the dossier**: each accuracy candidate is a separate
  injector document, so its ratio is over a baseline from another document; the int8
  candidates are set beside the float dense model there, and beside the int8 dense model
  (`54b4a7`) in `verdict.md`.
- **Negative control `mutant-count8`, caught at 1 of 18 points**: see Limits.
- **One golden test skipped** in the latest run without a capture: the capture test runs
  only with `--replay`, and the three replay runs pass it (`decisions.md`).
- The records file is the active records only (`asp results export`): runs retracted
  while this snapshot was built are left out (`decisions.md`, "This snapshot").

- The dossier was regenerated once with the released framework, so it ends with the
  fingerprint of its inputs that `asp next` compares. No record was re-run for that.

## Limits

- Every cost is for a 16-output slice (1/128 of the layer) and leaves out the 5,632-byte
  activation buffer the unit reads twice; sharing the selector between slices was not
  built (`decisions.md`, "What every cost covers").
- The landing spot is a synchronous column RAM; a weight memory with latency would need a
  handshake on the column port, which this unit does not have.
- The FPGA numbers are out-of-context place and route on a xcu280 part; no bitstream was
  built.
- **The benches' coverage, from the declared negative control** (`study.toml`): a
  `cols_read` counter narrowed to 8 bits (`COUNT_W = 8`) is caught at the full-size point
  (every job reads 704 or more columns), but it is NOT caught at the small point
  N_IN = 256, K = 32 that the gate-level and mutation runs use: no test there reads 256
  columns between two resets. `decisions.md` says which vector would expose it.
- Mutation testing leaves 18 survivors at the small point, all reset values of registers
  that are rewritten before use (`decisions.md`, "Mutation survivors that are kept").
- No property files: `asp prove` has nothing to prove in this study.

## Where the records come from

Every record in `results/records.jsonl` was made in the study's own repository, on the AgentSparse
release tree of 2026-12-02 before a set of framework fixes made for the release (it
appears in the records as package `0.2.0.dev0+b4b1a75`, the local commit that tree was
committed as; its git tree id is `76169b8035ea3a0bac899513151dcec94d996498`). The public
repository carries the framework under a different commit. The framework defects met on
the way are worked around in this study's scripts (`decisions.md`, "This snapshot");
later framework versions fix them.

## Licence and data

Apache-2.0 (`LICENSE`, `NOTICE`). The captures, the model's `config.json` and the
evaluation documents derive from TinyLlama-1.1B-Chat-v1.0 (Apache-2.0) run on WikiText-2
(CC BY-SA 3.0): see `data/ATTRIBUTION.md`. Nothing here derives from a model under the
Llama licence.
