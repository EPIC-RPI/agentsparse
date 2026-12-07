# approx-mul: a lower-OR approximate 8x8 multiplier in an int8 MAC array

A worked example study for [AgentSparse](https://github.com/EPIC-RPI/agentsparse), with a
negative result. The code and documents were written by AI coding agents, directed and
reviewed by people (AI-generated, human-orchestrated). It is experimental: read it as an
example of the framework's evidence trail, not as a tuned design.

## What it asks

An 8x8 signed multiplier whose K lowest partial-product columns are each reduced by one OR
gate instead of adders (no carries), in two sign forms (Baugh-Wooley and sign-magnitude),
with an optional correction constant. In the multipliers of an int8 multiply-accumulate
array (the framework's replay core) running TinyLlama-1.1B's `down_proj`: what is its
error, what does it save in FPGA LUTs and ASAP7 area, what does it cost in perplexity, and
is any K worth using? The brief is `brief.md`; the interface the researcher approved is
`contract.md`.

## The answer in three lines

- **No K is worth using in this landing spot.** On the FPGA (routed out of context) every
  working variant is larger than the exact multiplier at every scope, cell (93 to 103
  against 64 LUT), datapath and 16-lane core; no DSP is used on either side.
- **The one saving is an ASAP7 multiplier array without memories** (post-route, TT):
  sign-magnitude K = 6 saves 12.4 % of the datapath area and draws 0.82x its dynamic power
  at gate-level activity, for +1.09 % perplexity; in the whole core with its memories the
  difference is within the flow's ~1 % spread (measured during development).
- **The sign form decides the accuracy** (GPU evaluation, TinyLlama on wikitext):
  sign-magnitude errors cancel (+0.15 % to +2.90 % perplexity at K = 2 to 8, knee between
  4 and 6); Baugh-Wooley errors all point one way (+3.5 % at K = 2, catastrophic from
  K = 6 on one layer).

`verdict.md` has the full answers with a record id behind every number; `dossier.md` is
the generated one-page report; `design.html` is the design browser with a guided tour.

## How to re-run

You need the AgentSparse framework installed from this repository (the `agentsparse`
package and its RTL tools; the injector `torch-model-injector` for the accuracy tier),
then, from this directory:

```
asp check                       # which tools this host has
asp next                        # the study's state and the next step
asp regress --through sim_rtl   # golden model, lint, both modules on all 65,536 pairs
asp sweep --grid K=0,2,4,6,8 --grid CORR=0,1 --through sim_rtl
python scripts/replay_all.py sim <cell ...>      # every generated cell in the replay core
python scripts/real_error.py                     # error on the captured operands
asp doc --check                 # the walkthrough and tour against the RTL
asp dossier                     # dossier.md and audit.md from the records
```

`asp dossier` writes `audit.md` beside `dossier.md`: it is generated and not committed, so
the dossier's links to it resolve once you have run `asp dossier`.

| Tier | Command | Needs |
|---|---|---|
| golden model, lint, RTL simulation, replay core on the capture, real-operand error | `asp regress`, `asp sweep`, `scripts/replay_all.py sim`, `asp replay run --through sim`, `scripts/real_error.py` | Python, Verilator, cocotb, yosys (open tools) |
| mutation | `asp mutate --max 0` | open tools |
| ASAP7 pre-layout | `scripts/replay_all.py --only=asic` | yosys and OpenSTA with the ASAP7 platform |
| FPGA synthesis and place and route (cell, core) | `scripts/replay_all.py --only=impl <cell ...>` | AMD Vivado (2023.2 here), part xcu280 |
| datapath, ASAP7 post-route | `scripts/replay_capped.py ... --scope datapath --through asic-route` | Vivado, OpenROAD and the ASAP7 platform (OpenROAD-flow-scripts) |
| cell, ASAP7 post-route | `scripts/route_all.py asic cell <cell ...>` | OpenROAD, ASAP7 |
| datapath power at gate-level activity | `scripts/dp_power.py exact 6`, `... k6`, ... | OpenROAD, ASAP7 |
| accuracy | `scripts/rescore.sh` (through `scripts/replay_eval.py`) | the injector, a GPU, TinyLlama and wikitext from the Hugging Face Hub |
| captures | `scripts/capture.sh` | the injector, a GPU |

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

- `asp next` lists no stale, dirty, uncheckable or unpaired record; its remaining step is
  the researcher's review. The 5 failed runs it counts are the out-of-context synthesis
  runs that miss 300 MHz, cited in `verdict.md` as negative results (place and route
  closes every one of them).
- The records file is the active records only (`asp results export`): runs retracted
  while this snapshot was built (records made before the harness baseline was declared,
  and two made while a script was being edited) are left out (`decisions.md`).

- The dossier was regenerated once with the released framework, so it ends with the
  fingerprint of its inputs that `asp next` compares. No record was re-run for that.

## Limits

- The landing spot is the framework's replay core (16 lanes, exact 32-bit accumulation),
  standing in for an int8 MAC array; a real array's dataflow is not modelled.
- The routed ASAP7 cost of the whole core was not re-run for this snapshot (about 50
  minutes of OpenROAD per core); the core-scope statement rests on development
  measurements and on this repository's pre-layout records.
- The FPGA costs of the Baugh-Wooley cells and of the library's `mul_trunc6` were not
  re-run (the form is unusable for accuracy).
- The FPGA numbers are out-of-context place and route on a xcu280 part; no bitstream was
  built.
- The study declares no negative control. Mutation testing of the two reviewed modules
  leaves 2 survivors, both equivalent mutants (`decisions.md`). `asp equiv` does not
  apply to these modules in this framework state; the benches check all 65,536 pairs.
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

Apache-2.0 (`LICENSE`, `NOTICE`). The captures and the evaluation documents derive from
TinyLlama-1.1B-Chat-v1.0 (Apache-2.0) run on WikiText-2 (CC BY-SA 3.0): see
`data/ATTRIBUTION.md`. Nothing here derives from a model under the Llama licence.
