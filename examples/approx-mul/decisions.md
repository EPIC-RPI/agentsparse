# Decisions

The technical decisions of this study and their reasons, curated for publication from the
study's working log. Numbers that carry a record id are records of this repository;
numbers marked "measured during development" come from the study's earlier runs and were
not re-run for this snapshot.

## Comparison point in the library

The closest cell in the framework's library is `mul_trunc6`: the same Baugh-Wooley array
with the six low columns dropped and no correction. The library's OR idea exists only for
adders (`add_loa4`). Both are cited in the cells' sidecars, and `mul_trunc6` is run beside
the study's cells as the comparison point the brief asks for.

## Order of work

The golden model was written and explored on the layer-10 capture before `contract.md`
was written, to decide assumptions A1 and A2 with numbers; the contract was written before
any RTL was simulated or synthesized.

## Two sign forms (A1)

The brief does not say how signed partial products are formed, so both ordinary forms are
built: two's complement Baugh-Wooley (`mul_or_bw`, the array of the library's
`mul_trunc6`) and sign-magnitude (`mul_or_sm`: magnitudes, unsigned array, conditional
negation). Exploration on real operands showed why the choice matters: the Baugh-Wooley
form's error is a per-product bias, nearly independent of the data, while the
sign-magnitude form's is sign-symmetric. Over a 5,632-term dot product the bias adds up.
`scripts/real_error.py` measures this as records.

## Correction constant (A2, A3, A4)

`C` is the rounded mean shortfall over uniform non-zero operand pairs (bw 0, 3, 33, 349;
sm 0, 3, 33, 178 at K = 2, 4, 6, 8). At K = 2 it is 0 for both forms, so there is no
corrected K = 2 cell. `C` is added only when both operands are non-zero, so a zero
activation (one in six to one in four of the captured ones) still gives exactly zero, and
it enters the final adder with the OR-ed low bits, so it may carry into column K. Known
before measuring: for sign-magnitude the uniform constant at K >= 6 is far above the real
operands' shortfall, so the corrected sm cells at K = 6 and 8 were expected to
over-correct, and do.

## One cell per variant, and the parameterised cells

The replay harness's cell contract lets the core pass only `W`, so the reviewed modules
take K and C from `params.svh`, and `model/or_cells.py` writes one generated copy per
variant into `cells/gen/` with K and C written in; a golden test fails when a copy is
stale. Each generated cell's twin takes K and C as keywords and refuses any value other
than its own variant's, so a run cannot cost one variant under another's name.

Since the harness can set cell parameters, `cells/param/` holds the same two modules with
K and CORR as module parameters (C a localparam looked up from K). Their text below the
parameter list is the reviewed module's (`tests/test_param_cells.py`), their twins equal
the generated twins on all 65,536 pairs, and the RTL equals the twin, so RTL(param) =
twin(param) = twin(gen) = RTL(gen). The accuracy path and the datapath-scope costs use the
parameterised cells; the cell- and core-scope costs use the generated ones. They live in
`cells/`, not beside `hw/rtl/`, because a file added under `hw/` is a source of every
record's design.

## Accuracy is scored in float32

Perplexity is computed from float32 log-likelihoods. Scored in bf16, every perplexity of
this setup fell on a grid of about 0.0074, which hid every single-layer difference and
put sign-magnitude K = 2 below exact. In float32 the single-layer runs rank K
monotonically.

## The linear law is `div`

The injector's int8 linear law is selectable: `vllm` (its default) or `div`, the law this
study's captures and evaluations use. `spec.json` states `"law": "div"`, and the
evaluation specifications carry it (`scripts/replay_eval.py` works around a framework
defect that refused a spec stating its law). Moving to `vllm` would mean re-capturing,
re-running what ran on data and re-running the evaluations; the cells take and return
integers and would not change, and synthesis, place and route and ASIC records do not read
the law.

## Where the cost is measured, and what decides the answer

- Three scopes: the cell between registers, the datapath (16 lanes and the reduction, no
  RAMs) and the replay core (with its RAMs as flip-flops at the small ASIC sizes; the
  harness's FakeRAM macro mode refuses this core).
- The answer rests on the routed tiers (`route_fpga`, `route_asic`). Pre-layout ASAP7
  (`synth_asic`) overstates the sign-magnitude saving and puts K = 0 and K = 4 below exact
  where routing puts them above; out-of-context synthesis misses 300 MHz on some
  sign-magnitude cores that place and route closes. Those synthesis misses are recorded as
  failed runs and are negative results, not errors.
- The flow's run-to-run area spread is about 1 % (the framework's `docs/asic.md`, "What
  difference is resolvable"). A core-scope difference of that size is not resolvable.

## Why the FPGA cells use no DSP

Every FPGA cost of this study reports 0 DSP, the exact baseline's included. The
approximate cells are written as bit-level partial-product logic (AND, OR, adders), which
Vivado's synthesis does not map to a DSP multiplier. The exact baseline (`mul_exact`, the
library's `a * b`) is mapped to LUTs by Vivado's own choice for an 8x8 product: the flow
runs `synth_design -mode out_of_context` with default options and no attribute steers it
(this snapshot's synthesis log of the exact cell holds no DSP mapping, and its utilization
report 0 DSP); which heuristic of Vivado makes that choice was not traced. The replay
harness flags any cost record that uses DSP slices as not comparable. So every cell is costed in the same LUT fabric. Had the exact product
gone into a DSP48, it would cost almost no LUTs, and the LUT-built approximate cells would
compare even worse on the FPGA; that comparison was not made.

## Datapath power

`asp replay run` costs the datapath at default activity only and has no option to dump
the core's simulation for power, so `scripts/dp_power.py` runs the replay core's own
testbench on the datapath-scope run's job (activation rows of the layer-10 capture),
traces it, and routes the datapath alone with gate-level activity from that dump. The
records carry the replay harness's datapath params, so they pair with its records.
Default-activity power is an estimate and is not used for the answer.

## Scripts that run several cells

`asp replay run --cell` takes one cell per call and re-runs the baseline each time, so
`scripts/replay_all.py` calls the package's entry point with the whole list.
`scripts/route_all.py` takes the same sources the replay harness builds to the routed
tiers through the package's own entry points. `scripts/replay_capped.py` narrows the
replay harness's tool pools to one Vivado and one OpenROAD job at a time.

## This snapshot

The study was re-run from its sources on the public release of the framework, in this
repository, so every record names a commit of it. What changed on the way:

- `study.toml` uses `max_module_statements` (the old `max_module_lines` key is no longer
  read). `asp lint` reports no violation under today's rules; both modules write their
  `Interfaces:` header line as prose, a deprecation note.
- **Captures** were re-taken with the public injector (`scripts/capture.sh`): 32 tokens and
  64 weight rows per layer (the development captures held 128 tokens and 256 rows, about
  11 MB per layer). The tokens differ from the development captures' (the sampling draws
  a different set for a different count), so real-operand metrics are re-measured, not
  reproduced. The injector writes the spec file's absolute path into each manifest; the
  script makes it relative to the study root.
- `scripts/replay_eval.py` is new (the linear-law workaround above); `scripts/rescore.sh`
  calls it.
- Not included: the development's bf16-era evaluation scripts, a one-off import script that
  worked around a role mislabelling of the development framework, a one-off re-run script
  and a wrapper that waived a since-fixed drift check. Their records are not in this
  repository.
- **The harness baseline is declared**: `study.toml [harness] baseline = "mul_exact"`, as
  `asp new --harness replay` writes it. The development study left it `none` (the replay
  harness ran `mul_exact` as its baseline either way); declaring it changed which records
  read it, so the replay-harness records made before it were re-run.
- **`asp equiv` does not apply to these modules** as the framework stands: it calls the
  golden function with the input ports only (these golden functions also take K and C)
  and passes the unsigned-declared ports as unsigned values, while the twins expect
  signed operands. The benches already check every one of the 65,536 operand pairs, which
  is the same exhaustive comparison.
- **Mutation** (`asp mutate --max 0`, reviewed modules at the default point K = 4,
  CORR = 1): 68 killed, 2 survived, 15 invalid; score 0.971. The two survivors
  (`(1 << K) - 1` to `(1 << K) - 2` in `LOW_MASK`, one per module) move column 0 from the
  OR part to the exact sum. Column 0 holds a single partial-product bit, so OR and sum are
  the same there: the mutants are equivalent, which the benches cannot tell apart.
- **No negative control is declared** in this study.
- **What the re-run reproduced.** Uniform exhaustive metrics, every perplexity (to the
  last digit), every FPGA LUT count and synthesis slack (including the five synthesis
  misses), the ASAP7 cell and datapath areas and the datapath ratios came out as during
  development. What differs, and why:
  - real-operand error metrics (`scripts/real_error.py`) and the datapath's gate-level
    power: the new captures hold other tokens (above), so these are re-measured, not
    reproduced; gate-level power reads 1.153 / 0.947 / 0.946 mW (exact / K = 6 / K = 8)
    against 1.143 / 0.935 / 0.936 mW during development, the ratio x0.82 unchanged.
  - not re-run, kept as prose: the routed ASAP7 cost of the 16-lane core (about 50
    minutes of OpenROAD per core; every K within 1.4 % of exact during development), and
    the FPGA costs of the Baugh-Wooley cells and `mul_trunc6` (the Baugh-Wooley rows cost
    68 to 74 LUT at K = 0 to 6 in synthesis during development, and 49 only at K = 8,
    where the cell is broken).
- **The published records file is an export.** `results/records.jsonl` is the output of
  `asp results export` over the full file this snapshot was built with: the active records
  as stored, with host paths scrubbed. Left out: the runs retracted while the snapshot was
  built (163 baseline records made before the harness baseline was declared, two records
  made while a script was being edited) and their retraction records.
