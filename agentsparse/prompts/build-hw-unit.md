# Task: build a hardware unit as a study

**Goal:** implement [UNIT — one sentence of behavior] as a study repository created with
`asp new`, taken from brief to the evidence the brief asks for: golden model, hardware a
person can explain, bit-exact simulation, cost at the target clock, throughput.

## Read first
- The study's `AGENTS.md`; `docs/contracts/` (`study.md`, `hardware-style.md`,
  `results.md`, `brief.md` at least); run `asp check` and note which steps this host can
  run. The skills: `asp skill list`, `asp skill show <name>` (`new-module` for every
  module).
- The template's worked example for your flavor (`asp new` copies it): rtl
  `hw/rtl/{abs_mag,keep_filter,kept_counter,sparsify_unit}.sv` with one testbench per
  module; hls `hw/hls/sparsify_stages.h` with the C testbench `tb/hls/`. Copy their shape.

## Loop (strictly in this order)
1. **Create:** `asp new [study] --flavor rtl|hls [--harness NAME]`. The study holds only
   what is unique to it; never copy a driver, parser, header or Tcl from the package.
2. **Contract (human gate).** Fill `brief.md` from the request, write `contract.md`
   (interface, data formats, parameters, invented assumptions marked provisional, module
   plan with one golden function per module, evidence plan). Stop for approval.
3. **Golden model first.** `model/<unit>.py`, one function per planned module, each with
   tests in `model/test_<unit>.py` (edge cases: extremes, empty input, boundaries, ties).
   `asp regress --through golden` must pass before any hardware exists.
4. **Parameters.** All of them in `model/config.py` `PARAMS`; widths that follow from
   others in `derive()`. `asp regress --regen` writes the header; commit it.
5. **Hardware, one module at a time.** Each module: header tags (`Module`, `Function`,
   `Golden`, `Latency`, `Interfaces`, `Parameters`), clocked blocks that load named
   values under named conditions (`_q` registers, `_d` where a next state exists;
   contract S3, S4), under the size ceiling, one job per module (a module
   with several becomes named sub-units: lint S16, `asp skill show new-module`); its testbench
   `tb/<module>/test_<module>.py` takes every expected value from the golden function;
   its walkthrough section in `walkthrough.md`. Use `agentsparse.flow.tb.Bench` for
   clock, reset and ready/valid streams, and `report()` for throughput in the top's
   testbench. For hls: one function per stage in the portable core, pragmas only in the
   top, tuning in `directives.tcl` by loop label, vectors from `model/gen_vectors.py`.
6. **Regression.** `asp regress` green is the definition of working: mirror, golden,
   lint, simulation, synthesis at `[target] clk_mhz`. A negative WNS, an II above target
   or a missed burst is a finding to act on, not a number to report.
7. **Scaling.** `asp sweep --grid NAME=v1,v2 ... -j 2 --through synth_fpga` answers "how
   does cost scale"; quote the table it prints (built from records).
8. **Before anything on the card:** one `asp synth --impl` (post-route) or `--fmax` of the
   chosen point. Out-of-context numbers are optimistic; say so when quoting them. Card runs
   need an explicit human go-ahead.

## Deliverables
- The study repository with `asp regress` green and `results/records.jsonl` committed.
- `walkthrough.md` with one section per module; `decisions.md` with every decision and
  negative result, dated, with record ids.

## Trip-wires
- A testbench failing for more than three consecutive hardware edits with no new
  hypothesis: write the failing case into the golden-model tests first, then debug
  against it.
- The golden model needs changing after hardware exists: change model and tests first,
  rerun everything (the model defines correct; the hardware follows).
- A module grows past the size ceiling, or lint reports S16 for it: split it into named
  sub-units, each with its own golden function and test; never compact it to fit.
- Anything on the card: explicit human go-ahead (the study's `AGENTS.md`, *Human gates*).
