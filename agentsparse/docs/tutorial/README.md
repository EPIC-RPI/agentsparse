# Tutorial: from an idea to a dossier, on a saturating adder

A deliberately tiny unit, taken through every phase of a study: brief, contract and its
approval, golden model, module, simulation, synthesis against a baseline, verdict and
dossier. Steps 1-6 and the no-licence branch (section 7) were re-run on 2026-11-28 with
`docs/tutorial/run.sh --no-licence` (Verilator 5.050, cocotb 2.1.0, yosys, no vendor tool)
and their output is pasted as printed; only absolute paths are shortened to `.../`. The
Vivado sections (8 on) are pasted from a run on 2026-11-20 and were not re-run since: the
tool has gained a `prove` step since then, so the same commands now also print
`prove SKIPPED no property files` and end `REGRESS PASSED WITH GAPS` (exit 3), as in
section 7. Record ids and commit hashes differ on every run.

The source fragments the steps write are in [`sat-add/`](sat-add/). Note that `sat-add/` is a
source-fragment folder rather than a ready-made study repository (it has no `study.toml`):
run `asp new sat-add --flavor rtl` in a scratch directory first and run all `asp` commands
inside that created repository, not inside `docs/tutorial/sat-add/`. `run.sh` replays the
whole tutorial into a fresh directory and writes the transcript these outputs come from:
`docs/tutorial/run.sh /tmp/tut` (the two synthesis regressions took 90 s and 98 s here, on a
loaded host), or `docs/tutorial/run.sh /tmp/tut --no-licence` for the branch without Vivado
(about a minute).

The words the outputs use (brief fields, links, tiers, records) are defined in the
[*Glossary* in `../getting-started.md`](../getting-started.md#5-glossary); every command
by phase is in [`../commands.md`](../commands.md).

The idea, as a researcher might say it: *"An adder for two signed 8-bit activations that
clamps to the int8 range instead of wrapping around. How much does the clamp cost?"*

## 1. Create the study and ask what to do

```
$ asp new sat-add --flavor rtl
created .../sat-add (rtl, top sparsify_unit) from .../agentsparse-hw-template @ d132fc0
next: cd .../sat-add && asp next

$ cd sat-add && asp next
study sat-add (rtl, harness none), commit c754f4a
  brief      0/6 fields written; no stop tier in Limits
  contract   0/8 sections; draft: not approved, no hardware yet
  hardware   4 module(s), lint clean; worked example still present
  evidence   0 record(s); base point: none
             0 failed run(s), 0 stale, 0 whose commit cannot be checked, 0 without a baseline pair

NEXT  [brief] Fill brief.md with the researcher: unit, landing spot, workload, baseline, questions, limits
      why: Everything after the brief is built from it. Unit, Questions and Limits must say something; Landing spot, Workload and Baseline may say 'unknown' but must not be left as the template's guidance.
      $ asp next   (again, once brief.md is written)
      skill: asp skill show study-brief
      gate: needs the researcher
      (blocking: later phases wait for this)
```

The study is a git repository with the template's worked example (a threshold
sparsifier, four modules) in place. `asp next` reads the study and stops at the first
phase that is not done; a *blocking* step hides everything after it.

## 2. The brief

[`sat-add/brief.md`](sat-add/brief.md) keeps the researcher's words under **Unit**, says
`unknown` for the landing spot (allowed), names the baseline (the same adder without the
clamp), asks two questions that a record can answer, and names the stop tier in backticks:

```markdown
## Questions
1. LUTs and WNS at 300 MHz, against the wrap-around adder.
2. Cycles per element in simulation.

## Limits
Stop at `synth_fpga`. No bitstream, no card, no GPU. Visibility: open.
```

```
$ git add brief.md && git commit -m Brief
$ asp next
study sat-add (rtl, harness none), commit e0b4849
  brief      5/6 fields written (landing spot: unknown); stop tier synth_fpga (read from '`synth_fpga`')
  contract   0/8 sections; draft: not approved, no hardware yet
  hardware   4 module(s), lint clean; worked example still present
  evidence   0 record(s); base point: none
             0 failed run(s), 0 stale, 0 whose commit cannot be checked, 0 without a baseline pair
  Q1         no plan entry yet; no evidence; no written answer
  Q2         no plan entry yet; no evidence; no written answer

NEXT  [contract] Write contract.md (Status: draft)
      why: sections not written: restatement, interface, data formats, parameters, assumptions invented, correctness definition, module plan, evidence plan; evidence plan has no entry for Q1, Q2
      skill: asp skill show study-contract
      (blocking: later phases wait for this)
```

Check the `stop tier` line: it says what `asp next` understood from Limits. Before the
contract exists a question has no link; the evidence plan's `Q<n>:` entry gives it one.

## 3. The contract, and the gate

[`sat-add/contract.md`](sat-add/contract.md) has the eight sections. The one that matters
most is the restatement's worked example, small enough to check by hand:

| a | b | a + b (9 bits) | SATURATE = 1 | SATURATE = 0 |
|---|---|---|---|---|
| 100 | 27 | 127 | 127 | 127 |
| 100 | 28 | 128 | 127 | -128 |
| -100 | -29 | -129 | -128 | 127 |
| -128 | -128 | -256 | -128 | 0 |
| 5 | -7 | -2 | -2 | -2 |

The module plan is one line, `` - `sat_add`: ...; golden `model/sat_add.py::sat_add` ``,
and the evidence plan has one entry per question in the form the tools parse:

```
- Q1: cost at `synth_fpga`, metrics `lut`, `ff`, `wns_ns`; baseline: the same unit
  wrapping (`[baseline]` in study.toml), recorded beside it; expected: ...
- Q2: function at `sim_rtl`, metrics `bit_exact`, `cycles_per_elem`; expected: ...
```

**Name the baseline in words in the evidence plan.** A `NAME = value` in an entry is
read as the point the question is answered at. The entry's `baseline: ...` clause (up to
the next `;`, `)`, sentence end or `expected:`) is skipped, so `baseline: SATURATE = 0`
there is harmless, but the same `SATURATE = 0` anywhere else in the entry would make the
question's point the baseline's and the candidate's records would not answer it
(`asp next` flags it: *names the baseline point*). The baseline's parameters go in
`study.toml` `[baseline]` (step 4).

```
$ git add contract.md && git commit -m "Contract draft"
$ asp next
study sat-add (rtl, harness none), commit 9b9eb73
  brief      5/6 fields written (landing spot: unknown); stop tier synth_fpga (read from '`synth_fpga`')
  contract   8/8 sections; draft: not approved, no hardware yet
  hardware   4 module(s), lint clean; module plan 0/1 present; worked example still present
  evidence   0 record(s); base point: none
             0 failed run(s), 0 stale, 0 whose commit cannot be checked, 0 without a baseline pair
  Q1         planned cost at synth_fpga; no evidence; no written answer
  Q2         planned function at sim_rtl; no evidence; no written answer

NEXT  [gate] Ask the researcher to approve contract.md
      why: Interactive authorization mode (the default; `site.json` `authorization` / `$ASP_AUTH_MODE`): no hardware before human approval. Show them the restatement's worked example and the invented assumptions; they set 'Status: **approved** (date, by whom)'. (`approved-by-agent` does not pass this gate in interactive mode; a site that delegates approval to the agent sets `"authorization": "autonomous"` in site.json, or `ASP_AUTH_MODE=autonomous`.)
      gate: needs the researcher
      (blocking: later phases wait for this)
```

The researcher reads the table, agrees, and changes the status line to
`Status: **approved** (2026-11-20, by the researcher)`.

```
$ git commit -am "Contract approved"
$ asp next
study sat-add (rtl, harness none), commit a919e29
  brief      5/6 fields written (landing spot: unknown); stop tier synth_fpga (read from '`synth_fpga`')
  contract   8/8 sections; approved by the researcher
  hardware   4 module(s), lint clean; module plan 0/1 present; worked example still present
  evidence   0 record(s); base point: none
             0 failed run(s), 0 stale, 0 whose commit cannot be checked, 0 without a baseline pair
  Q1         planned cost at synth_fpga; no evidence; no written answer
  Q2         planned function at sim_rtl; no evidence; no written answer

NEXT  [golden] Replace the template's worked example
      why: Still present: model/sparsify.py, model/test_sparsify.py, hw/rtl/sparsify_unit.sv, hw/rtl/abs_mag.sv, hw/rtl/keep_filter.sv, hw/rtl/kept_counter.sv, hw/fv/sparsify_unit_props.sv, hw/fv/keep_filter_props.sv, hw/fv/kept_counter_props.sv. While it is there, lint and the regression test the example, not your unit. Write your golden model first, then each module; remove the example's files, its testbenches and its walkthrough sections, and set [study] top to your unit.
      $ git rm -r model/sparsify.py model/test_sparsify.py hw/rtl/sparsify_unit.sv hw/rtl/abs_mag.sv hw/rtl/keep_filter.sv hw/rtl/kept_counter.sv hw/fv/sparsify_unit_props.sv hw/fv/keep_filter_props.sv hw/fv/kept_counter_props.sv tb/sparsify_unit tb/abs_mag tb/keep_filter tb/kept_counter
      skill: asp skill show new-module
2.    [modules] Write module sat_add (golden function first)
      why: The contract's module plan names sat_add but no hardware file defines it. Order: golden function and its test, header, testbench, lint.
      $ asp regress --through golden
      $ asp lint
      skill: asp skill show new-module
```

## 4. Golden model first

[`model/config.py`](sat-add/model/config.py) defines `DATA_W = 8`, `SATURATE = 1`,
`SUM_W` (derived: `DATA_W + 1`) and `TB_N = 256`; it is the only place a parameter lives.
[`model/sat_add.py`](sat-add/model/sat_add.py) has one function, `sat_add(a, b,
saturate)`, and [`model/test_sat_add.py`](sat-add/model/test_sat_add.py) starts with the
contract's table, copied by hand, then the corners at any width. The worked example goes,
with its testbench directories, by the command `asp next` printed in step 3:

```
$ git rm -r model/sparsify.py model/test_sparsify.py hw/rtl/sparsify_unit.sv \
    hw/rtl/abs_mag.sv hw/rtl/keep_filter.sv hw/rtl/kept_counter.sv \
    hw/fv tb/sparsify_unit tb/abs_mag tb/keep_filter tb/kept_counter
```

(`hw/fv` holds the worked example's formal properties; with it gone, the `prove` step of
the regressions below has no property file and is skipped.)

Its walkthrough sections go too (this tutorial replaces `walkthrough.md` in step 5).

Then three edits in `study.toml`: `[study] top = "sat_add"`; `[target] asic = "none"`
(ASAP7 is beyond the brief's stop tier, and `asp next` asks for it to be said there); and
the baseline the brief and contract named, declared once, as a point of the same unit:

```toml
[baseline]                     # the baseline is this unit wrapping instead of clamping
params  = {SATURATE = 0}
variant = "wrap"
```

Declaring it now, with the unit, means every later step can run it beside the candidate.

```
$ asp regress --regen --through golden --no-record
── study sat-add (rtl), point default, through golden
── [1/2] mirror     ok      4 parameters; header hw/rtl/gen/params.svh
── [2/2] golden     ok      4 passed, 0 failed
REGRESS PASSED (0.3 s, 0 records)
```

`--regen` rewrote `hw/rtl/gen/params.svh` from `config.py`; `--no-record` because the
tree is not committed yet (a record made on a modified tree is marked dirty; a recording
run on one prints a `WARNING` naming the changed files at its start and end, and a file
modified when the run began marks its records dirty even if it is committed before they
are written).

## 5. The module, its testbench and walkthrough

[`hw/rtl/sat_add.sv`](sat-add/hw/rtl/sat_add.sv) is one registered ready/valid stage:
the header names its golden function, latency and interfaces; next state is computed in
`always_comb` as `valid_d` / `data_d`; the `always_ff` block only copies `_d` to `_q`
under a synchronous reset:

```systemverilog
  always_comb begin
    sum = `SUM_W'(in_a) + `SUM_W'(in_b);
    if (`SATURATE != 0 && sum > MaxVal) result = MaxVal[`DATA_W-1:0];
    else if (`SATURATE != 0 && sum < MinVal) result = MinVal[`DATA_W-1:0];
    else result = sum[`DATA_W-1:0];  // in range, or wrap-around when SATURATE = 0
    // The output register can take an element when it is empty or being drained.
    in_ready = !valid_q || out_ready;
    ...
```

[`tb/sat_add/test_sat_add.py`](sat-add/tb/sat_add/test_sat_add.py) takes every expected
value from `sat_add()` and every size from `config.PARAMS`; it drives the corners, seeded
random pairs under input gaps and output stalls, a reset in mid-stream
(`Bench.reset_mid_activity`), and a full-rate stream that calls `report(cycles=...,
elems=N, ...)` so the regression records cycles per element.
[`walkthrough.md`](sat-add/walkthrough.md) explains the module in three paragraphs.

```
$ git add -A && git commit -m "sat_add: golden model, RTL, testbench, walkthrough, baseline; worked example removed"
$ asp lint
lint: 1 modules checked, 1 golden functions found, 1 walkthrough sections found, 0 waivers in force; 0 violations, 0 waived
$ asp doc --check
asp doc --check: 1 modules, 0 problem(s); nothing written (run without --check to write design.html)

$ asp next
...
NEXT  [function] Get function evidence at model (golden model or analytical estimate)
      why: golden-model tests at the base point. Cheapest first: the step below it on the ladder must already pass.
      $ asp regress --through golden
      skill: asp skill show evidence-ladder
2.    [function] Get function evidence at sim_rtl (RTL simulation)
      why: bit-exact simulation at the base point. Cheapest first: the step below it on the ladder must already pass.
      $ asp regress --through sim_rtl
      skill: asp skill show evidence-ladder
3.    [cost] Get cost evidence at synth_fpga (Vivado synthesis, out of context)
      why: FPGA cost and timing at [target] clk_mhz. Cheapest first: the step below it on the ladder must already pass.
      $ asp regress --through synth_fpga
      skill: asp skill show evidence-ladder
      ...
```

(The state block, which repeats, is cut here as `...`; the full output is in the
transcript.) A first draft of this module had one line in a layout verible's formatter
did not accept; lint reported `S11 not in verible-verilog-format style (run <formatter>
--inplace hw/rtl/sat_add.sv)`, with the formatter's path from the site config, and running
that command fixed it.

## 6. Simulation

```
$ asp regress --through sim_rtl
── study sat-add (rtl), point default, through sim_rtl
── [1/4] mirror     ok      4 parameters; header hw/rtl/gen/params.svh
── [2/4] golden     ok      4 passed, 0 failed
── [3/4] lint       ok      lint: 1 modules checked, 1 golden functions found, 1 walkthrough sections found, 0 waivers in force; 0 violations, 0 waived
── [4/4] sim_rtl    ok      sat_add 4/4, 1.0 cyc/elem
REGRESS PASSED (15.5 s, 2 records)
$ git add -A && git commit -m "Records: sim_rtl"
```

Two records now exist: the golden tests (`model`) and the simulation (`sim_rtl`, bit-exact,
cycles per element). Commit `results/records.jsonl` with the code that produced it.

## 7. No Vivado licence: the estimate branch

Everything so far needs no vendor tool, and neither does this: yosys's FPGA estimate
(`est_fpga`) for the candidate and the baseline, then the dossier. Section 8 is the same
step with Vivado.

```
$ asp regress --through est_fpga
── study sat-add (rtl), point default, through est_fpga
── [1/6] mirror     ok      4 parameters; header hw/rtl/gen/params.svh
── [2/6] golden     ok      4 passed, 0 failed
── [3/6] lint       ok      lint: 1 modules checked, 1 golden functions found, 1 walkthrough sections found, 0 waivers in force; 0 violations, 0 waived
── [4/6] sim_rtl    ok      sat_add 4/4, 1.0 cyc/elem
── [5/6] prove      SKIPPED no property files (hw/fv/<module>_props.sv)
── [6/6] synth_fpga ok      yosys estimate LUT 19 FF 9 DSP 0 (record 86682d); Vivado not run (--through est_fpga)
REGRESS PASSED WITH GAPS (3.6 s, 3 records): prove SKIPPED
$ git add -A && git commit -m "Records: candidate through est_fpga"

$ asp regress --role baseline --through est_fpga
── study sat-add (rtl), point SATURATE-0, through est_fpga
── [1/6] mirror     ok      4 parameters; header build/SATURATE-0/gen/params.svh; overrides {'SATURATE': 0}
── [2/6] golden     ok      4 passed, 0 failed
── [3/6] lint       ok      lint: 1 modules checked, 1 golden functions found, 1 walkthrough sections found, 0 waivers in force; 0 violations, 0 waived
── [4/6] sim_rtl    ok      sat_add 4/4, 1.0 cyc/elem
── [5/6] prove      SKIPPED no property files (hw/fv/<module>_props.sv)
── [6/6] synth_fpga ok      yosys estimate LUT 11 FF 9 DSP 0 (record 6a56b6); Vivado not run (--through est_fpga)
REGRESS PASSED WITH GAPS (17.1 s, 3 records): prove SKIPPED
$ git add -A && git commit -m "Records: baseline through est_fpga"
```

`REGRESS PASSED WITH GAPS` with exit 3 is not a failure: every step that ran passed, and
the gap is the `prove` step, skipped because this unit has no property file
(`hw/fv/sat_add_props.sv`, [`../verification.md`](../verification.md)). A script that
stops on any non-zero exit must accept 3 here, as `run.sh` does.

```
$ asp results table --tier est_fpga --columns id,role,variant,lut,ff
| id | role | variant | lut | ff |
|---|---|---|---|---|
| 20261128T230147-86682d | candidate |  | 19 | 9 |
| 20261128T230205-6a56b6 | baseline | wrap | 11 | 9 |

$ asp results vs-baseline --metric lut --tier est_fpga
| unit | variant | tier | params | workload | candidate | baseline | ratio | baseline_unit | baseline_variant | baseline_id | baseline_n | baseline_rule |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sat_add |  | est_fpga | DATA_W=8 SATURATE=1 SUM_W=9 TB_N=256 clk_mhz=300 |  | 19 | 11 | 1.72727 | sat_add | wrap | 20261128T230205-6a56b6 | 1 | only |

$ asp dossier
wrote .../sat-add/dossier.md
wrote .../sat-add/audit.md
```

`audit.md` is generated beside `dossier.md` and git-ignored in a study (the template's
`.gitignore`), so the `audit.md` links in the output pasted on this page lead to your own
study's file, not to a page of this repository.

The dossier's question table and *What was not shown* say exactly how far this got:

```markdown
## Questions

|  | Question | Status | From the records | Author's statement |
|---|---|---|---|---|
| Q1 | LUTs and WNS at 300 MHz, against the wrap-around adder. | partly: only `est_fpga` (estimated) (plan `synth_fpga`) | LUT 19 against 11 for the baseline; FF 9 against 9 for the baseline (`est_fpga`) [→](audit.md#q1) |  |
| Q2 | Cycles per element in simulation. | answered at `sim_rtl` as planned | bit exact yes at 1 of 1 point(s); Cycles / elem 1 against 1 for the baseline (`sim_rtl`) [→](audit.md#q2) |  |

<a id="not-shown"></a>
## What was not shown

- Answered only below the planned tier: Q1 (`est_fpga`, plan `synth_fpga`).
- No records at all for: accuracy, behaviour, projection.
- Estimated, not measured: LUT ↓.
- 2 contract assumption(s) still marked provisional ([audit](audit.md#assumptions)).
- Everything not done (5 item(s)): [audit, section 9](audit.md#not-done).
```

Q1 is *partly* answered: the evidence is an estimate (every estimated number is marked),
one tier below the plan's `synth_fpga`, and the plan's `wns_ns` has no record (the
estimate has no timing), which `asp next` lists as its second item:

```
$ asp next
...
NEXT  [cost] Get cost evidence at synth_fpga (Vivado synthesis, out of context)
      why: FPGA cost and timing at [target] clk_mhz. Cheapest first: the step below it on the ladder must already pass.
      $ asp regress --through synth_fpga
      skill: asp skill show evidence-ladder
2.    [cost] Q1's wns_ns: no record yet, its planned synth_fpga has not run
      why: The plan places Q1 at synth_fpga, and no passing record of the study is there yet (a run that SKIPPED it because its tool is absent has not run it), so the names may well come from that tier: the contract needs no change for this. Run the tier where its tool is available. If the names are still missing once it has run, the plan names a metric no tool emits.
      skill: asp skill show evidence-ladder
      ...
```

With Vivado, section 8 produces the planned tier.

## 8. Synthesis, candidate and baseline (Vivado)

The baseline was declared in step 4 (`[baseline] params = {SATURATE = 0}`). The pastes of
sections 8 to 11 are from the 2026-11-20 run, before the `prove` step existed: today each
regression below also prints `[5/6] prove SKIPPED no property files` and ends
`REGRESS PASSED WITH GAPS` (exit 3), as in section 7, and `asp next`'s state block reads
`0 failed run(s), 0 stale, 0 whose commit cannot be checked, 0 without a baseline pair`.

```
$ asp regress --through synth_fpga
── study sat-add (rtl), point default, through synth_fpga
── [1/5] mirror     ok      4 parameters; header hw/rtl/gen/params.svh
── [2/5] golden     ok      4 passed, 0 failed
── [3/5] lint       ok      lint: 1 modules checked, 1 golden functions found, 1 walkthrough sections found, 0 waivers in force; 0 violations, 0 waived
── [4/5] sim_rtl    ok      sat_add 4/4, 1.0 cyc/elem
── [5/5] synth_fpga ok      yosys estimate LUT 19 FF 9 DSP 0; vivado synth: LUT 15 FF 9 DSP 0 BRAM 0 URAM 0  WNS 2.837 ns @ 300.0 MHz -> TIMING MET
REGRESS PASSED (90.3 s, 4 records)
$ git add -A && git commit -m "Records: candidate through synth_fpga"

$ asp next
study sat-add (rtl, harness none), commit ee52e03
  brief      5/6 fields written (landing spot: unknown); stop tier synth_fpga (read from '`synth_fpga`')
  contract   8/8 sections; approved by the researcher
  hardware   1 module(s), lint clean; module plan 1/1 present
  evidence   6 record(s); base point: function model, sim_rtl; cost est_fpga, synth_fpga
             0 failed, 0 stale, 2 without a baseline pair
  Q1         planned cost at synth_fpga; evidence est_fpga, synth_fpga; no written answer
  Q2         planned function at sim_rtl; evidence model, sim_rtl; no written answer

NEXT  [baseline] Pair 2 candidate record(s) with a baseline
      why: Candidates 334709, 0dcd66 have no baseline record at the same params and tier, so vs-baseline cannot pair them.
      $ asp regress --role baseline --through synth_fpga   (base point)
      $ asp sweep --grid NAME=V1,V2 ...   (a sweep runs the declared baseline beside each point)
      skill: asp skill show evidence-ladder
...

$ asp regress --role baseline --through synth_fpga
── study sat-add (rtl), point SATURATE-0, through synth_fpga
── [1/5] mirror     ok      4 parameters; header build/SATURATE-0/gen/params.svh; overrides {'SATURATE': 0}
── [2/5] golden     ok      4 passed, 0 failed
── [3/5] lint       ok      lint: 1 modules checked, 1 golden functions found, 1 walkthrough sections found, 0 waivers in force; 0 violations, 0 waived
── [4/5] sim_rtl    ok      sat_add 4/4, 1.0 cyc/elem
── [5/5] synth_fpga ok      yosys estimate LUT 11 FF 9 DSP 0; vivado synth: LUT 12 FF 9 DSP 0 BRAM 0 URAM 0  WNS 2.837 ns @ 300.0 MHz -> TIMING MET
REGRESS PASSED (98.0 s, 4 records)
$ git add -A && git commit -m "Records: baseline through synth_fpga"
```

The baseline ran at `SATURATE = 0` (in its own build directory, the committed header
untouched) and was recorded with the candidate's parameters and `role: baseline`, so the
two pair. The yosys line is an open-tool estimate (`est_fpga`, always `estimated`); the
Vivado numbers are the `synth_fpga` records.

## 9. Read the records, not the log

```
$ asp results table --tier synth_fpga --columns id,role,variant,lut,ff,wns_ns
| id | role | variant | lut | ff | wns_ns |
|---|---|---|---|---|---|
| 20261120T163322-0dcd66 | candidate |  | 15 | 9 | 2.837 |
| 20261120T163501-ede523 | baseline | wrap | 12 | 9 | 2.837 |

$ asp results vs-baseline --metric lut --tier synth_fpga
| unit | variant | tier | params | workload | candidate | baseline | ratio | baseline_unit |
|---|---|---|---|---|---|---|---|---|
| sat_add |  | synth_fpga | DATA_W=8 SATURATE=1 SUM_W=9 TB_N=256 |  | 15 | 12 | 1.25 | sat_add |

$ asp results table --tier sim_rtl --columns id,role,variant,bit_exact,cycles_per_elem,latency_cycles
| id | role | variant | bit_exact | cycles_per_elem | latency_cycles |
|---|---|---|---|---|---|
| 20261120T163151-550759 | candidate |  | true | 1 | 1 |
| 20261120T163155-affc2a | candidate |  | true | 1 | 1 |
| 20261120T163345-a40013 | baseline | wrap | true | 1 | 1 |
```

(The candidate's simulation appears twice: `asp regress --through synth_fpga` re-ran it.
The later one is the latest of its point.)

## 10. The verdict, written by the author, citing records

`verdict.md`, one `## Answer: Q<n>` section per question; every number is a record's and
carries its id:

```markdown
## Answer: Q1
Out-of-context Vivado synthesis at 300 MHz (`synth_fpga`): the saturating adder takes
15 LUT and 9 FF with WNS 2.837 ns (`0dcd66`); the wrap-around baseline at the same
point takes 12 LUT and 9 FF with WNS 2.837 ns (`ede523`). Not placed and routed (stop
tier `synth_fpga`).

## Answer: Q2
Bit-exact against the golden model in RTL simulation (`sim_rtl`), including gaps, stalls
and a reset mid-stream, at 1.0 cycles per element and 1 cycle of latency (`affc2a`);
the baseline runs at the same rate (`a40013`).
```

## 11. The dossier and audit

```
$ git add verdict.md && git commit -m "Verdict: answers to Q1 and Q2"
$ asp dossier
wrote .../sat-add/dossier.md
wrote .../sat-add/audit.md
```

`asp dossier` writes two files ([`../reading-a-dossier.md`](../reading-a-dossier.md)): a
one-page **feasibility brief** (`dossier.md`) and a full **evidence audit** (`audit.md`).
In `dossier.md`, the trade-off table, question table (putting the generated answer from the
records beside the author's), and *What was not shown* summary read:

```markdown
## Trade-off

*Rows: the baseline and the study's unit (one design point). Each cell is one number, then the candidate against the baseline (× is candidate ÷ baseline, % the change); the tier is under each heading; ↓ or ↑ says which way is better.*

| Design point | LUT ↓ · `synth_fpga` |
|---|---|
| Baseline: wrap | 12 |
| sat_add | 15 (×1.25) |

*Same at every point: FF 9 (`synth_fpga`); BRAM 0 (`synth_fpga`); DSP 0 (`synth_fpga`); WNS +2.837 ns (`synth_fpga`); Cycles / elem 1 (`sim_rtl`).*

*Not in this table: columns Latency (cycles) ([audit](audit.md#verdict)).*

<details><summary>Records behind each cell (value ÷ its baseline)</summary>

- LUT ↓ (`synth_fpga`): baseline wrap `ede523`; sat_add `0dcd66` ÷ `ede523`

</details>

## Questions

|  | Question | Status | From the records | Author's statement |
|---|---|---|---|---|
| Q1 | LUTs and WNS at 300 MHz, against the wrap-around adder. | answered at `synth_fpga` as planned | LUT 15 against 12 for the baseline; FF 9 against 9 for the baseline (`synth_fpga`) [→](audit.md#q1) | Out-of-context Vivado synthesis at 300 MHz (`synth_fpga`): the saturating adder takes 15 LUT and 9 FF with WNS 2.837 ns (`0dcd66`); the wrap-around baseline at the same point takes 12 LUT and 9 FF … |
| Q2 | Cycles per element in simulation. | answered at `sim_rtl` as planned | bit exact yes at 1 of 1 point(s); Cycles / elem 1 against 1 for the baseline (`sim_rtl`) [→](audit.md#q2) | Bit-exact against the golden model in RTL simulation (`sim_rtl`), including gaps, stalls and a reset mid-stream, at 1.0 cycles per element and 1 cycle of latency (`affc2a`); the baseline runs at the … |

## What was not shown

- No records at all for: accuracy, behaviour, projection.
- 2 contract assumption(s) still marked provisional ([audit](audit.md#assumptions)).
- Everything not done (4 item(s)): [audit, section 9](audit.md#not-done).
```

And in `audit.md`, section 9 (*What was not done*) lists every unmeasured link explicitly:

```markdown
## 9. What was not done

- Function: accuracy of the design actually built: no evidence yet (produced by the injector's fixed-point evaluation with the study's `spec.json` (bridge contract)).
- Behaviour against the baseline: no evidence yet (produced by the harness: simulation or `asp deploy run`, with the baseline run at every point).
- Projection to the landing spot: no evidence yet (produced by `asp project <model>`, with `asp project list` naming the models).
- No harness is chosen (study.toml `[harness] name = "none"`): behaviour against a baseline needs the unit in a harness.
```

Commit both generated reports (`dossier.md` and `audit.md`):

```
$ git add dossier.md audit.md && git commit -m Dossier
$ asp next
study sat-add (rtl, harness none), commit a26f035
  brief      5/6 fields written (landing spot: unknown); stop tier synth_fpga (read from '`synth_fpga`')
  contract   8/8 sections; approved by the researcher
  hardware   1 module(s), lint clean; module plan 1/1 present
  evidence   10 record(s); base point: function model, sim_rtl; cost est_fpga, synth_fpga
             0 failed, 0 stale, 0 without a baseline pair
  Q1         planned cost at synth_fpga; evidence est_fpga, synth_fpga; answered
  Q2         planned function at sim_rtl; evidence model, sim_rtl; answered

NEXT  [dossier] Write a guided tour of the design (tour.toml)
      why: Optional, once hardware and records are stable: 4 to 8 steps through the decisive mechanisms, in causal order, each claim checked by asp doc --check (docs/hwdoc.md, 'Guided tour'). design.html opens on it and the dossier links it. Editing it stales no record.
      $ asp doc --check
      $ asp doc
2.    [review] Review the study sceptically, then hand it over
      why: Trace every claim in verdict.md to a record, check baseline pairing, stale records and doc references. Then the last human gate: the researcher reviews the dossier.
      $ asp dossier
      skill: asp skill show study-review
      gate: needs the researcher
```

What is left is an optional guided tour (`tour.toml`), the sceptical review
(`asp skill show study-review`), and the last human gate: the researcher reads
`dossier.md` and `audit.md`.

## Where to go next

This loop (brief, contract, golden model, module, records, verdict, dossier) is the same
for a real study; what changes is what sits around the unit and how far up the tiers it
goes.

- **A harness.** A unit on a memory read path, a stream stage, an operator called from a
  model, a unit inside the memory controller or an arithmetic cell gets its landing spot
  stand-in and baseline from a harness: `asp harness init --harness NAME` before writing
  RTL, then `asp harness sim` (replay: `asp replay run`) for behaviour records beside the
  harness baseline. Which one: [`../harnesses.md`](../harnesses.md).
- **A sweep.** `asp sweep --grid DATA_W=8,12,16 -j 2 --through synth_fpga` runs every point
  and, with `[baseline]` declared, the baseline beside each.
- **Higher tiers.** `asp synth --impl` (place and route), `asp asic` (ASAP7; power from
  simulated activity with `--activity gate`), and the card behind its gate
  (`asp deploy build`, `asp deploy run`).
- **Checks of the testbench.** `asp mutate` (would it notice a wrong RTL?), `asp equiv
  <module>` (every input of a small combinational module), `asp gls` (the netlist against
  the RTL).
- **Understanding the hardware.** `asp doc --waves` writes `design.html`: block diagrams
  derived from the elaborated design, each module's header, source, golden function,
  testbench and records, and waveforms of its testbench. `asp doc --check` checks the
  walkthrough's references against the design.

The skills in a study's `.claude/skills/` say when each is worth running; every command by
phase is in [`../commands.md`](../commands.md).
