# Evidence and results contract

Version 1.9. Its history is at the foot of this file.

## Digest

*A reading aid, not contract text: the sections below are what the tools check, and
they win wherever this digest is shorter or differs.*

- **Every number is a record** written by an `asp` tool: one append-only JSON line in
  `results/records.jsonl`. Tables, comparisons and the dossier are queries over records;
  nobody copies a number into a document by hand ("Record", "API").
- **Each record names its question and its tool:** a `link` (`function`, `accuracy`,
  `cost`, `behaviour`, `projection`) and a `tier` (from `model` through simulation,
  synthesis and layout to `fpga`, `eval` and `projection`). `estimated` is true wherever the
  tier models instead of measuring ("Tiers").
- **Failures are kept:** a run that failed, or whose evidence says the design is wrong (not
  bit-exact, timing missed), is recorded with `ok: false`, never dropped ("Record").
- **Only emitted metrics, with units** ("Metrics and units").
- **A candidate is judged against its baseline at the same point** (unit, variant, role,
  harness, workload, parameters, clock, kind): `vs_baseline` pairs the latest of each
  ("Points and pairing", "Baselines and labels").
- **Provenance:** each record carries the study's commit and whether its sources were
  dirty; a record whose inputs changed since is stale; both are marked wherever a record
  is shown ("Dirty", "Staleness", "Framework pin").
- **Nothing is edited:** a record is withdrawn by a retraction record or replaced by a
  superseding one, both appended ("Retractions", "Superseded records").
- **Planted faults must be caught:** a study's declared negative controls are judged by
  the rule in "Declared negative controls"; one that nothing catches is reported and
  blocks `asp next`.
- **Private stays private:** a record's `visibility` follows the study, and private records
  are refused by an open study and by an export; host paths are neutralised ("Record",
  "Host paths", "Export").
- **Card, engine, program and scenario runs** have their own record kinds and tables
  ("Card runs" and the sections after it).

Every number a study reports is one **record**. Records are append-only JSON lines in
`results/records.jsonl` at the study root. Tables, sweeps, fidelity summaries and the
dossier are all queries over records; nobody hand-copies a number into a document. Study
repositories commit `results/records.jsonl`; templates must not git-ignore it.

## Record

```json
{
  "schema": 1,
  "id": "20261120T031502-7f3a2c",
  "ts": "2026-11-20T03:15:02-0500",
  "study": "topk-matvec",
  "visibility": "open",
  "unit": "topk_matvec",
  "variant": "threshold-select",
  "role": "candidate",
  "params": {"N_IN": 1024, "K": 32, "clk_mhz": 300.0},
  "harness": "none",
  "link": "cost",
  "tier": "route_fpga",
  "estimated": false,
  "ok": true,
  "metrics": {
    "lut": {"value": 7409, "unit": "count"},
    "wns_ns": {"value": 0.925, "unit": "ns"}
  },
  "tools": {"vivado": "2023.2.2"},
  "source": {"commit": "abc1234", "dirty": false, "package": "0.2.0"},
  "artifacts": ["build/synth/topk_matvec.json"],
  "note": ""
}
```

The shape is `agentsparse/results/schema.json`. Required: `schema`, `id`, `ts`, `study`,
`visibility`, `unit`, `role`, `params`, `harness`, `link`, `tier`, `estimated`, `ok`,
`metrics`, `tools`, `source`. Optional: `variant`, `workload`, `artifacts`, `note`. No other
top-level field: free-form data goes in `note`, `params` or `metrics`, and a new top-level
field is a contract change.

| Field | Values |
|---|---|
| `id` | `YYYYmmddTHHMMSS-<hex>`, at least four hex digits (`results.record` writes six; a draw the process minted already is drawn again, and `results.append` mints an id again when the file already holds it from another process, so two records never share one; amended 2026-11-27) |
| `ts` | ISO 8601 with offset (`2026-11-20T03:15:02-0500`) |
| `visibility` | `open`, `private`. Copied from `study.toml`. A private record must never be written into an open repository or a public report; `results.append` refuses a record whose visibility differs from the enclosing study's, and `asp results export` refuses private records unless `--allow-private` |
| `unit` | the **module** the record is about: the cell's module for a cell or its accuracy, `replay_core` / `replay_datapath` for those replay scopes, the study's top for the study's own unit. A parameterised or variant cell is one module: its point goes in `params` (`K`, `CORR`), its label in `variant` |
| `variant` | free label distinguishing design alternatives of one unit; optional when a study has one design |
| `role` | `candidate`, `baseline`. A baseline is the reference unit in the same harness (pass-through, exact cell, dense kernel) or a declared point of the same unit (below) |
| `params` | the design point: flat names to scalars. Timed cost records carry their target clock as `clk_mhz`; results of the memory model carry `memory` (below) |
| `harness` | the harness the record ran in (`none`, `memory-path`, `replay`, `stream`, `operator`, `mem-ctrl`, ...); `stall` for the stall step's check of an hls study's generated RTL ("Stall checks"), which reads no `[harness]` key |
| `workload` | the stimulus or data set (a capture, `uniform-exhaustive`), or for a power record its activity source (below) |
| `link` | `function`, `accuracy`, `cost`, `behaviour`, `projection` |
| `tier` | below |
| `estimated` | `true` when the tier models the quantity instead of measuring it: always for `model`, `est_fpga`, `est_hls`, `synth_asic` (pre-layout, zero wire parasitics), and `projection` records and the `projection` link (`results.validate` refuses `false` on `model`, `est_fpga`, `est_hls` and `projection`); vectorless or low-coverage power; a fallback the tool states |
| `ok` | `false` when the run failed or its evidence says the design is wrong (not bit-exact, timing missed). Failed runs are recorded, never dropped |
| `tools` | tool or mode -> version or value, all strings (`vivado`, `yosys`, `verilator`, `estimator`, `clock_search`, `projection`, ...) |
| `source` | `commit` (short hash of the study repository, `null` outside git: for a run, the commit it began from), `dirty` (a *source* of the study was modified, staged, deleted or untracked when the run began, or was edited or committed while it ran; prose and outputs never count: "Dirty" below), `package` (the agentsparse version; from a git checkout of the framework with the commit as a local part, `0.2.0.dev0+0a1b2c3`, and `.dirty` after it when tracked files of the package differed from that commit; readers compare the version part only, so a record is not unlike another for a framework commit alone), optional `package_sources` (since 2026-11-23: the package HDL files the run handed to a tool, path under the package -> digest; "Dirty" below) |
| `artifacts` | paths relative to the study root (any other path as "Host paths" below writes it), and structured tags: `record:<id>` (a record consumed), `retracts:<id>`, `migrates:<file>:<sha256>` |
| `note` | about this record, for people. Never parsed for a structured field |

## Tiers

| `tier` | Evidence | Typical metrics |
|---|---|---|
| `model` | Python golden model or analytical estimator; always `estimated` | bytes, requests, predicted cycles |
| `est_fpga` | open-tool FPGA estimate (yosys `synth_xilinx`); always `estimated` | `lut`, `ff`, `dsp` |
| `est_hls` | Vitis HLS csynth estimate of an hls study (since 2026-11-24); always `estimated`; never a Vivado number, which is the same point's `synth_fpga` | `lut`, `ff`, `dsp`, `bram_tiles`, `est_fmax_mhz`, `est_wns_ns` (from csynth's estimated clock), `latency_max_cycles`, `interval_max_cycles` (the worst case at the loops' trip-count maximum, not a latency of the unit) |
| `sim_rtl` | RTL simulation (cocotb + Verilator; the stall step's bench, harness `stall`) | `bit_exact`, `vectors`, `cycles`, `cycles_per_elem`; `tests_errored` and `failed` (since 1.9) when a test broke on a bench error (an OS or file error other than a timeout, an import, name or syntax error: an exception that stops a bench before it compares), `failed` then counting the tests that failed a check; stall step: `deadlock_free`, `runs`, `stall_p`, `max_cycles_seen` |
| `sim_c` | HLS C simulation | `bit_exact` (left out when the testbench compared nothing: it did not build, could not read its vectors, or stopped before its verdict with no case mismatched; since 1.9), `vectors` (the cases it compared) |
| `cosim` | HLS RTL co-simulation (Vitis, `asp regress --through cosim`; no Vivado step before it since 2026-11-29); `ok` false when it fails, times out, or its watchdog ends it | `bit_exact` (left out when Vitis compared nothing: a run stopped or timed out, or no report), `vectors`, `cycles` (the worst call), `latency_cycles` (the shortest call, as before), `latency_min_cycles` / `latency_avg_cycles` / `latency_max_cycles` (per call, over the testbench's calls), `cycles_per_elem`; the watchdog's `watchdog_s` (the silence allowed, s), `watchdog_fired` (bool), `calls`, `calls_done`; the note states the watchdog's source and, when it fired, its verdict |
| `synth_fpga` | Vivado out-of-context synthesis | `lut`, `ff`, `dsp`, `bram_tiles`, `wns_ns` |
| `route_fpga` | Vivado out-of-context place and route | as above; power in its own record |
| `sim_gate` | simulation of the synthesized netlist | `bit_exact`, `vectors` |
| `formal` | `asp prove`: one verdict of a module's property file at one point (SymbiYosys); link `function`; `ok` false for `counterexample` and `unknown` (no verdict) | `proven`, `vacuity_unchecked`, `counterexample`, `unknown` (counts, one of them 1), `depth`, `cover_depth`, `timeout_s`, `assumptions` (the total; which of them a comment names is printed, not recorded), `checker_regs_unreset`; `tools.engine` |
| `synth_asic` | yosys + OpenSTA on ASAP7, pre-layout; always `estimated` | `area_um2`, `cells`, `wns_ps` |
| `route_asic` | OpenROAD post-route on ASAP7 | `area_um2`, `wns_ps`, `fmax_mhz`; power in its own record |
| `fpga` | on the card | `bit_exact`, `time_us`, `gbps`, `port_efficiency`, `requests`, `beats_per_request` |
| `eval` | model evaluation through the injector | `ppl`, `accuracy`, `density` |
| `projection` | landing-spot model fed with measured coefficients; always `estimated` | model-specific |

**Stall checks** (*added 2026-11-29*; study.md `[stall]`). The `stall` step of an hls
study's `asp regress` writes one record a point: link `function`, tier `sim_rtl`, harness
`stall`, unit the study top; metrics `deadlock_free` (bool: no run deadlocked or timed
out), `runs` (count: every stall rate and seed of every vector case), `stall_p`
(fraction: the stall probability), `vectors` (count: the cases), `max_cycles_seen`
(cycles: the longest run, from the first `ap_start` to the last `ap_done` with its
stalls, every call of a run with `calls` above 1, when a run finished); `ok` false
when any run deadlocked, timed out or an output stream did not match the C testbench's
words (wrong, extra, missing words, input left, calls crossed), the first failing case's
verdict, waiting streams, blocked producer and full FIFOs in its note (and, after a
watchdog deadlock, that a long computation between transfers reads the same); `tools` the bench
version, Verilator's and the generated RTL's origin (`rtl_origin`, `hls_*`); artifacts each
case's `stall.json` and `stall.txt`. A seeded run finds a hang its vectors reach; it does
not prove there is none. Such a record answers an evidence-plan question about hangs
(`function` at `sim_rtl`, metric `deadlock_free`); `bit_exact` stays the testbenches'.
The latest stall run of a point answers for it whatever its `ok`: an earlier pass at the
point is not shown, and the answer and the tables name the failed run, marked FAILED,
cited or not (it is still counted under record health). This holds for stall records
only. A stall record, a `sim_c` and a `cosim` record consume the C testbench
(`tb/hls/`) and the vector writer (`model/gen_vectors.py`, with what it imports): a change
to either stales them (staleness, "The source files of its design").

## Metrics and units

A metric is `{"value": <number|bool>, "unit": <string>}`, its name snake case
(`^[a-z][a-z0-9_]*$`). Use these names when the quantity applies; add new ones freely with
a unit: `lut`, `ff`, `dsp`, `bram_tiles`, `uram`, `lut_as_memory`, `wns_ns`, `wns_ps`,
`fmax_mhz`, `area_um2`, `cells`, `power_dyn_w`, `power_leak_w`, `power_total_w`, `cycles`,
`latency_cycles`, `cycles_per_elem`, `bytes_read`, `requests`, `beats_per_request`,
`port_efficiency` (delivered beats per cycle divided by one), `gbps`, `time_us`, `bit_exact`
(boolean), `vectors`, `mutants_killed`, `mutants_total`, `mutants_survived`, `ppl`,
`accuracy`, `density`. Named with rules below: sizing statistics, bands, `inconclusive`,
`activity_coverage`, `mag_bias`, `mag_bias_rel`. Per-instance cost from one Vivado run is
`<resource>__<instance>` (`lut__u_mac`).

Units: `count` (resources, cells, vectors, requests), `ns`, `ps`, `MHz`, `um2`, `W`,
`cycles`, `cycles/elem`, `bytes`, `beats`, `GB/s`, `us`, `bits` (widths, sizing statistics),
`lsb` (an error in units of the result's last place), `fraction` (0..1: efficiencies,
densities, accuracies), `ratio` (candidate over baseline), `x` (speedup: baseline time over
candidate time), `bool`, `1` (dimensionless; the package writes perplexity as `ppl` in unit
`1`), `ppl` (word perplexity, as the injector's documents name it). `results.record` fills
the unit of a bare value for the names in `results.DEFAULT_UNITS`.

**Every `cost` record should be accompanied by a throughput figure** from the same design
point (`cycles_per_elem` or `latency_cycles` at `sim_rtl` or better). Area without speed is
half an answer.

## API (`agentsparse.results`)

```python
rec = results.record(study_dir, link="cost", tier="route_fpga", metrics={...}, tools={...},
                     params={...}, variant=..., role="candidate", estimated=None, ok=True,
                     workload=None, artifacts=None, note=None)
results.append(study_dir, rec)               # validates, checks conventions, appends (locked)
results.records.append_all(study_dir, recs)  # all in one write under one lock, or none
results.records.check(study_dir, rec)        # append's checks without writing (dry runs)
rows = results.load(study_dir_or_file)       # every line, validated, in file order
results.active(rows)                         # without retracted, retraction and migration records
results.select(rows, link=..., tier=..., role=..., variant=..., **param_filters)
results.vs_baseline(rows, metric, tier=...)  # candidate / baseline at one point
results.fidelity(rows, metric, low, high)    # one metric at two tiers, per point
results.table(rows, columns=[...])           # markdown
results.retract(study_dir, [id, ...], reason)
results.kind_of(rec); results.clock_of(rec); results.point_key(rec); results.projection_key(rec)
```

`record()` fills `id`, `ts`, `study`, `visibility`, `unit` (study top), `harness` (from
`study.toml`) and `source`. Wrappers that run a tool append their own records; callers do
not re-enter numbers. The CLI is `asp results table | vs-baseline | fidelity | validate |
export | retract | supersede | import | audit-pack | repair` (study.md).

### Host paths

A record names files, not whose machine they are on. `record()` writes every absolute
path in `artifacts`, in `note` and in the string values of `tools` as follows
(`results.records.neutral_path` / `neutral_text`), a path after `:` included
(`PATH=/a:/b`, `host:/path`; a URL's `//` is left alone):

- inside the study root: relative to it (the root itself `.`);
- under the study's build directory when that is elsewhere (`[build] dir`,
  `ASP_BUILD_DIR`): `build/<path below it>`;
- under the home directory, as written or resolved (a home that is a symlink):
  `~/<path below it>`;
- anywhere else: the same path with the login name, where no letter is beside it, as
  `<user>` (`/data/<user>/runs/x.json`, `/tmp/pytest-of-<user>/...`).

The machine's host names (fully qualified, as `gethostname` gives it, and its first label)
and any name in its DNS domain become `<host>`. The login and host names are read once per
process, the study's build directory once per record. On the machine that made the record
`results.records.local_path` turns an artifact back into the file (study-relative, `build/`
under the study's build directory wherever that is, `~` expanded, `<user>` the login);
elsewhere the path says which file, not whose disk. Staleness reads an untracked cited
document through `local_path`; the bridge identifies a document by its expanded path.
POSIX paths only: a Windows path (`C:\Users\...`) is written as given.
`params` are written as given (they are a point's identity); a study that puts a path
in a parameter writes it relative. Records made before this amendment keep their paths,
except the records the package ships with its harness examples (`agentsparse/harness/`), whose
artifacts and tool version lines were neutralised once on 2026-11-28 through
`neutral_path` / `neutral_text`, under the records lock; ids and every other field are unchanged.

## Kinds and the clock

**Kinds** (`results.kind_of`), told apart by structure, never by `note`:

- `migration`: an artifact starts `migrates:` (below);
- `mutation`: the metrics hold `mutants_total` (`asp mutate`): evidence about the testbench;
  *amended 2026-11-27*: its `params.mutated` names the module whose RTL was mutated
  (`--module M`) or `all`, and is part of its point, so each module's latest run stands
  beside the others (`dossier.evidence.mutated_module`; a record written before reads the
  module from its note's "benches per mutated file", else "module not recorded");
- `retraction`: an artifact starts `retracts:`;
- `clock_search`: `tools.clock_search` is set (the flow writes `binary`) or
  `params.SEARCH = "fmax"`: a bracket of runs, not one run at a target clock;
- `measurement`: everything else.

**The clock is part of a cost point** (`results.clock_of`): `params.clk_mhz` in MHz, else
`params.CLK_MHZ` (the memory-path and stream harnesses' kernel clock parameter). The flow
writes `clk_mhz` on every `est_fpga`, `synth_fpga` and `route_fpga` record (the run's target
clock; for `est_fpga` the study's `[target] clk_mhz`), the replay harness and the ASIC flow
on theirs. A clock search carries no clock (`clock_of` is `None`).

**So are the ports' timing**. Every `synth_fpga` and `route_fpga`
record the flow writes, a clock search included, carries `tools.io_timing`: `untimed` (its
note then says `ports untimed`: its WNS covers paths between the unit's registers, not an
unregistered port's), or the delays and their source (`in 1.5 ns / out 2.2 ns (<source>)`:
`stated with --io-delay`, `study.toml [target] io_delay_ns` (study.md), or the shell's
measured figures for `--shell-io`). A timed record also carries `params.io_delay_ns =
"IN/OUT"`, so it is a point of its own and pairs only with records timed alike. Records
written before 2026-11-27 carry no `io_timing`; they were untimed unless their params
carry `io_delay_ns`. A record timed otherwise than its study's `[target] io_delay_ns`
declares is marked where the dossier quotes it (study.md, "Which answers").

**`ok` of a mutation record**: true when the mutants ran; survivors are counted in
`mutants_survived` (and listed in the note), and `asp mutate` exits 1 when any survived.
`ok: false` means the campaign itself could not run.

## Points and pairing

- **A point** (`results.point_key`) is unit, variant, role, harness, workload, params
  (with `memory`), the pricing profile of an estimator record (`tools.profile`),
  projection identity, clock and kind. "The latest record of a point"
  (the dossier, `asp next`) and pairing use it, so a later run of another kind, at another
  clock or on another memory preset never hides the measurement a question is answered
  from.
- **`vs_baseline`** pairs each `ok` candidate carrying the metric with the latest `ok`
  baseline of the same study, harness, workload, tier, params, pricing profile,
  projection identity, clock and kind; a baseline of the candidate's own `unit` is preferred (the per-module records
  of a same-unit baseline pair module by module), else any unit at the point. A baseline
  run is therefore recorded with the candidate's parameters even when the baseline ignores
  them: it is "the same job through the reference unit". Harnesses run and record the
  baseline alongside every candidate point. `baseline_n` says how many baseline records
  the point had. `unpaired` says why a row has none: a candidate that cannot have one
  says so in `tools.no_baseline` (the whole-run `function` record of a model run with the
  engine in the loop: no whole-model dense run exists, its dense pairing is the
  `behaviour` records of `dense_layers`; records of such runs imported before the key
  existed get the same reason from `tools.engine_run`), else "no baseline record at this
  point". `asp results vs-baseline` shows the column when a row is unpaired. *Amended
  2026-11-25:* when a point has several baselines, the one measured at
  the candidate's own revision is taken, latest among them; `baseline_rule` names the rule
  that picked it: `only`, `same revision` (the same framework revision,
  `query.framework_of`: `tools.framework_ran` or `source.package`, and, where the caller
  can tell design revisions apart, the same design revision, as `fidelity` pairs: `asp
  results vs-baseline` passes `dossier.staleness.revisions`), `same framework`, `same
  design`, else `latest`. `cross_revision` is true when the baseline ran on another
  framework or design revision than the candidate; the dossier then shows the two values
  marked "baseline of another revision" (framework or design), never a ratio or part of a span. Each
  row names its baseline (`baseline_id`, `baseline_variant`) and the baselines at the
  point (`baseline_ids`); `baselines_differ` says what the baselines the rule chose among
  differ in (variant, a tool version of `query.VERSION_TOOLS`, the metric's value), empty
  when they agree; `tools_differ` the tool versions candidate and baseline differ in.
  `asp results vs-baseline` shows `baseline_variant`, `baseline_id`, `baseline_n` and
  `baseline_rule` (and `cross_revision` when a row has it), and lists the rows whose
  baselines differ (`AMBIGUOUS: ...`, the others named, at most 20 then a count; stderr
  with `--json`).
- **`fidelity`** pairs one metric of the same study, unit, variant, role, harness,
  workload, params, clock and kind at a lower and a higher tier (latest record of each)
  and reports `low / high`: under 1 the cheaper tier under-predicts. A `params` key in
  `query.MODEL_PARAMS` (`memory`) names the model a tier ran on, not the design point: two
  records carrying it pair on equal values; a lower-tier record carrying it pairs with a
  higher-tier record without it (the card); a lower-tier record without it (a projection)
  pairs with the latest higher-tier record of each model, one row each. The clock and the
  kind must be equal in every case. `asp results fidelity --param K=V` keeps the pairs
  whose params have `K=V` (`--param memory=hbm_u280_banks2`).
- **Only `ok` records pair**, and only active ones (retractions and migration records
  out, below). *Amended 2026-11-29:* a baseline that finished and missed setup or hold
  at the point (`results.query.timing_miss`: `cost_violation` on its slack, below, and an
  area, resource or power metric measured beside it; a DRC failure, a crash, a route
  that did not finish or a run that measured nothing but its timing and the flow's own
  checks and counts is no evidence) is the baseline's answer there, a negative result:
  it is never a ratio's denominator, but `vs_baseline` names it in the candidate's row
  (`baseline_missed`, and `unpaired` says "the baseline at this point missed timing"),
  and `asp next` and the audit pack do not count the candidate unpaired.
- **Setup, hold and DRC at read time.** A cost record whose `wns_ps` / `wns_ns` or
  `whs_ps` / `whs_ns` is below 0 or whose
  `drc_violations` is above 0 failed, whatever its producer wrote: the dossier reads it as
  `ok: false` (it never pairs or enters a table as a measurement; cited by the author, it
  is a marked negative result) and lists it in the record health with the reason. The
  record is not rewritten. Current producers already write `ok: false` for both; the rule
  covers older records. *Amended 2026-11-24:* `results.select(ok=...)`, and
  so `vs_baseline` and `fidelity` (`asp results vs-baseline`, `asp results fidelity`),
  apply it too (`results.query.cost_violation`); `asp next` does not yet.
- **A proof without a verdict at read time**. A `formal`
  record whose verdict (`results.query.formal_verdict`, from its counts) is `unknown` or
  `counterexample` failed, whatever its `ok`: `asp prove` before 2026-11-24 wrote
  `ok: true` for a proof that timed out. `results.query.passed` (the one rule:
  `select(ok=...)`, `vs_baseline`, `fidelity`, the audit pack, retraction listings, the
  dossier, `asp doc`) reads it as failed. A `vacuity_unchecked` record passes (the proof
  finished; its assertions hold under its assumptions), but it is not *proven*: whatever
  shows a verdict reads `formal_verdict` and says "vacuity unchecked", and the dossier
  shows an older record stamped `proven` with no cover reached with `vacuity_unchecked`
  1 and names it in the record health and on page 1.
- **One revision of the design per pair**: the dossier's
  tier fidelity and `asp results fidelity` pair two records only when both still describe
  HEAD, or when the design at their commits is the same (the blobs of `hw/`, property
  files and generated headers left out; `model/` too for model, evaluation and projection
  records); an engine run of another unit and a card run with an unverified identity pair
  with nothing. The points left unpaired for this are counted.
- **Corner in the dossier.** When a cost column has records at several ASIC corners, the
  dossier takes, in order: the corner that covers the most table rows, then the flow's
  default corner `tt` (`asic.platform.DEFAULT_CORNER`, what `asp asic` runs when no
  corner is named), then the corner the baseline has, then the latest. The chosen corner,
  and any other one recorded, is named under the table; a column with one corner names it
  when it is not `tt`.

## Baselines and labels

- **Role and variant come from the command that ran** (`--role`, `--variant`, study.md).
- **A baseline that is a point of the same unit** (`study.toml [baseline] params`) is run at
  its own parameters and recorded with the candidate's: one record per candidate point it
  stands for, each with that candidate's full effective `params`, `role: baseline`, the
  `[baseline] variant`, and a note naming the point it really ran at.
- **In the dossier**, a candidate without a `variant` pairs only with a baseline without
  one, and such candidates show once under a group named for it (`vs_baseline` itself does
  not look at labels).

## Declared negative controls

A study declares the faults it plants on purpose (study.md, `[[negative_control]]`); a record
of one (its `variant`, and the declared `params` when the declaration names them) is
evidence about the checks, not about the design, as a mutation record is
(`agentsparse.results.controls`). It is in no failed-run count, no baseline pairing, no
table or answer; the dossier's header counts such records apart. The control is judged on
the latest record of each of its points (`point_key`):

- **caught** at a point whose latest record is a check's failure and not stale. A check's
  failure is a failed `function` or `behaviour` record that is one of: `bit_exact` false
  or tests that failed a check, in a run that compared something (a cocotb test that broke
  on a bench error, an exception of the kinds that stop a bench before it compares: a file
  or OS error (not a `TimeoutError`, which a bench raises when the design never answers: a
  hang is a failed check), an import, name or syntax error, counted in `tests_errored`,
  failed no check; every other failure is a failed check, a simulation an HDL assertion ended
  included); a formal counterexample
  (`formal_verdict`); a failed stall check (harness `stall`, "Stall checks": a deadlock, a
  timeout or an output stream that did not match), or any record with `deadlock_free`
  false. A run compared nothing when its counts say so: `tests` 0 when it counts tests,
  else every one of `vectors`, `judgments`,
  `outputs_checked`, `blocks_checked`, `probes_compared`, `cycles_replayed` that it carries
  at 0 (a bench that did not build or could not read its vectors). A check's failure is
  set beside the same check on the unmodified design: the latest record at the control
  record's point (`point_key`: unit, harness, workload, parameters, projection, clock, profile, kind)
  without the control's declared `params`, with the same `link` and `tier`, at the same
  study commit, that is a candidate with no variant, a measurement (not an `asp mutate`
  record), from a clean tree (not dirty), not retracted, and itself compared something.
  When that record is itself a check's failure, the control shows nothing: the dossier
  and `asp next` say that the unmodified design fails this check too at the same point
  (a blocking problem: fix or explain the design's check, then re-run the control), never
  that the planted fault went unseen. When it passed, the catch is confirmed; when there
  is none, the commit is unknown, or it failed otherwise, the catch counts and is marked
  unconfirmed;
- a failure of another kind (a synthesis that missed timing, a proof without a verdict, a
  run that broke and recorded no verdict, a run that compared nothing) catches nothing and
  is named on the control's line;
- **NOT CAUGHT**: the control has records and none fresh is a check's failure: a problem the
  dossier states and a blocking step of `asp next` (the checks did not see the fault, or it
  was not planted);
- **stale**: every point's latest record is stale (the staleness rules of the design's
  own records): re-run it; fresh points with no catch are NOT CAUGHT, whatever a stale
  record caught (*amended 2026-11-27*);
- **not run**: no record of it yet.

A control may pass at points its fault does not reach; what must hold is that some point
catches it. The records are not rewritten: declaring or removing a control changes only how
they are read. *Amended 2026-11-27:* the count of points ("caught at k of N point(s)") is
over the points whose latest record is not stale (the design as it is now); points whose
latest record is stale (an earlier parameterisation) are counted apart ("M older point(s)
stale") and never in N. A control's records are superseded (`asp results supersede`) under
the usual conditions even when they failed: their failure is evidence about the checks,
not a negative result of the design.

## Projection records

A projection record cites what it consumed and states what it assumed, in existing fields:
`artifacts` holds `record:<id>` for each record consumed; consumed coefficients are
repeated as metrics `in_<name>`; stated or default inputs as `assumed_<name>`;
`tools.projection` names the model and `tools.projection_of` the upstream projection when
one model feeds another. Candidate and baseline projections carry the same `params`; the
baseline side (`role: baseline`) takes `[baseline] variant` when the study declares one,
else the variant of the baseline record it consumed, never the candidate's.

**Projection identity** (`results.projection_key`): `tools.projection`,
`tools.projection_of` and `tools.projection_label`. The label is an explicit
`asp project --label`, else its stated inputs (`share=0.262`), with the upstream
projection's label after ` <- `. Two runs of one model at one point with different stated
inputs are two projections, not re-runs of one; projection records pair only within one
projection.

**Landing-spot keys in `tools`** (projection records only): `spot` (the spot's name),
`spot_ref` (the reference as given: `NAME` or `NAME[coef=value,...]` of `spot`),
`spot_status` (`reference` | `provisional`), `spot_band` (JSON: the coefficients that widen
the band most, per metric), `projection_fidelity` (`low` | `medium` | `high`; every spot
projection is `low` today). A projection of a projection keeps its source's spot keys.

`request_pricing` takes per-side fixed cycles (`fixed_cycles_candidate`,
`fixed_cycles_baseline`, stated or bound from a record metric via `fixed_from`);
`fixed_cycles` is the shorthand for both sides (`docs/project.md`).

## Conventions (`agentsparse.results.conventions`)

- **Bands.** A metric known only within a range is recorded as the nominal `<metric>` with
  `<metric>_low` and `<metric>_high` beside it (both or neither; `low <= nominal <= high`);
  `assumed_<coef>_low` / `_high` follow the same rule. A ratio against the baseline
  (`end_to_end_speedup`, else `speedup`) whose band contains 1 (touching it included) is
  **inconclusive**: the record carries `inconclusive` (unit `bool`) agreeing with the band,
  and readers quote the band (and the word), never the nominal alone.
- **Sizing statistics** (what sizes an accumulator, from the injector's `--stream-stats` or
  a unit golden model): `acc_bits` (signed bits holding the largest integer result seen: a
  lower bound on the accumulator, partial sums can be larger), `acc_abs_sum_bits` (bits of
  the largest `sum |x_i w_i|` of an output: an accumulator this wide never overflows in any
  order; exact products only), `acc_hwm_bits` (bits of the largest partial accumulator a
  unit golden model reached, in its own order), `acc_bound_bits` (its bound): unit `bits`,
  whole numbers >= 1, the maximum over targets; `saturated` (unit `count`, >= 0): overflow
  events (saturating adds, or wraps) summed over targets.
- **Magnitude bias** of a cell (`asp replay characterize`, the cell's `function` / `model`
  record): `mag_bias` = mean(|y| - |exact|) in `lsb`, `mag_bias_rel` its mean relative to
  |exact| (`fraction`). A sign-magnitude cell that always shrinks magnitudes has `bias` 0
  (its errors on positive and negative products cancel) but `mag_bias` = -MED, which is
  what accumulates along a dot product of correlated signs.
- **Power records name their activity, and stand alone.** A record carrying
  `power_dyn_w`, `power_leak_w` or `power_total_w` states where the switching activity came
  from in `workload`: `default-activity` (the tool's vectorless default), or
  `<source>:<vector set>` with source `rtl` (RTL simulation mapped onto the netlist) or
  `gate` (gate-level simulation of the netlist), the vector set as `asp asic --workload`
  named it. Power goes in its own `cost` record at the tier of the run (same point, same
  clock), apart from the area and timing record, whose `workload` stays empty: so area and
  timing pair across `est_fpga -> synth_fpga -> route_fpga` and `synth_asic -> route_asic`,
  and power pairs only within one activity source and vector set. The flow, the replay
  harness and the ASIC flow write it so. `activity_coverage` (fraction 0..1 of the pins or
  nets annotated with their own activity) belongs to an `rtl:` / `gate:` record; below 0.90
  the record is `estimated`. When several sources exist at a point, gate-level is the one
  to quote.
- **`params.memory` names the model a lower tier ran on.** A result of the memory model
  (`conventions.on_memory_model`: a `behaviour` record of the memory-path, stream or
  operator harness at `sim_rtl`, or at `model` priced by `hbm_pricing` in
  `tools.estimator`) names its preset in `params.memory` (harness.md; the default is
  `hbm_u280_banks2`), so `vs_baseline` pairs a candidate only with a baseline of the same
  preset. A study's own model-tier record (a request count from its golden model) and a
  card record are not results of the memory model and carry no `memory`. A `model` record
  made by the pricing estimator may name its profile in `tools.profile` instead of
  `params.memory` (an estimator run on a profile, not a simulation on a preset;
  `asp project request_pricing --requests` writes it so).
- **Notes are about the record.** A tool's general calibration (numbers measured on other
  designs) belongs in the wrapper's result and docs (`docs/tool-results.md`), not in a study
  record's `note`.
- **Enforcement.** `results.append` refuses a record that breaks the schema or a
  convention above (`conventions.problems`, the memory preset included), or whose id the
  file already holds. `results.load` checks the schema only. `asp results validate`
  reports schema errors (exit 1), a line that is not JSON (a torn line, below), an id that
  appears twice, retractions whose target is not in the file, a migration record whose
  preserved original changed (a missing one, as in a copy of the file elsewhere, is a
  warning), and convention findings as warnings; after the 1.0 migration a records file
  has none.
- **`ok` against the record's own evidence** (amended 2026-11-25; `conventions
  .kind_problems`, reported by `asp results validate`, not refused at append): a `formal`
  record has exactly one verdict count set (`proven`, `vacuity_unchecked`,
  `counterexample`, `unknown`) and `ok` agrees with it; a cost record stamped ok with
  `wns_*`/`whs_*` below 0 or DRC violations; an `asp fit` record (`tools.fit`) stamped ok
  whose kernel did not route; a scenario run (`tools.scenario_run`) stamped ok with
  `bit_exact` or `end_bit_exact` false or fewer calls or images equal than judged (for a
  control run: `control_caught`), or without `tools.scenario_sha256`; a program run
  (`tools.program_run`) stamped ok that halted other than `HALT` or completed fewer calls,
  hashes or outputs than planned or checked, or without `tools.program_sha256`; a card
  run (`card_identity.is_card_run`: tier `fpga`, not a cost record, whenever written) that
  names no bitstream (neither `tools.xclbin_sha256` nor `identity_unverified`). A record
  that every reader (`query.passed`) would take as passed against its own evidence (a
  proof with no verdict, a scenario or program run that failed a check, a fit that did not
  route) is an error (exit 1); the rest are warnings (readers already read it as failed,
  it errs towards failed, or a record written before the rule lacks a field).

## Retractions

A record is withdrawn by appending a **retraction record**, never by editing the file
(`asp results retract ID... --reason TEXT`, `results.retract`). The retraction goes through
the same locked `append`, so a concurrent append is never lost. A retraction record of X:

- copies X's `study`, `visibility`, `unit`, `variant`, `role`, `params`, `harness`,
  `workload`, `link`, `tier` and `estimated` (so it validates and reads as being about X's
  point);
- has `ok: false`, `metrics: {}`, `tools: {"agentsparse": <version>}`, its own `id`, `ts`
  and `source`;
- has `artifacts: ["retracts:<X id>"]` and `note`: the reason (required, non-empty).

An ID is a full id or its hex suffix when unique in the file. Retracting an unknown or
ambiguous id is an error and appends nothing; retracting a retracted record does nothing; a
retraction record cannot itself be retracted, nor can a migration record.

*Amended 2026-11-25:*

- **A retraction is final** (decided 2026-11-26: no record that withdraws a
  retraction). There is no undo: a record retracted by mistake stays
  retracted, with the retraction's reason in the audit; the measurement is run again for
  a new record. A record is appended once: `append` refuses an id the file already holds
  (or that a call names twice), and `validate` reports an id that appears twice (a hand
  edit). (Re-appending the original, the remedy this section once named, left it
  retracted and duplicated its id, and is refused in a pinned study.)
- **One write.** `retract` and `supersede` resolve every id against one index, read git
  once per call (the records of one call share `ts` and `source`) and append every
  retraction in ONE write under ONE hold of the lock (`records.append_all`): an
  interrupted call appends all or nothing, and a write cut short (a full disk) is
  truncated back to the file's size before it and the error raised, so `append` never
  leaves a torn line of its own. Under the lock the file is read again, and a record
  another process retracted meanwhile is reported `already`, not retracted twice; its ids
  are the ones the new ids are checked against. A plain `append` checks an id against a
  per-process index of the file's own ids (a line's top-level `id`, never an id another
  record quotes), extended by the bytes appended since and read again when the file was
  rewritten; an id `results.record` minted in this process and not yet appended is new by
  construction and not looked up (two processes minting one id in the same second is
  reported by `validate`, not refused). A file this process may not write is refused with
  a plain error, by a dry run alike.
- **`--dry-run` is the real run without the write.** It makes every check (an unknown,
  ambiguous or malformed id, a retraction or migration record, a failed record under
  `supersede` or `retract --where`, an unchecked `--by`, `append`'s checks on each record
  it would append) and is refused where the real run is; it prints what the real run would
  then do, already-retracted records included.
- **`--where`** has one parser for `table`, `retract` and `supersede`
  (`retracts.parse_where`): a dotted key names `params.`, `tools.`, `metrics.` or
  `source.`; a bare key is a top-level field (`id`, `study`, `visibility`, `unit`,
  `variant`, `role`, `harness`, `workload`, `link`, `tier`, `estimated`, `ok`: the stored
  `ok`) or else a parameter (`K=8` is `params.K=8`); values compare as text (a bool
  case-insensitively; a number also equals the decimal number written, `clk_mhz=300`
  matching 300.0, but `0x10` is not 16). A key given twice, an unknown section, or (in `table`) a key no record has is
  refused (exit 2).
- **The tier copied** is the one X is stored at: a csynth record read as `est_hls`
  (below) is retracted at its stored `synth_fpga`.
- **Exit codes** of `asp results`: 2 for a usage error (a typo: a `--tier`/`--link` the
  schema does not know, a `--where` key or `--metric` no record has, a `--records` file
  that does not exist), 1 when nothing matched (`table`, `vs-baseline`, `fidelity` with no
  row) or a check failed, 0 otherwise.

## Torn lines

A write cut short (a killed process, a full disk) can leave the last line without its
newline. `append` checks the file's last byte under the lock and starts its record on a
line of its own, so the fragment is never glued onto a new record. No reader loads a file
holding a line that is not JSON (the line may be a retraction, so loading the rest could
bring a withdrawn record back): `results.load` refuses with the file and line number and
names the way out. `asp results validate` lists every such line (and checks the rest).
`asp results repair` takes the lock, keeps a flushed copy
of the whole file (`results/<name>.pre-repair-<time>.jsonl`), moves every line that is
not a record (not JSON, or JSON that is not a valid record), with its line number, to
`results/<name>.torn-<time>.txt`, and appends a record naming both with their sha256
(`migrates:<file>:<sha256>`, `tools.repair = "torn"`: provenance, left out by `active`;
`validate` checks both are unchanged). Every other line stays as it was, and the file is
rewritten **in place** under the lock (never a new file renamed over it: a writer of an
older framework, which a pinned study runs, opens the path once and would write into the
replaced file). A torn line may have been a retraction or supersession: the record it
withdrew then reads as active again. Repair names every such record it can find
(`REINSTATED: ...`: ids after `retracts:` in a fragment that read as active afterwards,
and records active after repair that were not under a lenient reading of the file before)
in its output and in the record's note, and **refuses (exit 1, nothing written) unless
`--accept-reinstated`** when a torn line cannot be shown to have been a measurement (only
a fragment that reached a non-empty `metrics` can: retraction, supersession and
migration records have none). `--dry-run` lists and exits as the real run would. The
file is never edited by hand. A fragment is not a record: run again what it measured,
and retract again what should stay withdrawn.

**An interrupted rewrite**. Repair and the
migration rewrite the file in place under the lock (`records.rewrite`). Before the
truncate they write and flush a marker `results/<name>.rewriting` (with its directory)
naming the flushed copy of the whole file (repair's `<name>.pre-repair-<time>.jsonl`,
the migration's `<name>.pre-v1.jsonl`), its size and sha256, and the files the run made;
the marker is removed only after the rewritten file is flushed. A kill in between leaves
an empty, short or torn file and the marker. While the marker exists, `results.load`
(every reader), `append`, `asp results validate`, `repair` and the migration all refuse
with one message: "an interrupted rewrite: restore <copy> over <file> (cp), then remove
<marker>". Recovery:

1. `asp results repair --restore` (in the study, or `--records PATH`): under the lock it
   checks the copy against the size and sha256 the marker names, writes it back over the
   file in place, flushes, removes the files the interrupted run made (the copy, repair's
   side file) and the marker. A copy that does not match is refused and nothing is
   written.
2. By hand, equivalently: `cp <copy> <file>`, then remove the marker.
3. Run the interrupted command again (`asp results repair ...` or the migration); the
   restore says which. A kill after the rewrite was flushed but before the marker was
   removed is undone too (nothing lost), so the command must be run again either way.

A writer or reader of an older framework knows no marker: in the gap between the kill and
the restore it may append to the damaged file (it prints "appended") or read the short
file. The restore keeps such records: after the copy it appends every complete, valid
record line of the damaged file whose id is in neither the copy nor what the rewrite meant
to write (the marker names that data's size, sha256 and new ids), also one glued onto a
torn line, says "kept N record(s) appended during the interruption: <ids>", and puts any
fragment left over in `results/<name>.restore-fragments-<time>.txt`. What an older reader
read in the gap is not undone: read again after the restore. A copy that is missing or
altered is refused, naming the ways out (the study's git history of the records file, or
removing the marker after reading the file and finding it whole).

## Export

`asp results export --out FILE` writes the active records **as stored** (each line as it
is in the file, not the read view: a csynth record stays at `synth_fpga`). An export is
not a copy of the records file: retracted and superseded records and the bookkeeping
records are left out (`--include-retracted` keeps every line; `--include-superseded`
keeps the superseded records with their supersession records, so the exported file reads
them as superseded too), and private records are refused unless `--allow-private`.

- **Never onto a records file.** `FILE` may not be the file `--records` names, any
  `records.jsonl`, any `*.pre-v1.jsonl`, or a `.jsonl` in a study's `results/`, with or
  without `--overwrite`, judged on the path as given and as resolved (through links); a
  directory is refused; an existing `FILE` is replaced only with `--overwrite`, through
  a file renamed over it (an export's own file: a records file is never renamed over);
  `--out -` and a device (`/dev/stdout`) are written directly, the summary on stderr.
  `asp results audit-pack --out` follows the same rule.
- **Scrubbed by default** (`agentsparse.results.scrub`): every string of a record (and
  `tools` keys) has its absolute paths written as "Host paths" writes them (inside the
  study relative to it, the home directory `~`), the login name wherever it is a word
  (a path, `file:///...`, free text) `<user>`, the machine's host names and any other
  host of its domain `<host>` (paths and hosts: one function, `scrub.neutral_text`), and
  the name of every other study the records point at (a study directory beside this one,
  a `cases/<name>` in a path, a `tools.study_commit:<name>` key, the last part of
  `tools.unit_study`) becomes `other-study-<n>` (numbered by first appearance in that
  export), case-insensitively: a name with a separator or a digit wherever it occurs,
  glued to other text too (`private-x_v2`); a plain word (`build`) only as a component
  under `cases/`, so `build/...` paths and prose stay; the study's own names never (glued
  too). A URL's path is left as it is but for the login in it. Lines with nothing to scrub are written byte for byte; the
  command says how many it changed. `--allow-private` is the only way to keep them as
  stored. The audit pack scrubs the same names.

**Who skips them.** `results.active(rows)` is the one filter: it drops every record
retracted by a retraction present in `rows`, the retraction records, and migration records.
`select` applies it by default (and so `vs_baseline`, `fidelity` and everything built on
them: `asp project`, the replay report), as do `asp results table`, `vs-baseline`,
`fidelity` (per study, before `--across` merges files), `export` and the dossier.
`include_retracted=True` / `--include-retracted` shows them. `results.load` stays raw
(every line, validated): code that appends, deduplicates or resolves ids must see the whole
file. Filter the whole file, not a subset: a retraction outside the rows given does not
apply.

## Engine runs

A model run with a unit computing its frames (the injector's engine backend, bridge.md
"Engine runs") is recorded at the backend's tier, not only as `eval`: a `function`
record of the whole run (frames, mismatches, busy cycles, bytes, requests, kernel time,
the model-quality metrics beside them) and, for its `dense_layers`, a `behaviour`
candidate / baseline pair on the same frames (the dense mode is the baseline). On the card
`params.clk_mhz` is the clock the bitstream carries and `tools` name the bitstream
(`xclbin_sha256`, `bitstream_build`) and the unit study's commit; `tools.identity_read`
says whether they were read when the run opened (`run`) or at import (`import`).

## Card runs

Every record of a run on the card, an engine run imported from a model run, a foreign
run of `asp xclbin run`, a sequencer program run ("Program runs"), a scenario and (since
2026-11-25) a memory-path or stream `asp deploy run` alike, names what ran with the same `tools` keys
(`results.card_identity`; bridge.md, "What ran on the card"): `xclbin_sha256`,
`xclbin_uuid`, `xclbin_interface_uuids`, `clk_mhz` / `requested_mhz`, the build directory
facts and `identity_verified`, with `identity_unverified` saying why not (among them: the
run started before the bitstream's `link_finished.txt`). A record of `asp xclbin run` has
`harness = foreign`: in a study it takes the study's `study` and `visibility`, its `unit`
is the kernel, the dossier lists it in a table of its own and in no other table, answer or
check, and it is never stale (it consumed no study file).

## Program runs

The call sequencer is experimental and frozen (`docs/ROADMAP.md`): this record kind is kept for its runs and not extended.

A run of a program of calls by the on-card call sequencer (`runtime/program.py`:
`Program.run_card`, `run_fastsim`) is **one record** (`agentsparse.bridge.program_run`,
`asp seq record RUN.json`, from the run document the run leaves): `tier` of the backend
(`fpga` on the card, `sim_rtl` in simulation with `params.memory`), `link: function` when
the calls' outputs were compared (else `behaviour`), `unit` the unit(s) the program called,
`params.clk_mhz`. Metrics: `calls` (completed) and `calls_planned`, `program_cycles` (START
to the halt) and `program_us`, per call `call_cycles_{min,median,mean,max}` and the gaps
`gap_cycles_{min,median,mean,max}` (a call seen done to the next START answered, from the
sequencer's trace) with `gap_us_median`, `trace_entries`, `hashes_checked`,
`hashes_equal` (the trace's per-call configuration hashes against the golden walk),
`hashes_equal_host` (against the same calls host-driven), `outputs_checked`,
`outputs_equal`, `bit_exact`, `halt_code`, `wall_us` (the host's view of the whole
program; never a speed claim, AGENTS.md rule 7) and, when the same calls also ran
host-driven, `host_wall_us`, `host_per_call_us`. `ok`: the program halted normally (HALT)
and every check made held. `tools`: `program_run = "1"` (the maker's marker),
`program_sha256` (`seq.digest`: the program's listing and its loop line; two programs
with one digest make the same register writes on the same kernel), `program_records`,
`program_tokens`, `halt` (the halt code's name), `trace_first`, `mode`, `identity_read`
(`run`: read while the run held the card; `record`: read when recorded) and on the card
the identity of "Card runs". The dossier lists them in a table of their own ("Sequencer
program runs") and in no other table, answer or check; `asp next`, the design browser and
the flow's repeat check leave them out. Records written before have no `program_run` and
read as before.

## Scenario runs

An ordered sequence of calls of one or several units of one kernel over shared resident
images (a KV writer's appends and an attention engine's frames over the image it writes),
each call judged and the images judged against reference images along the way and at the
end, is **one record** per run (`agentsparse.bridge.scenario`; run host-driven by
`scenario.Log` over a `runtime.open_kernel` session, or as one sequencer program by
`scenario.from_program`). The scenario is named by `tools.scenario_sha256`: the digest of
its initial images and of its calls in order, each by `runtime.session.call_identity`
(unit, frames, frame bytes, cfg_user, stream sha256), so a host-driven run and a program
run of the same calls carry the same digest and compare call by call. `link: function`,
`tier` of the backend (`sim_rtl` with `params.memory`, `fpga`, `model` for golden),
`unit` the called units joined by `+`, `workload` the scenario's name. Metrics:
`calls`, `calls_judged`, `calls_equal`, `image_checks`, `images_equal`, `end_bit_exact`,
`end_bytes_checked`, per unit `cycles_<unit>_{min,median,mean,max,total}`, `steps` and
`cycles_per_step_mean` when calls carry a step, `judgments`, `bit_exact` (every judgment
held, a call that only errored counted apart; absent when nothing was judged: no verdict)
and, for a negative control, `control_caught`. `ok`: at least one judgment was made, every
one held, no call errored and (a program) it halted normally; for a control run, that the
control was caught, by the rule of "Declared negative controls" applied to this record
alone (a scenario has no run of the unmodified design beside it: no same-check reference). On the card a scenario
record carries the identity of "Card runs". `tools`:
`scenario_run = "1"` (the marker), `scenario_sha256`, `mode` (`host` or `seq`),
`kernel_units`, `cycle_source` (host: the shell's busy cycles, each call simulated from
reset; seq: the unit's start to done in the program's one simulation; the two differ by
up to tens of cycles a call), `study_commit:<study name>` for every study of the kernel
(commit, `+dirty`), `program_sha256` (seq), `control` (a control run). The dossier lists
them in a table of their own ("Scenario runs") and in no other table, answer or check;
`asp next`, the design browser and the flow's repeat check leave them out
(`dossier.evidence.is_call_path_run`). Records written before have no `scenario_run` and
read as before.

## Superseded records

A record measured on an earlier **design revision** is neither wrong nor withdrawn: it
describes a design the study has moved on from and is kept as a comparison (the old
engine's links, the 22 topk-matvec records of the first datapath). `asp results supersede
ID... --by REVISION --reason TEXT` (`results.supersede`) marks it with a **supersession
record**: a retraction record of it (the same form, `retracts:<id>`) whose `tools` also
holds `superseded_by` = the later revision. No new store and no new top-level field:
every reader that skips retractions skips it.

- Checked before anything is appended: `--by` is a commit
  or tag of the study's repository that descends from each record's `source.commit`; a
  failed record is a negative result and is not superseded: failed as every reader reads
  it (`query.passed`, amended 2026-11-25: `ok: false`, and also a cost record whose timing
  or DRC failed, or a proof without a verdict or with a counterexample, under `ok: true`),
  by id or by `--where` alike. `--force` records either anyway (then `--by` may be free
  text). `tools.superseded_by` stores the commit `--by` names, as its short hash (a
  branch, a tag or `HEAD` moves; the name as given follows the reason in the note); with
  `--force`, a `--by` that names no commit is stored as given. `--where K=V` (repeatable:
  `params.<name>`, `tools.<name>`, `metrics.<name>`, `source.commit`, `source.dirty`,
  `link`, `tier`, `unit`, `role`, `variant`, `workload`, `harness`; `results.where`)
  selects every active record that matches, for what goes out of date as a whole (`--where
  tools.bitstream_build=opk3`, `--where source.commit=8da58e8`: a commit matches when one
  of the two is a prefix of the other, 7 characters at least); `--dry-run` lists them
  (amended 2026-11-24: `source.*`, `metrics.*`, `harness` and the commit prefix). `asp
  results retract` takes the same `--where` and `--dry-run` (amended
  2026-11-24: a retraction is for a broken run, so `--where` refuses to take a failed record
  without `--include-failed`, and a bulk retraction lists each record before it appends;
  a failed record named by its id is retracted as before), and `asp results table
  --where` a dotted key (`params.<name>`, `tools.<name>`, `source.commit`, ...) beside its
  bare parameter names.
- Import de-duplication sees superseded records: importing a document again does not
  bring back an active copy of a record it superseded.
- Where numbers are shown, the count left out is said: `table`, `export`, `vs-baseline`,
  `fidelity` (stdout after the table; stderr with `--json`), `audit-pack`, `asp next`
  (evidence line), the design browser's evidence notes and the dossier.
- The dossier still checks a number the verdict states beside a superseded record
  against that record's own numbers (not against the active record of its point), and a
  failed run the author cites stays listed as a negative result when it was superseded
  with `--force` (the record list shows its ok).

- `results.active(rows)` leaves superseded records out unless `include_superseded=True`
  (`select`, `vs_baseline`, `fidelity` take the same keyword); `results.superseded(rows)`
  lists them (id -> supersession records), `results.withdrawn(rows)` the records retracted
  proper. The supersession records themselves always stay out, as retractions do.
- `asp results table`, `vs-baseline`, `fidelity` and `export` take
  `--include-superseded` and say how many superseded records they left out. `asp dossier` leaves them out of every table, counts them in the header and the
  record health, and lists them with the revision and the reason under the record list;
  `asp dossier --include-superseded` puts them back in the tables. Citing a superseded
  record (as a comparison) is not a problem the dossier reports; citing a retracted one is.
- A superseded record may still be retracted (`asp results retract`: then it counts as
  retracted); superseding a retracted or superseded record does nothing. A superseded
  record is not reported stale (it takes no part in the staleness listing). A projection
  that cites a superseded record is not told it cites a retracted one: `asp next` lists
  it as citing a record "superseded by REV", with the `asp results table` command that
  lists the records at that point (the replacement) and the `supersede` command to keep
  the projection as a comparison too (`guide.state`, `cites_superseded`).

## Migration

A records file written before 1.0 is rewritten **once** by `scripts/migrate_records_v1.py`,
one of the two exceptions to append-only (the other: the one-off neutralisation of the
package's example records on 2026-11-28, "Host paths" above):

- the original stays beside it, byte for byte, as `records.pre-v1.jsonl` (for
  `results/records.jsonl`; `<name>.pre-v1.jsonl` for another `<name>.jsonl`), never
  overwritten. A copy of the records file without it (the package's own example records
  ship without theirs since 2026-11-28) still validates: `asp results validate` prints a
  note that the original is not beside it and that its sha256 is not checked;
- line 1 of the new file is a **migration record**: `artifacts:
  ["migrates:<preserved file>:<sha256 of it>"]` (the file named relative to the records
  file's directory), `tools.migration = "1.0"`, `tools.script`, `tools.script_commit`,
  `metrics: {}`, `ok: true`, `link: function`, `tier: model`, the study's identity, and a
  note counting the rewrites. It is provenance, not evidence: `results.active` leaves it
  out;
- every record keeps its `id`, `ts` and `source`, so citations and staleness are
  unchanged; the rewrite applies exactly the legacy readings the pre-1.0 readers applied
  (the memory preset, the clock stated in the note, the module of a replay record, a yosys
  estimate under `synth_fpga`, a candidate at the baseline point, a completed mutation
  run, a projection's label, a legacy clock search), splits bundled power into its own
  record, and retracts the unlabelled records a later labelled re-run superseded
  (`record:<id>` citations of them move to the re-run). The script refuses to write when
  the readers' view of the old file and the plain view of the new one differ.
  *Amended 2026-11-25:* the readers were deleted on 2026-11-21 and the gate had
  quietly checked only the new file's findings; the pre-1.0 readers are now frozen beside
  the script (`scripts/migrate_records_v1_readers.py`, copied from an earlier version of the readers) and the gate
  compares, besides the findings and the counts per link, tier and role, the active ids
  and, record by record, the point each view reads (link, tier, role, unit, variant,
  workload, clock, kind, params). It passes on the three pre-1.0 files kept by the
  studies (among them approx-mul and topk-matvec). M5 (power without an activity source
  stamped `default-activity`, or split) cannot be checked: the pre-1.0 readers read such
  a record as "not stated", a class of its own, and no reader stamped the default; the
  gate leaves those records' workload out of the comparison and the script says so
  (`NOT CHECKED: M5 ...`). The script refuses a file in which an id appears twice. After
  the flushed copy of the original exists, it rewrites the file **in place** under the lock
  (`records.rewrite`, amended 2026-11-25: a
  writer of an older framework waiting for the lock then appends after the migrated
  lines; a new file renamed over the old one lost such a writer's record).

Records the script could not convert keep their stored form (a timed cost record that never
stated its clock has no clock).

## Dirty

`source.dirty` says whether a commit holds what the record measured. It looks at the
study's **sources** only: every file of the study except prose (every `*.md`: brief,
contract, decisions, walkthrough, verdict, notes), `results/` (the records file and run
outputs), the generated reports (`dossier.md`, `audit.md`, their `.html`,
`dossier-tradeoff.svg`, `design.html`), `build/` (scratch, study.md), `.claude/`,
`tour.toml`, `LICENSE`, `NOTICE`, `CITATION.cff` and `.gitignore` (`results.records.NOT_SOURCES`, `affects_records`; these and the generated reports are files at the study root: a directory of one of these names holds sources). RTL, model, testbenches,
harness points, `study.toml`, `spec.json`, scripts and generated headers are sources. A
git-ignored file is not part of the study.

A record is dirty when, for the run that made it:

- a source was **modified, staged, deleted or untracked when the run began** (the snapshot
  is taken then: `Recorder` and the ASIC flow at their start, any other `asp` command as
  the process starts, `results.records.start_run`);
- or a source differs **while the run records**: edited in the working tree, or the
  commit moved over a source change (`git diff <start>..HEAD` over the sources). The
  run may have read the edit.

Prose edited or committed during a run changes nothing, and the record names the commit
the run began from. The headers the flow renders from the parameters (`hw/rtl/gen/`,
`hw/hls/gen/`: a render of `model/config.py`, itself a source) count as edited only when
a committed one was modified as the run began; one the run rewrites, or one never
committed, does not. Before this amendment untracked files were ignored and every
tracked file but the records file and generated reports counted; records written then
keep the flag they were written with and stay valid.

**Package sources.** Framework HDL a run compiled (a harness shell, a library cell, a
vendored cell) is held by no study commit. Since 2026-11-23 `source.package_sources`
lists the package files the run handed to a tool, `{path under the package: digest}`
(16 hex digits of SHA-256; for HDL over the comment-free token stream), registered where
HDL goes to a tool (`harness.lib.with_library`, the cocotb runner, the operator kernel's
source list, Vivado out-of-context; `agentsparse.results.pkgsrc`). Registration is per
process and only grows, so the list is a superset of what the record consumed. It does
not make a record dirty (`package` says whether the framework tree was modified); it
makes it stale when a listed file changes (Staleness). A record without the field is
compared on the study's files only.

## Staleness

A record is *stale* (it may no longer describe the current design) when an input it
consumed changed, in a way that can change behaviour, between its `source.commit` and HEAD.
Its inputs are:

- the **effective parameters of its point**: stale when the current `model/config.py`
  (with `spec.json` `params`) gives, at the record's `params`, a different value for a
  parameter the record carries (a derived value computed differently). A changed default
  describes another point and stales nothing; generated parameter headers are never
  compared as files;
- the **`study.toml` keys its tier reads** (study.md): nothing else in `study.toml`;
- `spec.json`'s `format`, `quant`, `arithmetic` for records that ran on data (not
  synthesis, not projections; an evaluation only when it cites `spec.json`), with the
  linear law `quant.law` compared as each end *means* it: a fixed-point spec without a
  law meant `div` when read before the injector's default became `vllm` (2026-11-24) and
  means `vllm` now, so stating the law a record ran stales nothing and a change of the
  effective law, written or by the default, stales the records that ran on data ("old
  law");
- for a record citing an **injector result document**, the law that document names
  (`injector.shared_spec.law`; none: `div`) against the law its spec file means now; for a
  record citing a spec file and no document, that file's effective law at its commit;
- the **source files of its design**: the HDL reachable by instantiation and `` `include ``
  from the modules its `unit` and `variant` name, with each module's sidecar and twin; for
  simulation the testbench `tb/<module>/` and what it imports; for the golden model
  `model/test_*.py`, `model/check_agreement.py` and what they import; the tracked files it
  cites in `artifacts` as they were at its commit. The file list is taken at the record's
  commit and at HEAD. A record of a package module (harness core, library cell) consumes no
  study HDL; a record naming no module anyone defines consumes all of `hw/` (and `tb/` for
  simulation);
- for a **projection**, the records it cites (`record:<id>`): stale when one is stale,
  retracted or superseded.
- the **package HDL its run used** (`source.package_sources`, since 2026-11-23): stale when
  a listed file of the installed package now has another digest or is gone.
- *amended 2026-11-24*: for a **model run with an engine in the loop**
  (`params.engine`, `tools.engine_backend`), the unit the engine ran: stale when an
  engine-run record of the same document (`tools.document_sha256`) ran another revision
  (`unit_matches_study` false) or is stale; and `model/config.py` **outside `PARAMS` and
  `derive`** for a record whose Python imports it (a constant or helper it ran).

A record of HEAD is checked too (what needs no diff: a cited record, package HDL, the unit
that ran, the law); a record without `source.commit` cannot be compared and is
*unknown*, never fresh. Ignored as unable to change behaviour: comment (but not a
synthesis or simulation directive in an HDL comment), layout and docstring changes, import
reordering, removing an unused import of a module from outside the study, and a sidecar or
JSON file whose parsed values are equal. So adding `[baseline]`, a file no record's design
uses, or a key no tier reads stales no existing record. The implementation is
`agentsparse.dossier.staleness` (rules in full: `docs/dossier.md`, "Staleness").

## Csynth records written before `est_hls`

Before the `est_hls` tier existed, an hls study recorded csynth's estimate at tier
`synth_fpga` with `estimated: true` (beside the Vivado record of the same point), with
`latency_cycles`, `interval_cycles`, `wns_ns` and `fmax_mhz`. The file is never rewritten:
`results.load` reads such a record (tier `synth_fpga`, `estimated: true`, neither Vivado
nor yosys in `tools`; its retractions and supersessions alike) as tier `est_hls` with
`latency_max_cycles`, `interval_max_cycles`, `est_wns_ns`, `est_fmax_mhz`, and adds
`tools.recorded_tier = "synth_fpga"`, which tables print
(`agentsparse.results.records.legacy_view`).

## Framework pin

A study whose `study.toml` has `[study] framework = "<commit>"`
takes records only from that framework commit (a clean checkout of it):
`results.append` refuses any other measurement record (retractions, supersessions and
migrations excepted), naming the pin and the installed `source.package`
(`agentsparse.results.records.framework_pin`; study.md, "Framework"). With `[study]
framework_pin = "warn"` no record is refused: one off the pin is
written with `tools.framework_pin` (the pin) and `tools.framework_off_pin` (the framework
it ran on) and a warning. A record is judged by the framework its measurement RAN on:
`tools.framework_ran` when an import knows it (`_run_meta.agentsparse` of the injector's
document, and `tools.framework_ran_at_end` when the framework moved during the run),
else `source.package` (`results.records.ran_on`).

## Files that were never migrated

The readers carry no legacy reading since 1.0: a record is read as stored. `results.load`
still loads a pre-1.0 file and `asp results validate` reports its old forms as warnings,
but a reader that cannot read an old form refuses the file with one message naming
`scripts/migrate_records_v1.py`, never a traceback: `asp dossier` and `asp asic pairs` on
a power record whose `workload` names no activity source (rule M5 of the migration).
Run the script once on the study, then read again.

## History

This version and the ones before it, newest first: 1.9 (2026-12-02, pending review: what a
check's failure is for a negative control, per record kind; a run that compared nothing
is never one, "Declared negative controls"; `sim_c`'s `bit_exact` left out when its
testbench compared nothing; a check that also fails on the unmodified design at the
same point shows nothing; "Dirty": `NOTICE` and `CITATION.cff` are housekeeping, not
sources, and the exempt housekeeping names are files at the study root only (a directory
of such a name holds sources). 1.8, 2026-11-29: the stall step's records, harness `stall`, "Stall checks"; adopted from a design proposal. 1.7, 2026-11-29: the `cosim` row's metrics, among them its watchdog's. 1.6,
2026-11-29: a missed baseline counts only with a design measurement besides
its timing. 1.5, 2026-11-29: a baseline that missed timing at the point is named in the
candidate's `vs_baseline` row as a negative result, never a ratio; 2026-11-28: host paths
and host names neutralised in the package's records, "Host paths". 1.4, 2026-11-27: a
mutation record's `params.mutated`, so that such decisions are made and logged. 1.3, 2026-11-27: the ports' timing of a cost record, "Kinds and the clock";
"Declared negative controls"; adopted from the proposals of 2026-11-27. 1.2,
amended 2026-11-23: "Dirty", `source.package_sources`; "Superseded records";
"Engine runs"; 2026-11-24: "Program runs", "Scenario runs", "Staleness": the effective
linear law; 2026-11-25: "Retractions" (final, one id once, one write, dry runs), "Torn
lines", "Export", "Superseded records" (the pass rule, `--by` stored as a commit),
"Migration" (the gate restored, the swap), the per-kind checks of `validate`).
