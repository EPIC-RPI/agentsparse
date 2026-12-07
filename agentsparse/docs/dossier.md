# Generating the dossier (`asp dossier`)

*(For **how to read and audit** a generated `dossier.md` and `audit.md` — including every cell
mark `~ ‡ ✗ † ° ≠ ·` and measured-vs-estimated rules — see
[`docs/reading-a-dossier.md`](reading-a-dossier.md). For `asp project` models and landing
spots, see [`docs/project.md`](project.md).)*

```bash
asp dossier [--out dossier.md] [--html] [--public] [--no-lint] [--stdout [--audit]]
```

`asp dossier` reads `study.toml`, `brief.md`, `contract.md`, `walkthrough.md`, `decisions.md`,
`verdict.md`, module headers (`lint.headers`), cell sidecars, and `results/records.jsonl`, and
writes:

- **`dossier.md` (and `.html` with `--html`):** the ~1-page brief (header, gates, health,
  Trade-off table, question summaries, *What was not shown*).
- **`audit.md` (and `.html`):** the complete lookup audit behind every figure in `dossier.md`.
- **`dossier-tradeoff.svg`:** self-contained SVG trade-off plot (emitted whenever a task
  metric pairs with a cost or behaviour ratio over ≥2 points).

`dossier.md` ends with an HTML comment (hidden where Markdown is rendered) holding the sha256
of each input as found when the run started: `results/records.jsonl`, `verdict.md`,
`brief.md`, `contract.md`, `decisions.md`, `study.toml` (`missing` for an absent one; line
endings normalised, so a `core.autocrlf` checkout reads the same). `asp next` compares it
with the files as they are to say whether the dossier is current, the same in a fresh or
shallow clone or a study inside a larger repository, and names the inputs that differ. The
check is exact over the inputs it lists only: the dossier also reads `model/config.py`
(parameter defaults) and the module headers, which it does not cover. The same inputs give
the same bytes. `asp dossier --stdout` prints no fingerprint, so a file written from it is
judged like a dossier without one: by file times, which a checkout scrambles; so is a
dossier written before the line existed, or one whose line was changed (an older line that
lacks an input reads stale). Regenerate it once with `asp dossier`.

With `--public`, generation fails if `study.toml` or any active record has `visibility =
"private"`.

## 1. How the Trade-off table (`dossier.tradeoff`) is built

- **Rows:** Baseline row first, followed by canonical candidate design points taken from the
  contract's evidence plan (`K = 704, 1056, 1408` at fixed parameters such as `N_IN = 5632`),
  or — when the plan lists no grid — the parameter swept across the most records. A
  parameter the records vary that neither the rows nor a declaration hold is held at the
  study's own value (`model/config.py` with `derive()`), else at the value most records
  have; the line under the table says where each held value came from (`study.toml
  [dossier] fixed`, the evidence plan, `model/config.py`, most records). A parameter the
  axes or a declared value decide (a width derived from a declared one) is not held apart,
  and when no record sits at every held value (the config moved to a point not run yet)
  every cell shows the recorded point nearest the config (at every declared or planned
  value, agreeing with the most config values), and the line names the values that moved;
  this holds on every path (declared axes, evidence plan, swept parameter). Before 2026-11-27,
  with `axes = []` and no `fixed`, a cell took whichever parameter set ran last (a
  comparison point). A note under the table says how the synthesis cells' ports were timed
  (`untimed`, or the delays), and a cost range over a timed and an untimed run gives the two
  numbers with their timing, never one range "over 2 points". A harness's traffic modes (stream `source`,
  `consumer` and their knobs: `harness.stream.records.TRAFFIC_PARAMS`) are the workload a
  point is measured under, never the swept parameter; where they vary they are held at the
  full-rate defaults (`source = full`, `consumer = sink`). A plan that names their points
  still chooses them. A swept parameter whose rows cite the same records in every column
  (the columns' records do not state it, as a cost estimate states no frame length) is no
  design axis: the table is built without it, down to one design point.
- **Plan points and the question's metrics:** an evidence-plan entry's `NAME = V` points
  choose the rows only where a record carrying one of the entry's metrics states `NAME`;
  the others are named under the table. With `[baseline] match` the table is the matched
  comparison (`dossier.match`; `docs/contracts/study.md`, Baselines).
- **An entry's metrics:** the backticked names of its `metrics ...` clause (the
  study-contract skill's form, read the same way by `asp next`); an entry without that
  clause names as metrics only its backticked words that are metric names (carried by a
  record, or emitted by the tools): a module, unit or file in backticks is not one. An
  entry the dossier cannot read against the records (a `Q<n>` line not in the form
  `Q<n>: <link> at `<tier>``, no link word, or a metrics clause no record of its link
  carries) is shown as *plan entry unreadable* with the reason, never as "no evidence yet".
- **Units included:** Only the study's top module, parameterisations `<top>_*`, or `replay`
  scopes (`replay_datapath`, `replay_core`) hosting the study's cell (plus library/harness
  baselines). Submodule records appear in `audit.md`.
- **Columns:** Up to 10 headline columns ordered by group (at most 1 task metric, 5 FPGA
  cost, 2 ASAP7 cost, 3 behaviour, 2 projection), each drawn strictly from its own `link` at
  the highest available tier (measured before estimated; routed before synthesized before
  estimated) and at `[target] clk_mhz`. `SCOPE` (`cell`, `datapath`, `core`) and memory
  preset (`params.memory`) split columns rather than pooling. Constant columns across all rows
  (e.g. `DSP = 0`) collapse into a footnote under the table.
- **Cells & ratios:** Formatted value plus ratio/delta against the paired baseline
  (`results.vs_baseline`, falling back to a compatible single-value baseline row at the same
  tier), annotated with provenance marks (`~`, `‡`, `✗`, `†`, `°`, `≠`, `·`; defined in
  [`docs/reading-a-dossier.md`](reading-a-dossier.md)).

## 2. Presentation rules (`dossier.present`)

| Metric | Header | Unit | Group | Better | Baseline comparison | Scale |
|---|---|---|---|---|---|---|
| `ppl` | Perplexity | — | task | lower | `%` change | ×1 |
| `accuracy` | Accuracy | `%` | task | higher | percentage-point delta | ×100 |
| `mred` / `error_rate` | Mean rel. error / Error rate | `%` | task | lower | none | ×100 |
| `med` | Mean error distance | `lsb` | task | lower | none | ×1 |
| `lut`, `ff`, `bram_tiles`, `dsp` | LUT, FF, BRAM, DSP | — | FPGA cost | lower | `candidate ÷ baseline` (`×`) | ×1 |
| `wns_ns` | WNS | `ns` | FPGA cost | higher | none (signed) | ×1 |
| `area_um2` | Area | `µm²` | ASAP7 cost | lower | `×` | ×1 |
| `power_dyn_w` | Dyn. power | `mW` | ASAP7 cost (or FPGA if no ASIC) | lower | `×` | ×1000 |
| `fmax_mhz` | fmax | `MHz` | ASAP7 cost | higher | `×` | ×1 |
| `port_efficiency` | Port efficiency | `%` | behaviour | higher | `×` | ×100 |
| `cycles_per_elem`, `latency_cycles`, `cycles`, `time_us` | Cycles / elem, Latency, Cycles, Time | `cycles`, `µs` | behaviour | lower | `×` | ×1 |
| `bytes_read` / `gbps` | Bytes read / Bandwidth | — / `GB/s` | behaviour | lower / higher | `×` | ×1 |
| `speedup`, `end_to_end_speedup` | Unit / End-to-end speedup, projected | `×` | projection | higher | none (already a ratio) | ×1 |

Formatting: integer counts use thousands separators (`2,249`); floats use 4 significant
digits (`26.28`); ratios use 2 decimals ≥1 (`×1.49`) and 3 significant digits <1 (`×0.125`);
percent deltas use 1 decimal (`+77.2 %`) or 2 decimals below 1 % (`+0.15 %`).

## 3. Sections of `audit.md`

1. **Questions in full (`#q1`, ...):** plan status, per-metric/scope/variant record breakdown
   citing record IDs, and the author's verbatim `## Answer: Q<n>` from `verdict.md` /
   `decisions.md` (flagging uncited, retracted, or ambiguous IDs).
2. **Function & Accuracy:** `sim_rtl`, `sim_gate`, `asp mutate` testbench campaigns, and
   `eval` accuracy tables.
3. **Cost:** FPGA and ASAP7 tables (tables >8 rows with repeated modules show a per-module
   range summary above a `<details>` full table).
4. **Behaviour against the baseline:** paired harness tables per memory preset.
5. **Projection:** per-model assumptions, provisional spot warnings, harness-difference
   checklists, and `compare_tiers` checks against hardware where applicable.
6. **Tier fidelity:** `low / high` ratios split by metric, tier pair, scope, workload, and
   `params.memory` (never pooling distinct memory models); the two records of a pair
   measured one revision of the design (`staleness.revisions`: both still describe HEAD,
   or the same design under `hw/` at their two commits); the points left unpaired for
   that are counted under the table.
7. **Hardware walkthrough index:** module headers, golden functions, walkthrough sections,
   and live `asp lint` status.
8. **Waivers and open assumptions** (`[style] waivers` and *provisional* contract items).
9. **What was not done** (mechanically derived, never hand-written).
10. **Record health (`#health`):** uncited failed runs, stale records (*Staleness* below),
    records without a commit, dirty-tree records (the study's tree, an engine run's unit
    study, the injector's), records made off the framework pin, card runs whose identity
    is UNVERIFIED (in no table cell), engine runs imported as this design whose files
    changed since, cited negative runs, and retracted/superseded counts (every superseded
    failed run is listed). The brief's health line counts every failed run, cited or not.
11. **Decisions on record & complete record list (`#r-<id>`).**

## 4. Staleness summary (`agentsparse.dossier.staleness`)

Full contract rules live in [`docs/contracts/results.md`](contracts/results.md) (*Staleness*).
In short, a record is marked stale (`†`) only when an input its tier actually consumed changed
semantically between `source.commit` and `HEAD`:

- Derived parameter values at the record's `params` (`model/config.py` + `spec.json`);
- Tier-relevant `study.toml` keys (`[target]`, `[harness]`, `[baseline]`);
- Reachable HDL files, sidecars, twins, constraints, testbenches (`sim_rtl`/`sim_gate`), or
  golden tests (`model`);
- Upstream `record:<id>` dependencies for `projection` records.
- Package HDL the run used (`source.package_sources`, records since 2026-11-23): a harness
  shell or library cell whose digest changed in the installed package.
- The linear law (`quant.law`), compared as each end means it: a fixed-point spec without
  a law meant `div` for a record made before 2026-11-24 11:51 (`staleness.LAW_DEFAULT_SINCE`)
  and means `vllm` now; an injector-made record ran the law its result document names
  (`injector.shared_spec.law`, absent = `div`). A difference is input `quant.law`, kind
  "old law: ran under 'div' (...), ... now means 'vllm'"; writing the law a record ran into
  its spec stales nothing.
- The unit an engine in the loop ran: a model-run record (`params.engine`) is stale when
  an engine-run record of the same document ran another revision or is stale.
- `model/config.py` outside `PARAMS` and `derive` (a constant or helper the study's Python
  imports).

Records of HEAD are checked as well (a cited record retracted or superseded, package HDL,
the unit that ran and the law need no diff); a record without `source.commit` cannot be
compared and is reported as such. Comment-only, whitespace, docstring, and import-order
(`ruff --fix`) edits do **not** stale records (a comment that is a synthesis or
simulation directive, `// synopsys translate_off`, `/* verilator public */`, is code),
nor does adding unrelated modules or `[baseline]` to `study.toml`. The brief's
health line splits the stale count by cause (`staleness.cause`: source file, parameters
or settings, the linear law ("old law"), cited record).

## 5. Declared in `study.toml` (`[dossier]`, `agentsparse.dossier.declared`)

The trade-off rows of section 1 are inferred from the contract's evidence plan, which
works on a one-knob study and fails on a study of several phases or units (a parameter
of the capture, such as `call`, becomes the row axis and one LUT figure is printed once
per call). A study can say instead what its tables are:

```toml
[dossier]
axes       = []                          # row parameters ([] = one design point; at most 2)
replicates = ["call", "frame"]           # replicates of the workload: never a row
units      = ["op_spa"]                  # the units the table is about (default [study] units)
fixed      = { LANES = 32, G = 4 }       # held: a record stating another value is left out
links      = ["function", "cost", "behaviour"]   # the links the columns read

[[dossier.tables]]                       # a table of records, one row per point
title     = "Perplexity against bytes read per token per KV head"
link      = "accuracy"
metrics   = ["bytes_per_token_kv_head", "ppl"]   # columns; the first orders the rows
rows      = ["mode", "block", "tiers"]   # the parameters naming a row
where     = { gqa = "shared" }           # only candidates at these values
without   = ["softmax"]                  # only candidates not stating these
replicates = ["seed"]                    # averaged within a row (n shown)
match     = "bytes_per_token_kv_head"    # each row against the baseline nearest in it
max_rows  = 30                           # the brief shows 30; the audit shows every row
baselines = [{ label = "dense attention", variant = "dense" },
             { label = "uniform 8-bit pages", params = { mode = "page", tiers = "8:16" } }]
```

A baseline entry picks records by `variant` and/or `params` (and the `where`/`without`
filters); a record with `role: baseline` is a baseline row whatever its parameters.
Every row lists its records. No record reads `[dossier]`, so editing it stales nothing.
A row is one tier and one kind of number (*amended 2026-11-24*): when a table's records
span several tiers, or estimates and measurements, or an `asp fit` record (the whole
kernel), each kind is a row of its own, its tier in the label (`CODE_LANES = 8 ·
\`est_hls\` (estimated)`); a mean never mixes an estimate with a measurement. The default
trade-off table likewise: a column keeps the measurements of its tier and leaves that
tier's estimates out of its cells, its baseline and any range; `asp fit` records are never
a unit's cost (they are named under the table); a folded line keeps the word
*estimated*; and an hls ratio is marked `≠` only when the design differs (the study's own
C++ and directives, `tools.hls_design_sha256` and `hls_directives_sha256`), not for the
generated RTL and point header every baseline point has another digest of
(`tradeoff.HLS_POINT_DIGESTS`).

Two guards apply to every dossier, declared or not:

- **No host paths.** An absolute path (`/data/...`, `/home/...`) in either document is
  printed relative to the study when it is inside it, else as `…/<last two components>`.
- **A verdict number is checked against the record it cites.** In an author's answer, a
  number with a unit word (`102,222 LUT`, `52,048 FF`, `196 DSP`, `4 BRAM`,
  `WNS +0.165 ns`) belongs to the citation right after it, else the nearest one before it
  in the sentence. It must be that record's number, and that record must be the active
  one at its point (the newest ok record of the same unit, tier, link, role, variant and
  parameters); otherwise the answer carries a warning naming the active record's number.
  A failed run cited as a negative result is checked against its own number only.

`audit.md` is generated and large (2.7 MB on a study with 4,700 records): it is not
committed (the template's `.gitignore` lists it; `asp dossier` notes a study that still
tracks it).

**The commit a dossier names** is the last commit that changed the study, the generated
reports (`dossier.md`, `audit.md`, their HTML and figure, `design.html`) aside: committing
the dossier does not change it, so a committed dossier regenerated is unchanged until a
source, a record or a document changes. (The audit's record health still checks each
record's commit against `HEAD`.)

**A stream unit and its baseline that move a different volume** per input beat (a reducer
against `st_passthrough`'s re-cut) are not compared like for like: the questions' answers,
the audit's question section and its behaviour-against-baseline table say so, with output
beats and cycles per input beat, pairing each candidate with the baseline at the same
params (harness contract, stream, "Baseline"). Nothing is added when the volumes match.

*(Developer note: `tests/fixtures/dossier/` holds the synthetic end-to-end fixture; regenerate
with `make_fixture.py` and `ASP_UPDATE_GOLDEN=1 pytest tests/test_dossier.py`.)*
