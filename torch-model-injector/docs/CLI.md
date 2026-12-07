# `tmi` command reference

All subcommands accept `--json` where output is structured. Specs are JSON
strings, `@path/to/spec.json`, or a plain path. Exit status is non-zero on any
validation failure.

Every subcommand takes `--policy-path DIR_OR_FILE` (repeatable): a `.py` file,
or every `*.py` of a directory (files starting with `_` or `test_` skipped; a
directory with `__init__.py` is imported as a package), is imported before
policy lookup and its `Policy` subclasses are registered. `TMI_POLICY_PATH`
(`os.pathsep`-separated) does the same globally.

## `tmi policies [-v] [--json]`

Lists registered policies: name, kind (`module` or `attention`), summary, and
config fields with types and defaults derived from each constructor signature.
`-v` prints the full docstring.

## `tmi targets MODEL [--spec SPEC] [--json]`

Builds `MODEL` on the meta device (structure only, no weights, no GPU) and
lists candidate targets: every `nn.Linear` grouped by name suffix with shapes,
and every attention module with heads / KV heads / head dim. With `--spec`,
shows which names each clause matches (first match wins; unmatched clauses exit
with code `1`).

## `tmi tasks [--kind module|attention] [--json]`

Prints the curated task table: what each task measures, which policy kinds it
suits, how to state its regime, suggested flags, and optional package
requirements. Any lm-eval task name works with `tmi eval`.

## `tmi validate SPEC [--model MODEL] [--run] [--json]`

Parses `SPEC`, resolves each policy, and instantiates its config offline. With
`--model`, also checks target matching as `tmi targets --spec` does.

With `--run`, each attention clause whose policy states traffic invariants
(`block_topk_attention`, `scaled_page_attention`) runs on seeded synthetic operands
(CPU, no model loaded; 200 positions, heads 8/2 at head dim 64 and 6/2 at 128) at its
config and at its dense setting, and its own invariants are checked: per-operand
bytes sum to the total (keys, values, metadata, value scales), every page read is a
request of at most 512 bytes (scaled pages), and at the dense setting the ratio
against the dense reference is exactly its dense value (1.0; against the GQA-shared
read, the fetch heads per KV head). A runtime backend (`fake`, `sim`, `card`) is
checked as its in-process golden model. Problems print as `error:` lines and exit 1.
Policies without invariants print "traffic not checked". The operands are random:
this checks bookkeeping, not accuracy.

## `tmi eval`

```
tmi eval -m MODEL -t TASK[,TASK...] [--baseline] [--spec S]... [--label L]...
         [--limit N] [--max-length N] [--metadata JSON]
         [--include-path DIR]... [--chat-template] [--log-samples]
         [--device D] [--dtype T] [--batch-size B] [--softmax-dtype float32|float64|model]
         [--cell-target GLOB]... [--cell-mode auto|table|gather|direct|correction|bitslice]
         [--cell-netlist PATH] [--reference-spec SPEC_JSON]
         [--check-rows N] [--stream-stats]
         [--columns C,...|all] [-o FILE | --output-dir DIR] [--dry-run] [--json]
```

Loads `MODEL` once (eager attention) and runs the baseline (when `--baseline`
or when no `--spec` is given) followed by each `--spec`, injecting before and
restoring after every run. Specs and tasks are validated before the model
loads; `--dry-run` stops there and prints the plan. Results write to
`DIR/<label>.json` (or `-o FILE` for a single run) and print a comparison table.

- **Defaults:** `--device cuda:0`, `--dtype bfloat16`, `--batch-size auto`,
  `--softmax-dtype float32`, no `--limit`, no `--max-length` (native context).
- **Regime flags:** `--max-length` caps context (recorded in `_run_meta`);
  `--metadata` passes JSON to lm-eval's task manager.
- **Prompt protocol and per-example output:** `--chat-template` prompts through the
  model's chat template (lm-eval's `apply_chat_template`; for an instruction-tuned model
  generation then ends at its end-of-turn token: LongBench's protocol for such models);
  recorded as `_run_meta.chat_template` and `:chat` in the record workload, so documents of
  the two protocols never pair. `--include-path DIR` (repeatable) adds a directory of
  out-of-tree lm-eval task YAML files. `--log-samples` writes every example's output and
  scores beside each document as `<stem>.samples.jsonl` (long document fields such as the
  context left out), for paired statistics over examples. All three are off by default:
  a default run calls lm-eval exactly as before.
- **Scoring precision:** `--softmax-dtype float32` (default) computes
  `log_softmax` and per-window log-probability sums in float32; `model` uses the
  model dtype (only for reproducing older bf16-grid documents; see
  `docs/EVAL_PROTOCOL.md`).

### Fixed-point & hardware-in-the-loop path

One `--spec` may be a *shared specification* (a JSON object with `format` and
no `policy`):

```json
{"format": 1,
 "params": {"K": 704, "N_IN": 5632},
 "quant": {"input":  {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"},
           "weight": {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}},
 "arithmetic": {"cell": "exact"}}
```

It applies to every policy spec of the invocation (never the float baseline):

- **`params`:** Fills matching policy config fields case-insensitively (`K` → `k`);
  conflicting values raise an error and unmatched names (`N_IN`) are ignored.
- **`quant`:** Quantizes activations at target entry (`int2`..`int16`,
  `per_row_absmax` or `per_tensor_absmax`, symmetric round-half-to-even) and
  accumulates integer products before dequantizing in float32. Inject `identity`
  to evaluate the dense quantized baseline. `quant.law` names the linear law:
  `"vllm"` (the default since 2026-11-24, the published W8A8 checkpoint's reference
  runtime, `docs/W8A8_CHECKPOINT.md`): input codes `x * fl32(qmax/absmax)` (one
  reciprocal per token, a multiply per element), output `s_x * fl32(s_w * fl32(acc))`;
  `"div"` (the law before, kept so its documents and records can be reproduced; a spec
  file without `quant.law` is read as `"vllm"` with a `LawNotStated` warning, since one
  written before 2026-11-24 meant `"div"`):
  codes `x / s_x`, output `fl32(acc) * fl32(s_x * s_w)`. Weights quantized from float
  are divided under both. The record's `variant` names any law but `div`
  (`identity+fxp-int8row.vllm+exact`; `div` keeps the variants written before laws
  existed) and its `note` names the law always; a document without
  `injector.shared_spec.law` was computed with `div`.
- **`arithmetic.cell` & `--cell-netlist`:** Runs `"exact"`, a Python twin
  `"module:function"` with optional `arithmetic.params`, or a synthesized Yosys
  gate netlist (`--cell-netlist`, see `docs/NETLIST_EMULATION.md`). Execution
  internals (`table`, `correction`, `bitslice`, `gather`, `direct`, and per-call
  `--check-rows` verification) are detailed in `docs/STREAMING.md` and
  `docs/NETLIST_EMULATION.md`.
- **`unit_model` & backends (`golden`, `fake`, `sim`, `card`):** Streams every
  target's quantized vectors through a unit's golden model in process or through
  `agentsparse.runtime` (`frames_per_call`, `check: "sample" | "full"`,
  `sample_frames`); see `docs/STREAMING.md` §§2–4.
- **`--stream-stats`:** Writes `<label>.stream.json` with operand histograms,
  scale ranges, non-zero counts, and accumulator bit-width bounds.

*(Note: `tmi-eval` is a legacy alias kept for backwards compatibility; it
forwards to `tmi eval`.)*

### Evidence record fields (`record` and `records`)

Every result document carries `record` (`link: "accuracy"`, `tier: "eval"`) ready
for `asp results import`:

- **`role`:** `baseline` only for `identity` (or no policy) with exact products
  matching `--reference-spec` when given; any non-identity policy or approximate
  cell is `candidate`.
- **`variant`:** `<policy>[+fxp-<quant>+<cell>[@<targets>]]` (e.g.
  `identity+fxp-int8row.vllm+exact` under the default law; `identity+fxp-int8row+exact`
  under `div`). `--label` names the output file, not `variant`.
  `<policy>` is the policy name and its config, `key value` per field: a true
  boolean reads `key`, a false one `no<key>`, a list its items joined by `_`
  (`block_topk_attention-modepage-sink_block`). The same rule names a run's file
  when no `--label` is given. Documents written before 2026-11-21 dropped true
  booleans and lists from both: their
  `variant` cannot tell `sink_block: true` from its absence (read `params`), and
  a re-run of the same spec now gets a different `variant` and file name. Old
  documents keep their labels; they are not rewritten.
- **`params`:** Policy config + shared `params` + `arithmetic.params`.
  Where a policy's frames ran is not a design point: the backend keys
  (`backend`, `backend_options`, `check`, ... of `unit_model`) and a policy's
  `engine` table (`scaled_page_attention` on a study unit through the operator
  runtime) stay out of `params` and `variant`; the engine table is in `tools`
  (`engine`, compact JSON, and `engine_backend`), so one design run on two
  bitstreams is one design point with two runs. Documents written before
  2026-11-24 carry the `engine` table in both
  `params` and `variant`; they are not rewritten and import as written.
- **`workload`:** `<model>:<tasks>:limit=<n>:max_length=<n>[:logprob=float32]`.
- **`metrics`:** task metrics, `ppl`/`accuracy`, `density`/`bytes_read` (module
  policies), and every stat the policy declares in `Policy.record_stats` with its
  unit, read from the summary's `total_` (a count), `max_` (a worst case) or
  `mean_`. `block_topk_attention` carries its traffic (`kv_bytes_per_token_kv_head`,
  `transfer_ratio`, `transfer_ratio_vs_shared_dense`, bytes per fetch by operand) and
  sizing maxima; `unit_model` its `saturated`, `acc_hwm_max`, `acc_bound_max`.
- **`tools`:** package versions, plus `torch_model_injector_commit` and
  `torch_model_injector_dirty` (`"true"`/`"false"`): the injector checkout when the
  process started, i.e. the code that ran: the git work tree holding the package
  directory, the injector's own repository or one holding it as a directory (the public
  single repository), with the dirty flag over the injector's directory only. Outside
  git, or in a repository that does not track the package, both are `null` (no commit
  in `tools`) and nothing is printed. The same pair is in `_run_meta`
  (`torch_model_injector_dirty` a boolean); when the checkout moved during the run,
  `_run_meta` also has `torch_model_injector_commit_at_end` and
  `torch_model_injector_dirty_at_end`. Documents written before 2026-11-21 read the
  commit when the document was written and carry `<commit>+dirty` in
  `_run_meta.torch_model_injector_commit` instead of a flag, and no commit in `tools`.
  When agentsparse is importable, `_run_meta.agentsparse` and `agentsparse_at_end` name
  the hardware framework at the run's start and end, in its record writer's form
  (`0.2.0.dev0+abc1234`, `.dirty` for a modified checkout); agentsparse's import of the
  document records it as `tools.framework_ran`. Documents before 2026-11-24 have neither.
  Each policy path the process loaded (`--policy-path`, `TMI_POLICY_PATH`) is in
  `_run_meta.policy_paths`: `path`, `sha256` (over every `*.py`'s relative name and
  bytes), `files`, `git` (`tracked`, `untracked`: a copy inside a repository that does not
  track it, or `none`), `commit` and `dirty` (only when tracked; a file the commit does
  not hold counts as dirty), read when the path was loaded, and `sha256_at_end` when its
  files changed during the run; `tools` carries `policy_path_sha256`, `_commit`, `_dirty`
  and `_git` (`;` between paths). Documents before 2026-11-25 have none.
- **`records`:** Added on `sim` and `card` runs as `[record, function_record]`,
  pairing the `eval` accuracy record with a `sim_rtl` or `fpga` `function`
  record (`vectors`, `frames_checked`, `words_checked`, `mismatches`, `bit_exact`,
  `wall_*_us`).

## `tmi sweep SPECS_DIR --out DIR [--lanes N] [--baseline] [--dry-run] [--json] -- EVAL_ARGS`

Runs every `SPECS_DIR/<name>.json` (a policy spec) as `tmi eval ... --spec @<file>
--label <name>`, writing `DIR/<name>.json`. The specs (sorted by name) are dealt
round-robin to `--lanes` processes; each lane is one `tmi eval` over its specs, so it
loads the model once. Everything after `--` goes to every lane (`-m`, `-t`, `--limit`,
`--max-length`, `--device`, a shared `--spec spec.json`, `--reference-spec`, ...);
`--out`, `--label`, `--baseline` and `--dry-run` belong to the sweep. `--baseline`
makes lane 0 also run the no-policy baseline (`DIR/baseline.json`).

- **Resume.** A spec whose document exists and is complete (it parses and has
  `results` and `record`) is skipped; run the same command again to resume. A document
  cut short is run again.
- **Checks first.** Every spec file is parsed and validated before any lane starts.
- **Progress.** One line per finished spec (`sweep: lane 1 finished <name> (3/10): <the
  run's result line>`); each lane's whole output goes to `DIR/logs/lane<i>.log`.
- **A lane that dies** is reported as `error: sweep lane <i> exited with code <c> while
  running <name>; log <path>`; the other lanes run to their end and the sweep exits 1.
  Its finished documents stay; the next run resumes from them.
- Lanes share the device given in the eval arguments; there is no cross-process GPU
  limit beyond `--lanes` (a study's `run.sh` lane scripts keep working).

Example: `tmi sweep specs/ --out main/ --lanes 3 --baseline -- -m
meta-llama/Llama-3.2-3B -t wikitext --limit 8 --max-length 2048 --batch-size 1`.

## `tmi emu`

```
tmi emu NETLIST.json [--twin MODULE:FN] [--mode auto|table|correction|bitslice]
        [--samples N] [--bench ROWS,IN,OUT] [--json]
```

Loads a Yosys gate netlist of a combinational cell, checks equivalence against
`--twin` when given (exhaustive up to 16 input bits, sampled above), and
optionally benchmarks GPU throughput (`docs/NETLIST_EMULATION.md`).

## `tmi capture`

```
tmi capture -m MODEL --target GLOB [--target GLOB]... --samples N -o DIR
            [--policy SPEC] [--spec spec.json] [--weight-rows R] [--max-mb 256]
            [-t TASK --limit 8 | --text-file F] [--max-length 2048] [--seed 0]
            [--device D] [--dtype T] [--cell-target GLOB]... [--cell-mode M] [--json]
```

Captures real activations and weights for hardware testbenches (`DIR/<module>.npz`
and `DIR/<module>.capture.json`, bridge contract): float `input`, `weight`,
`bias`, `output`, `position`, policy extras (`selected`), and — when `--spec`
carries `quant` — `input_int`, `input_scale`, `weight_int`, `weight_scale`, and
exact `output_int`; under law `vllm` also `input_inverse` (the reciprocal
`fl32(qmax / absmax)` the input codes were made with, one per sample: a per-tensor
scale does not give it back exactly). Manifest format 2 (since 2026-11-24; format 1 is
the same without `input_inverse`). Refuses captures exceeding `--max-mb`.

## `tmi approx-check`

```
tmi approx-check -m MODEL --out DIR [--ops rsqrt_fx,silu_asp,actrecip_fx]
                 [--sequences 16] [--seq-len 1024] [--device cuda:0]
                 [--second-mark [--min-greedy 0.970] [--max-last-layer 0.068]]
```

Clean model against the same model with one operation replaced by its hardware
definition (`docs/APPROX_CHECK.md`); one `<model>__<op>.json` per operation. Needs
`agentsparse` on `PYTHONPATH` (the integer goldens). `--second-mark` adds the optional
greedy-agreement and last-layer thresholds to the mean log-likelihood mark.

## `tmi compare DOC... [--baseline PATH|LABEL] [--columns C,...|all] [--json]`

Prints a Markdown comparison table across result documents: task metrics with
deltas against the baseline, policy headline/summary stats, context cap, and
attention backend.

**Which document is the baseline.** `--baseline` names it by path or label. Without it
the baseline is the document labelled `baseline` (what `tmi eval --baseline` writes), else
the only document run without a policy or shared spec, else the first document given (the
order of a shell glob, so name it when in doubt). The choice and its reason go to stderr
(`tmi compare: baseline <label> (<path>; <reason>)`) and into the JSON as `baseline`,
`baseline_path` and `baseline_reason`.

**Warnings.** When the documents come from different models, or differ in scoring
precision (`_run_meta.softmax_dtype`; a document without it was scored in the model
dtype), context length (`max_length`), document limit (`limit`) or model dtype (`dtype`),
the table ends with a warning per difference and the same lines go to stderr (JSON:
`warnings`). Such deltas mix the policy's effect with the setting's: rerun the baseline
the same way.

| Column | Summary key | Meaning |
|---|---|---|
| `transfer` | `mean_transfer_ratio` | Estimated KV bytes read / dense, whole run |
| `transfer (sparse rows)` | `mean_transfer_ratio_sparse_rows` | Same over sparsely attended query rows only |
| `alpha` | `mean_alpha` | Approximate-softmax mass retained by selected positions |
| `weight sparsity` | `mean_achieved_weight_sparsity` | Fraction of zeroed weights (module policies) |
| `act. density` | `mean_achieved_activation_density` | Fraction of nonzero activations (module policies) |
| `attended pos` / `(sparse rows)` | `mean_attended_positions[_sparse_rows]` | Mean causal positions attended |
| `kv len` | `mean_kv_length` | Cache length per attention call |
| `chan mass` / `top-r hit` | `mean_channel_mass` / `mean_topr_hit` | Share of `‖q‖₁` / top-`r` channels in hardware-friendly SparQ groups |
| `chan overlap` / `pos overlap` | `mean_channel_overlap` / `mean_position_overlap` | Overlap with previous token's selection in hardware-friendly SparQ |
| `hw B/pos` / `hw req/row` | `mean_hw_bytes_per_position` / `mean_hw_requests_per_row` | Bytes/pos and memory requests/row under SparQ cache `layout` |
| `columns read` / `weight bytes read` | `mean_columns_read` / `total_weight_bytes_read` | Columns per vector and total weight bytes (`topk_activation`) |
| `max_len` / `attn` | `_run_meta.max_length` / `attn_implementation` | Context cap and attention backend |

## `tmi new-policy NAME [--kind module|attention] [--dir PKG] [--test-dir DIR] [--force]`

Generates a `Policy` subclass and unit-test stub from a template (`--dir` writes
an out-of-tree policy loadable via `--policy-path DIR` with zero install).

## `tmi calibrate` & `tmi hwcost` (hardware-friendly SparQ selection)

Both are SparQ study commands from the plugin tree: they appear only with
`--policy-path studies/tmi_studies` (or `TMI_POLICY_PATH`).

- **`tmi calibrate -m MODEL -o FILE [--r 32] [--docs 16] [--max-length 4096] [--pairs] ...`:**
  Profiles SparQ step-1 channel selection frequency on held-out calibration text
  (wikitext-2 train by default) and writes a per-(layer, KV head) channel
  permutation (`"perm": "FILE"`, `--pairs` preserving rotary-embedding pairs).
- **`tmi hwcost [--points FILE] [--results DIR] [--n 4096] [--layouts 0,1,2,3] [--json]`:**
  Evaluates the analytic bytes-and-requests model (`tmi_studies.hwcost`, the plugin tree `studies/tmi_studies`)
  across SparQ cache layouts; all modeled latencies are marked as estimates.

## Result document schema

Validated against `docs/schemas/result.schema.json` (`schema_version: 1`):
`results` (lm-eval metrics), `task_info`, `injector` (`spec`, `injected_targets`,
`per_target`, `summary`, `shared_spec`), `record` (and `records` on `sim`/`card`
runs), and `_run_meta` (model, regime, seeds, elapsed time, git commit, software
and GPU versions). `_run_meta.host` is `unrecorded` unless the run was started with
`TMI_RECORD_HOST=1`, which stamps the machine's host name (always stamped before
2026-11-24); documents of either kind load the same.

**Paths** (`torch_model_injector/docpaths.py`, since 2026-12-02). A document written in
a study names the files it cites without the machine's directories: its own fields
(`shared_spec.path`, `reference_spec.path`, `stream_stats`, `backend_artifact`,
`_run_meta.policy_paths[].path`) relative to the document's directory, and its record
blocks (`record`, `records`: `artifacts` and the paths quoted in `note`) relative to the
study root, which is how agentsparse's `asp results import` reads a record's artifacts.
Capture manifests name `spec.path` and `source.text_file` relative to the manifest's
directory. Outside a study, the work tree holding the document (git) stands in for the
study for the fields; record blocks keep absolute paths there. A path stays absolute
where nothing else means anything: a file outside the document's study or work tree (a
spec in another checkout, a checkpoint, `cell_netlist.manifest`,
`_run_meta.compressed_checkpoint`, `include_path`, `output_fallback`), and every path of
a document written outside any study or git work tree. A reader resolves a relative path
against the document's directory (`docpaths.resolve`; agentsparse's readers use
`bridge.docpaths.named_path`, the same rule); documents written before are all absolute
and load as they are. A document that cannot be written where asked lands in the working
directory and names its paths from there. A document you publish from outside a study therefore
still carries your directories in those paths.

**Study commit.** When the run evaluates a study (the one holding the shared spec, a
spec reached through a symbolic link counting for the study it really lies in; else the
working directory's: a `study.toml` at or above it that git tracks; a study in an
ignored or untracked directory of a larger repository has none),
`_run_meta.study_commit` names its short commit as the run began, `study_path` the
study's directory inside its repository (`.` when the study is the repository: the
import tells two studies of one repository apart by it), and
`_run_meta.study_dirty` whether a study source differed from it, by agentsparse's own
rule (`results.records.source` and `during`: prose, `results/`, `build/` and
housekeeping files are no sources; an untracked source counts; a source edited or
committed during the run counts). Without agentsparse importable `study_dirty` is left
out (unknown). agentsparse's import takes the record's `source` from these; documents
before 2026-12-02 and runs outside a study have neither.
