# Algorithm bridge contract

Version 1.1. Its history is at the foot of this file.

## Digest

*A reading aid, not contract text: the sections below are what the tools check, and
they win wherever this digest is shorter or differs.*

- **Connects the algorithm as evaluated on a model to the unit as built:** captured
  tensors, one shared specification (`spec.json`), and an agreement check.
- **Captures** are real inputs, weights and outputs of a target module recorded during a
  model run, so the hardware is exercised on real data ("Captured tensors"); an operator
  unit's frames have their own format (`docs/operator-frames.md`).
- **One `spec.json`, read by both sides,** holds everything the policy and the unit must
  agree on ("Shared specification").
- **Accuracy is of the integer design:** the injector's fixed-point path computes with the
  quantized tensors and the cell's or unit's golden model, so a reported accuracy is that
  of the design built ("Accuracy of the design actually built", "Unit golden model").
- **The agreement check** (`model/check_agreement.py`, run by `asp regress`) shows the
  unit's golden model and the policy select and compute the same thing on the same
  inputs, up to stated ties ("Agreement check").
- **Engine runs** (a policy's frames run on a unit) have their own records ("Engine runs").

Connects the algorithm as evaluated on a model (torch-model-injector) to the unit as built
(golden model, RTL, card). Three pieces: captured tensors, one shared specification, and an
agreement check.

An operator unit's frames (one frame of an attention unit: one decode
step of one KV head), with the reads each frame makes and its expected output, are captured
in the operator-level format `operator-frames` 1.0, specified in
[`docs/operator-frames.md`](../operator-frames.md) (`agentsparse.bridge.opframes`); the
captured tensors below are the `nn.Linear` form.

## Captured tensors

Real inputs, weights and outputs of a target module, recorded during a model run, so the
hardware is exercised on real data.

A capture is a pair of files:

- `<name>.npz` with arrays named by role: `input`, `weight`, `bias`, `output`; `position`
  (document and token index of each sample); policy extras such as `selected` (ascending
  column indices); and, when the capture was taken with a specification that has `quant`,
  `input_int`, `input_scale`, `weight_int`, `weight_scale` and `output_int` (the exact
  integer accumulator). `output_int` is the reference for bit-exact checks; `output` is in
  the model's dtype and only approximately equal. *Format 2* adds one
  optional per-sample float32 array, `input_inverse`: under the linear law `vllm`, the
  reciprocal `fl32(qmax / absmax)` the input codes were made with (one per sample; equal
  across the samples of one forward call for a per-tensor scale). Readers take formats 1
  and 2; a format-1 capture is a format-2 capture without `input_inverse`.
- `<name>.capture.json`:

```json
{
  "format": 2,
  "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
  "revision": "<hf commit or null>",
  "module": "model.layers.10.mlp.down_proj",
  "arrays": {"input": {"shape": [50, 5632], "dtype": "float32"},
             "weight": {"shape": [2048, 5632], "dtype": "float32"}},
  "samples": 50,
  "source": {"task": "wikitext", "limit": 8, "max_length": 2048},
  "policy": {"name": "topk_activation", "config": {"k": 704}},
  "tool": {"name": "torch-model-injector", "version": "0.2.0"}
}
```

`format`, `model`, `module`, `arrays` and `samples` are required. Further manifest keys:
`weight_rows`, `spec` (the specification the capture was taken with: path, `sha256`,
`numerics`), `source.seed`, `source.model_dtype`, `source.sampling`, and `derived` (below).
A capture taken with a policy active sees inputs already shaped by that policy in earlier
layers.

Injector side: `tmi capture --model M --target GLOB --samples N --out DIR [--spec FILE]`
records, for each matched module, the tensors entering it (before the policy acts), its
weights, and its output.

Hardware side: `agentsparse.bridge.load(path)` returns a validated `Capture` (`arrays`:
role -> array, `manifest`: the parsed `.capture.json`, `stem`, and the derived `samples`,
`n_in`, `rows`, `policy`). `path` is the manifest, the `.npz`, their common stem, or a
directory holding exactly one capture. Validation: every array the manifest lists is in the
`.npz` with that shape and dtype (and nothing else is), per-sample arrays have `samples`
rows, the integer arrays are integers, and `selected` holds ascending in-range column
indices. A `Capture` is not iterable: write `cap.arrays, cap.manifest`, never
`arrays, manifest = bridge.load(...)`; every consumer (`bridge.check`, `check_spec`,
`slice_capture`) takes the object. `bridge.quantize(cap.arrays, spec)` applies the shared
specification; golden-model tests and cocotb testbenches replay the quantized vectors.

**Replay options.** `asp regress --replay PATH [--replay-vectors N] [--replay-seed S]`
(environment: `ASP_REPLAY`, `ASP_REPLAY_VECTORS`, `ASP_REPLAY_SEED`). Sub-sampling is
seeded and keeps capture order; the record's `workload` names model, capture, count and
seed.

**Derived captures.** A sliced or otherwise derived capture (`asp bridge slice`,
`bridge.slice_capture`) carries a `derived` block in its manifest saying what was kept. A
slice drops the integer arrays and the policy reference, so its agreement step is a skip
unless a reference is recomputed.

**Commands.** `asp bridge info` (validate and summarise), `asp bridge check` (the capture
against `spec.json`, and bit-exact quantization), `asp bridge slice` (first columns and
rows into a new capture).

## Shared specification

One file, `spec.json` at the study root, read by both sides. It holds everything that must
agree between the policy and the unit:

```json
{
  "format": 1,
  "params": {"K": 704, "N_IN": 5632},
  "quant": {
    "input":  {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"},
    "weight": {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}
  },
  "arithmetic": {"cell": "exact"}
}
```

- **Keys.** `format` (1), `params`, `quant`, `arithmetic`; any other key is an error, as is
  an unknown key inside `quant` or `arithmetic`, because an ignored field would change the
  numbers silently. `bridge.spec` parses with the same rules and defaults as the
  injector's reader.
- **`params`.** `model/config.py` takes every `params` entry from `spec.json` when the file
  exists (an entry `config.PARAMS` does not define is an error), so a parameter shared with
  the policy has one source. The injector fills the policy configuration fields that
  `params` names (case-insensitively: `K` fills `k`).
- **`quant`** has exactly `input` and `weight`, each with `dtype` (`int2`..`int16`,
  default `int8`), `scheme` (`symmetric`) and `scale` (`per_row_absmax` or
  `per_tensor_absmax`, default `per_tensor_absmax`).
- **`arithmetic`** has `cell` (`"exact"`, the default and the injector's own exact path, or
  a twin `"module:function"`) and, optionally, `params`: an object of the cell's
  parameters at the run's point, passed to the twin as keywords
  (`{"cell": "my_cell:numerical", "params": {"K": 4}}` calls `numerical(a, b, K=4)`). Its
  keys are Python identifiers other than `a` and `b`, its values JSON scalars (string,
  finite number or boolean; not null), and it needs a `module:function` cell.
- **Two kinds of `--spec`.** The injector's `--spec FILE` accepts both this file and
  policy specifications. A file is the shared specification when it has `format` and has
  neither `policy` nor `clauses`. Given a shared specification, the injector takes the
  policy fields named in `params` from it, and `quant` / `arithmetic` select the
  fixed-point evaluation below.

**Quantization** (`symmetric`): `qmax = 2**(bits-1) - 1` (int8: +-127; -128 unused) and
`s = absmax / qmax` (`s = 1` where `absmax` is 0); the codes and the linear's output by the
**linear law**, `quant.law` (amended 2026-11-24: the injector's 8-bit law
follows the published W8A8 checkpoint's reference runtime, vLLM 0.8.4):

| `quant.law` | input codes | output of the linear | when |
|---|---|---|---|
| `vllm` (default) | `clamp(round_half_even(x * fl32(qmax / absmax)), -qmax, qmax)`: one reciprocal per vector, a multiply per element | `s_x * fl32(s_w * fl32(acc))`, rounded once to the model dtype | from 2026-11-24 |
| `div` | `clamp(round_half_even(x / s), -qmax, qmax)` | `fl32(acc) * fl32(s_x * s_w)` | every document, capture and record before 2026-11-24 |

Weight codes quantized from float weights are `clamp(round_half_even(w / s_w), -qmax,
qmax)` under both laws (a checkpoint's stored codes are taken as stored). The two laws
differ on rounding boundaries only (about 1e-5 of the input codes, by one) and by one
float32 rounding in the output; a unit that returns the integer `acc` is the same under
both, and only the input quantizer and the epilogue (wherever they are built) follow the
law. A capture records the law it was taken under (`spec.law` in its manifest; a capture
without it is `div`); `asp bridge check` reports a capture whose law is not the study's.
`per_row_absmax` on an input means one scale per input vector (per
token); on a weight, one scale per output row. `per_tensor_absmax` means one scale for the
whole array of one forward call; for inputs it is rarely what hardware does and costs
heavily in accuracy (TinyLlama dense: perplexity 14.87 per-row against 102.7 per-tensor),
so examples use per-row. A per-tensor scale cannot be recomputed from a capture (it spans
the whole array, not the sampled rows): `bridge.quantize` then takes the capture's own
scales (`scales=`); under `vllm` the reciprocal is then taken as `fl32(qmax / fl32(s *
qmax))`, which is the run's for about 99 % of int8 scales, so a format-1 per-tensor
capture can miss a code on a rounding boundary. A format-2 capture stores the run's
reciprocal (`input_inverse`); `bridge.check` uses it for a per-tensor input (and compares
it with the recomputed one for a per-row input), `bridge.quantize(..., inverses=)` and
`sharedspec.quantize_array(..., inverse=)` take it. `bridge.quantize` uses these same
definitions.

**Scale arithmetic.** `scale = absmax / qmax` is a float32 division, identical on every
device (the injector divides tensor by tensor; dividing a CUDA tensor by a Python int
multiplies by a rounded reciprocal instead and moves a few integers). `bridge.check`
recomputes a capture's integers and still recognises captures taken under the
reciprocal behaviour (`scale_rounding` `div` or `reciprocal`), and says which rule
reproduced them.

**Exactness.** An int8 dot product of length 5632 overflows float32's exact range; use
the injector's exact integer matmul or integer NumPy, never a single float32 matmul.

## Accuracy of the design actually built

A policy evaluated in floating point is not the hardware. The injector provides a
**fixed-point evaluation path**: when a specification is given, the target module computes
with the quantized tensors and, where named, the arithmetic cell's Python twin, so the
reported perplexity or accuracy is that of the integer design. Records from this path carry
`link: "accuracy"`, `tier: "eval"`, and name the specification file in `artifacts`.

**Cell signature.** `function(a, b, **params)` receives signed int64 arrays holding the
operand values (and the cell's parameters from `arithmetic.params` as keywords) and
returns the cell's output as signed int64. RTL cell ports are two's-complement `[W-1:0]`;
the cell's sidecar states signedness.

**Twin import, one convention** (the same as harness.md, "replay"): `arithmetic.cell` is
`"module:function"`, and `arithmetic.params` (optional) holds the cell's parameters at the
run's point. `module` is imported with the study's `model/` directory and the cell
sidecar's directory first on the import path: `cells.load` does that for the harness, and
`asp replay eval` sets `PYTHONPATH` the same way for the injector, so nobody sets it by
hand. The exact cell is `"exact"`.

**All layers by default.** A cell of at most 8x8 bits runs on every included target
through the injector's table path (`--cell-mode table`, chosen by the default `auto`; 64.8 s
for the approx-mul K = 6 cell on the 22 `down_proj` of TinyLlama), so `asp replay eval`
puts it on all of them unless `--layers` says otherwise. Only a cell wider than 8 bits (no
table: `--cell-mode direct`) may be too slow for a full model; then the path may apply to
a subset of layers and the record's `note` and `params.LAYERS` say which.

**Evaluation records.** Injector result documents carry a `record` block
(`link: accuracy`, `tier: eval`, metrics, params, artifacts). `asp results import FILE...`
turns those blocks into records in the study. *Amended 2026-11-25 (after a review):* the
record's `source` is the study commit the document names (`_run_meta.study_commit`, its
dirtiness `_run_meta.study_dirty` or a `+dirty` suffix), never the commit the study is at
when the import runs; a document that names none is recorded with `source.commit` and
`source.dirty` null (staleness: unknown, not fresh) and `tools.study_source = unknown`;
the study's state at the import is in `tools.imported_at_commit` / `imported_at_dirty`.
A block at the card tier whose tools name a simulator backend is refused. A `+dirty`
suffix wins over a false `study_dirty`; a commit named without its dirtiness is recorded
`dirty: null` with `tools.study_dirty = unknown`, and the dossier counts such records as
"dirtiness unknown", never as clean (`dossier.evidence.dirtiness_unknown`). `tmi eval`
writes `_run_meta.study_commit` (since 2026-12-02) when the run evaluates a study: the
study holding the shared spec (a spec reached through a symbolic link counts for the
study it really lies in), else the working directory's (a `study.toml` at or above it
that git tracks), read as the run begins; `study_path` names that study's directory
inside its repository (`.` for a study that is its repository); `study_dirty` is set by
this package's own rule (`results.records.source` and `during`) when agentsparse is
importable in the injector's process, and left out otherwise (dirtiness unknown).
Documents written before, and runs outside a study, name no study commit and import as
"commit cannot be checked". The import takes the named commit only when it can be shown
to be the importing study's: a commit this study's repository does not hold, or (with
`study_path`) another study's directory of the same repository, is recorded with
`source.commit` and `source.dirty` null, `tools.study_source = unknown` and
`tools.study_commit_refused` (also in the note) saying why, never as checkable and
current.
Paths in such a document: its record block names artifacts relative to the study root
holding the document, as an import reads them; its other fields relative to the
document's own directory; a file outside the study, or any path of a document written
outside a study or git work tree, stays absolute (documents before 2026-12-02: all
absolute). A capture manifest's `spec.path` is relative to the manifest's directory the
same way. Every reader of these names (`asp bridge check`, staleness's law check, `asp
replay eval`'s stream statistics, the packaged testbench scripts) resolves them through
one rule, `bridge.docpaths.named_path`: an absolute name as written, a relative one
against the document's own directory. A copy the import makes under `results/imported/`
keeps the relative names of the directory it was written in, which mean nothing beside
the copy (the copy stays byte for byte, so its SHA-256 still names it): its relative names
are not resolved, and a reader uses what it has without the file (the spec the record
cites, the document's copy of the spec's content). The reading rule adds no record field;
the refusal of a study commit above adds `tools.study_commit_refused` (version 1.1).

## Engine runs

A model run whose policy computes its frames on a study unit through the operator runtime
(`scaled_page_attention` with `engine={"backend": "card" | "fastsim" | "sim", ...}`) is
hardware (or RTL) evidence as well as an accuracy result. The document's `record` block
stays the accuracy record (`eval`, unchanged); `asp results import` adds, from the same
document (`agentsparse.bridge.engine_run`):

- **the run**: `link: function` at the backend's tier (`fpga` for the card, `sim_rtl` for
  `fastsim` and `sim`; the `golden` backend gives none), `role: candidate`, `unit` the
  unit's name. Metrics: `vectors` (frames sent), `frames_checked` (every frame is compared
  with the policy's integers; `golden_checked` those also compared with the golden model),
  `mismatches`, `bit_exact`, `backend_calls`, `frames`; `cycles` (the unit's busy cycles),
  `bytes_read` (beats the engine's port delivered) and `requests` **per frame**, the scale
  of the study's per-frame records (amended 2026-11-24: they were run totals), each also as
  `<name>_per_frame` and as the run's sum `<name>_total`; `beats_per_request`, `image_bytes` (KV images
  staged), `kernel_us` (the runtime's kernel time; never a single-call speed claim, AGENTS
  rule 7), and the document's model-quality metrics (`<task>_ll`, `ppl`, ...) beside them;
  no whole-model dense run exists, so it has no baseline: `tools.no_baseline` says why and
  `vs-baseline` lists that reason instead of a missing baseline (results.md);
- **the dense pairing**, when the run named `dense_layers`: the frames of those layers once
  more in the unit's dense mode (`DENSE = 1`, the study's `[baseline]`) as a `behaviour`
  **baseline** record (cycles, bytes, requests per frame and in total, kernel time, its
  sampled check: `ok` follows that sample), and the
  sparse run's counters on the same frames as the `behaviour` **candidate** (with
  `frames_checked` and, when the run had none, `mismatches` 0), at the same
  tier, params and workload (`<workload>:layers=<list>`), so `vs_baseline` and the dossier
  pair them. The baseline takes the study's `[baseline] variant` when it declares one.

`params` of these records are the policy's configuration without the `engine` table
(where the unit ran is the tier and `tools`, not a design point; since 2026-11-24 the
injector's own accuracy block leaves it out of `params` and `variant` too and names it in
`tools.engine` / `tools.engine_backend`, so one design run on two bitstreams is one point
with two runs; older documents keep it in the accuracy record and import as written), plus `clk_mhz` on the
card (the kernel clock the bitstream carries: the link scales a failing clock down) and
`memory` on a simulation backend (results.md). `tools` name what ran: `backend`,
`engine_unit`, `unit_study`, `unit_study_commit`, `unit_study_dirty`, `unit_study_tag`;
on the card the identity every card-run record carries ("What ran on the card", below:
`bitstream`, `xclbin_sha256`, `xclbin_uuid`, `xclbin_interface_uuids`, `clk_mhz`,
`requested_mhz`, `bitstream_build`, `bitstream_linked`, `identity_verified`, ...), then
`unit_descriptor_sha256`, `build_unit_sha256` (a digest of
what `build.json` says of the unit), `unit_matches_bitstream` (`true` when the unit study
holds what the bitstream was built from, `false: <what>` naming the first difference, or
`unknown`; always present on the card) with `unit_files_compared` and `unit_match_scope`;
`engine_run` marks them, and `identity_read` says when the identity was read (amended
2026-11-24: the identity, `unit_matches_study` included, is read once per
document and carried by every record of it, the accuracy record and any other block of
the document too, `engine_run` marking only the engine's own records;
`bridge.engine_run.IDENTITY_KEYS`):

- `run`: the engine read it as its session opened (the policy's `engine_identity`
  statistic, injector since 2026-11-23, `units.spa_engine.FrameEngine.identity`);
- `import`: a document written before then names only the paths; the importer reads the
  bitstream and the unit study at import time, and the note says the files may have
  changed since the run.

**What a match compares** (`engine_run.files_match`, amended 2026-11-24): the descriptor
and the study RTL `build.json` lists, by sha256, at their paths relative to the build's
study; the library files the build compiled (`.../agentsparse/harness/...`) against the
package now; the unit parameters `build.json` records (`unit_params`) against the study's
parameters now, which covers `model/config.py` and the generated headers that follow from
it. Not compared: the header generator's own code. The library is compared last
(amended 2026-11-24): `false: package <file>` says the study's files and
parameters are the ones built and only the package installed now differs, as after any
library change since the link; the record then still takes the unit study's commit as its
`source` (it did not: every card record of the first such import kept the import commit).

**What ran, against the importing study**:

- `tools.unit_matches_study`: whether the study the records are imported into holds the
  unit that ran: on the card the bitstream's `build.json` (when its unit entry is the one
  the run read, `build_unit_sha256`) compared with this study's files; on a simulation
  backend `true` when the unit study is this study, else the unit study's `hw/rtl`,
  `hw/include`, `model/config.py` and descriptor against this study's. A `false` record
  is stale for good (`dossier.staleness`: "the unit that ran differs from this study's"),
  its note says it is not evidence for the study's current design, and the dossier's scope
  line never takes it as the check of the design.
- `source.commit` of an engine record is the unit study's commit that ran (and
  `source.dirty` its dirty flag) when this study's repository has that commit and, on
  the card, the unit study matched the bitstream; the import commit is then in
  `tools.imported_at_commit`. Staleness thus follows the RTL that ran.
- No environment fallback at import: the bitstream is the one the document's engine
  options name (the engine itself names a bitstream its runtime took from
  `ASP_OP_XCLBIN`). A card run whose identity has an `identity_error`, no
  `xclbin_sha256`, or a run that started (`_run_meta.timestamp` less `elapsed_s`) before
  the bitstream's `link_finished.txt` (amended 2026-11-24: a later link replaced the
  xclbin at that path, so what is read now is not what ran) gets `tools.identity_verified
  = false`, `tools.identity_unverified` (the reason) and a note that starts
  "IDENTITY UNVERIFIED"; a run identity naming another backend than the document's
  engine option refuses the document.
- The dossier's scope line names, for an engine run, the bitstream and its sha256, the
  unit study's commit, `identity_read`, `unit_matches_study` and an unverified identity.
- Engine records pair (`vs_baseline`) only with a baseline of the same bitstream
  (`query.ran_on`, `tools.xclbin_sha256`).

**What ran on the card**. One identity for every record of a card
run, made by one helper (`agentsparse.results.card_identity.card_identity`) that both the
engine-run importer (`engine_run.identity`, read when the engine's session opens or at
import), the foreign runner's record (`asp xclbin run`, `foreign.record`) and the record of
a sequencer program run (`asp seq record`, `bridge.program_run`; results.md "Program
runs", amended 2026-11-24) use, so the
keys and their meaning are the same and one `--where` finds both. All values are strings:

| key | what |
|---|---|
| `backend` | `card` |
| `bitstream` | the xclbin's path, as named |
| `xclbin_sha256` | its sha256 (absent when it cannot be read: `identity_error`) |
| `xclbin_uuid` | the xclbin's own UUID |
| `xclbin_interface_uuids` | the interface UUID(s) it was linked against, comma-separated |
| `xclbin_platform` | the platform it was linked against (names are never compared) |
| `interface_uuid`, `card_shell`, `device`, `xrt` | the card check the run made (foreign runs: the interface UUID the load was matched on) |
| `clk_mhz`, `requested_mhz` | the kernel clock the xclbin carries, achieved and requested (`build.json`'s `achieved_mhz` / `requested_mhz` or `clk_mhz` when the xclbin says nothing) |
| `xclbin_info` | where the UUIDs and clocks were read: `caller` (the run's own `xclbinutil` read), `info file` (the `<name>.xclbin.info` v++ writes beside it), `xclbinutil` (read now) |
| `bitstream_build`, `bitstream_build_dir`, `bitstream_build_id` | the build directory, when `build.json` is beside the xclbin, and its `build_id` (builds since 2026-11-24) |
| `bitstream_linked` | `link_finished.txt` beside it |
| `card_xclbin_uuid`, `card_xclbin_check` | read at run time only: the UUID of the xclbin the card held (the driver's `xclbinuuid`; the foreign runner reads it under the card lock after its helper ran, the engine when its session has opened), and `match`, `MISMATCH` or `not made: <why>` against `xclbin_uuid`. An identity read at import has neither |
| `identity_verified` | `true` when the sha256 was read, nothing failed (an `.xclbin.info` whose UUID is not the xclbin header's is a failure), the run did not start before `bitstream_linked`, and the card did not hold another xclbin at run time; else `false`. *Amended 2026-11-24:* a card check asked for at run time that could not be made (`card_xclbin_check = not made: ...`) is `false` too |
| `identity_unverified` | why not |
| `link_check` | `not made: ...` when the run's start was given but the link's finish is not known (no `link_finished.txt`): said, not a failure |

Records written before 2026-11-24 lack `identity_verified` and the UUIDs; a record
without `identity_unverified` reads as verified when it names the bitstream's sha256.
*Amended 2026-11-25:* a card run is a record of tier `fpga` that is not a `cost` record
(Vivado on the routed checkpoint) nor a retraction or migration
(`card_identity.is_card_run`, the one definition). The producers that gained the identity
on this date: memory-path and stream `asp deploy run`, the memory-path slice sweep's
card runner and scenario records on the card (operator `asp deploy run`, engine runs,
`asp xclbin run` and program runs carried it already). A card run whose tools name a
simulator backend is never verified. One with no `xclbin_sha256` (memory-path and stream
runs, and operator runs made before the operator producer wrote identity: the 1,775
example card records of the package and the older card records of the studies) stays
evidence when it was written before `card_identity.CUTOFF`: the dossier counts it in its
record health ("N card records carry no bitstream identity (made before the identity
cutoff)") and keeps it in its tables; one written on or after the cutoff is NOT verified
(`card_identity.record_verified`) and is in no table, answer, pairing or check, and
`results.append` refuses to write it. The cutoff is set far in the future until each
producer has been validated by one card run. The dossier prints what ran
from these keys (`dossier.brief.card_ran_text`): beside an engine run's check in the
brief's scope line, and for each foreign record in the audit's "Card runs of other
designs" table (`asp xclbin run` in a study: `harness = foreign`, unit the kernel, in no
other table, answer or check, never stale; the brief says how many there are; `asp next`,
the design browser and the flow's repeat check leave them out too and say how many).
An engine run whose unit is not this study's design (`unit_matches_study = false`) is in
no cell of the trade-off table: the brief lists such runs per bitstream under it (what
ran, the frame check, the dense pairing), and the audit's tables carry a *what ran*
column marking another revision. *Amended 2026-11-24:* so is one whose match
is `unknown: ...`, and one imported as `true` when a source file of its design changed
since the commit it ran (the dossier reads the match again at HEAD; the record is not
rewritten). A card run whose identity is not verified (`identity_verified = false`, a
card check `MISMATCH`) is in no cell or check either; the record health and the brief's
health line count it.

The counters are the policy's `max_engine_*` statistics (one engine serves every layer, so
every target reports the run's totals). A mismatch in the run or in the dense check marks
every record of the document `ok: false`. A document that carries such blocks itself
(`tools.engine_run`) is imported as written.

## Unit golden model

A cell twin models one product. A **unit golden model** models the whole unit as it
computes a target: what it selects, its lanes, the order it adds in, its accumulator width
and what happens when an add overflows. The injector runs it in the model's forward pass
(policy `unit_model`, `asp replay eval --unit module:function`), on every quantized vector
the targets see, so the reported accuracy is that of the unit, not of an exact dot product
with the unit's cell in it.

```python
def matvec(x, w, **params):
    # x: int64 (rows, n_in), one quantized input vector per row (quant.input)
    # w: int64 (n_out, n_in), the quantized weight rows (quant.weight)
    # returns int64 (rows, n_out): the integers the unit writes back, or a dict:
    #   "out"       that array (required)
    #   "selected"  bool  (rows, n_in): the inputs the unit used        (optional)
    #   "acc_hwm"   int64 (rows,): largest |partial accumulator|, exact  (optional)
    #   "acc_bound" int64 (rows,): an upper bound on it                  (optional)
    #   "saturated" int64 (rows,): saturation (or wrap) events           (optional)
```

- **Import** as a cell twin is: `module:function`, with the study's `model/` (then the study
  root) first on the import path; `asp replay eval --unit` sets the injector's `path` and
  `PYTHONPATH` so (and the cell sidecar's directory when the model hosts a cell).
- **Parameters** are the function's keyword arguments, one source each: `asp replay eval`
  fills the keywords the function names from the run's point (`--set`/`--grid` over the
  study's `config.PARAMS`); a shared-spec `params` entry of the same name fills it on the
  injector side, and the same name with another value in both is an error. A golden model
  that hosts a cell takes `CELL` (a library cell name or a sidecar path) and the cell's
  parameters (`**params`). Values are JSON scalars.
- **Fast path**: `<function>_torch` in the same module, the same arguments as torch int64
  tensors on the model's device, returning torch tensors. When it exists it carries every
  row and, on every call, `check_rows` rows (default 2, `asp replay eval --check-rows N`;
  0 disables) also go through the NumPy function: `out` and every extra both return must
  be equal, or the run stops. The NumPy function is the reference.
- **Products belong to the unit**: the shared specification of a unit run has the exact
  cell (`arithmetic.cell = "exact"`) and its `quant`; giving a unit and a non-exact cell is
  refused.
- **Saturation at the same point and in the same order as the RTL** (mandatory). A golden
  model that saturates (or wraps) must do it at the same add, in the same order of adds,
  as the hardware; a model that clamps once at the end, or adds in another order, is
  another design. Two independent findings: an earlier GEMM tile that saturates after every
  multiply-accumulate in RTL while its Python model clamps once disagrees as soon as a
  partial sum saturates; and in the replay core, chunk sums 100, 100, -100, -100 into an
  8-bit accumulator give -73 when every add saturates (the RTL) but 0 when the sum is
  clamped once, and 72 in the reverse order (`tests/test_replay_accw.py`). The study's
  `contract.md` states the order and the saturation point, as it states its tie rule.
- **Records** (`link: accuracy`, `tier: eval`): `params.SCOPE = "unit"`, `LAYERS`, the
  golden model's parameters; `unit` the module the golden model is of (`replay_core` for
  the replay core's, else the study's top); `variant` the cell (or the function); the exact
  integer design (the injector's exact path) is the baseline, recorded once per unit point
  with the same `params`. With `--stream-stats` the record cites `<label>.stream.json` and
  carries the sizing metrics of results.md (`acc_bits`, `acc_abs_sum_bits`, `saturated`,
  `acc_hwm_bits`, `acc_bound_bits`).
- **Reference golden models**: the replay core's,
  `agentsparse.harness.replay.model.replay:matvec` (lanes of `LANES` products summed
  exactly, chunk sums accumulated in order into `ACC_W` bits with every add saturating, any
  library or study cell as `CELL`); the injector's `torch_model_injector.units.vector_matvec`
  (top-K selection, lane accumulators).

**Where it lives: the policy, not `arithmetic`.** The unit golden model stays a policy
(`unit_model` in a policy spec), not an `arithmetic.unit` key of the shared specification:
a unit's golden model does its own selection, which is the policy's job, so a shared-spec
form would let a policy and a unit both select the same inputs. The shared specification
keeps what both sides must agree on (`params`, `quant`, the cell); the policy names the
unit.

## Agreement check

The unit's golden model and the policy must select and compute the same thing on the same
quantized inputs, up to ties stated in the study's `contract.md`. `asp regress` runs
`model/check_agreement.py` when present; a study with a policy counterpart must have one.
This is what stops a golden model, written by the same agent that writes the hardware, from
quietly narrowing the algorithm.

- **Protocol.** `model/check_agreement.py` (template
  `agentsparse/bridge/data/check_agreement.py`) uses `agentsparse.bridge.agreement`
  (`start`, `finish`), compares the golden model's selection and output with the
  capture's `selected` and `output_int`, and writes its outcome to the path in
  `ASP_AGREEMENT_REPORT`; a script without a report is judged by exit code. The driver
  records the outcome (`link: function`, `tier: model`, metrics `agree`, `vectors`,
  `mismatches`).
- **Against the point.** The agreement step compares the capture's policy configuration
  and the shared `params` of the spec the capture was taken with against the **point's
  effective parameters**, so a `--set` override is legitimate (`asp regress --set K=1408
  --replay <capture taken at K=1408>` passes). `quant` and `arithmetic` (the cell and its
  `params`) are compared with the study's `spec.json`: a different numerics spec is never
  a legitimate override. `bridge.check_spec(capture, spec, params=...)` takes the point's
  parameters; without `params` it is the strict whole-study comparison `asp bridge check`
  makes.
- **A baseline replaying a candidate's capture.** `asp regress --role baseline --set
  K=704 --replay <capture taken with the policy at k=704>` runs the baseline point
  (study.toml `[baseline]`) and records it with the candidate's parameters. The driver
  passes the candidate point(s) the baseline stands for to the agreement script
  (`ASP_STANDS_FOR`, a JSON list; `agreement.stands_for()`). With a capture taken under a
  policy, `agreement.start` compares the policy configuration and the capture spec's
  shared `params` with that **candidate** point and reports a **skip** (never
  `ok: false`), saying which case holds: the capture is that candidate's job, so its
  reference (`selected`, `output_int`) is the policy's and not the baseline's, and the
  baseline's own function is checked against its golden model on the capture's raw inputs
  by the simulation step (the testbench replays the same vectors); or it is **not a valid
  input for this baseline** (taken at another point), with the disagreement named. A
  capture taken without a policy (or with `identity`) is the unshaped job, the baseline's
  as much as anyone's, and is compared as usual (the capture spec's parameters against the
  candidate point). A candidate run is unaffected: a capture taken at another point than
  the candidate's fails its agreement step.
- **Tie rule.** Selection among equal magnitudes is common on integer inputs (about 139
  inputs compete for about 70 slots at K=704 of 5632 int8 activations). Every study with a
  selection states its tie rule in `contract.md`, and both sides implement it; the policy
  side offers `tie="low_index"` (among equal magnitudes the lower index is kept). GPU and
  CPU `topk` break ties differently, so "whatever the library does" is not a rule. A
  selection compares as a set of column indices; a mismatching vector whose differing
  indices all have the boundary magnitude is reported as *tie-only*: the two sides
  implement different tie rules, a finding to state, not noise.

## Open requests to the injector

Not blocking; the contract runs without them. (1) Write a digest of the golden model's
module file into the result document (for example `injector.unit.sha256`) so a record can
be marked stale when the golden model changes. (2) `tmi capture` with `unit_model` is
untested (its builder says so). (3) `_run_meta.limit` is a float and the injector's own
workload reads `limit=8.0` where `asp replay eval` writes `limit8`: one form would let
imported injector records pair with `asp replay eval` records. (4) The stream statistics'
`unit` block has `acc_bound_bits` from the torch path but `acc_hwm_bits` only from the
NumPy path: say which path produced the figure.

## History

This version and the ones before it, newest first: 1.1 (2026-12-02, additive: `tmi eval` names the study it evaluated, `_run_meta.study_commit`, `study_dirty` and `study_path`; the import takes that commit only when it can be shown to be the importing study's, else the source reads unknown with `tools.study_commit_refused`; an injector document's and a capture manifest's paths relative to the document (record blocks: to the study root), read through one rule, `bridge.docpaths.named_path`; relative names in an imported copy are not resolved). 1.0 (amended 2026-11-24: the linear law `quant.law`; capture format 2).

1.0, amended 2026-11-23: operator frames captured in `operator-frames` 1.0.
