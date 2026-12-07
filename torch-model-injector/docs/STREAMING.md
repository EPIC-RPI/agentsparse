# Streaming a model through a unit: fast twins, unit in the loop, statistics

The fixed-point path (`docs/CLI.md`, "Fixed-point path") computes every injected
`nn.Linear` the way an integer unit does. This page covers three additions that make it
usable on a whole model and on a whole *unit*, not only a cell:

1. **Fast twins**: exact int8 tensor-core matmuls, and the lookup-table execution of an
   8x8 arithmetic cell without one table read per multiply-accumulate.
2. **Unit in the loop** (`unit_model`): a study's golden model of the whole unit
   (selection, lanes, accumulation order, accumulator width, saturation, tie rule) in
   the model's forward path, fed the real quantized activations.
3. **Streaming statistics** (`--stream-stats`): what sizes the hardware, recorded while
   the model runs.

Measured numbers are at the end; every one comes from the commands shown there.

## 1. Fast twins

**Exact products.** With both operands of at most 8 bits, `FixedPointLinear` multiplies
on the int8 tensor cores (`torch._int_mm`, int32 partial sums) and sums inner-dimension
chunks of at most 131,071 terms in int64, so no partial sum can overflow
(`intkernels.int8_matmul`). On the CPU it is a float64 matmul (exact below 2**53).
`torch._int_mm` (a private torch API; torch 2.14 here) refuses 16 rows or fewer, and
cuBLASLt rejects many shapes above that with `CUBLAS_STATUS_NOT_SUPPORTED` (on the A6000:
17 or 24 rows; (rows, inner, outputs) = (40, 8, 32) or (2048, 104, 944)); a sweep found no
failure with every dimension a multiple of 32, so the kernel zero-pads to that and callers
never see it. Without `_int_mm` the kernel falls back to a float64 matmul (exact, slow on
GPUs with few float64 units).

**Cells: `--cell-mode table`** (the default for operands of at most 8 bits). The cell is
tabulated once over every operand pair (65,025 calls of the twin for int8, shared by all
targets), as before. Execution no longer gathers one table entry per multiply-accumulate.
With `E = T - a·b` the cell's error table,

    sum_i T[x_i, w_i] = sum_i x_i·w_i + sum_v (indicator of x_i = v) · E[v, w_i]

The first term is one exact int8 matmul. The second is one int8 matmul per activation
value `v` whose error row is not all zero and that occurs in the batch: a 0/1 indicator
matrix (or -1/0/+1 over `|x_i| = v` when `E` is odd in `a`, as for a sign-magnitude cell)
times the gathered rows `E[v, w]`, split into signed base-256 digits so each is int8. Each
value's matmul runs only over the rows and input columns where the value occurs, when those
are at most half of all: activation outliers sit in a few channels, so the large, rare
values cost little.
Every term is an integer sum computed exactly, so the result equals the old gather path
entry for entry. For the approx-mul study's sign-magnitude lower-OR cell at K = 6 the error
table is odd, has 114 non-zero magnitudes and fits two digits (`|E| <= 258`), so a call is
one exact matmul plus at most 114 two-digit indicator matmuls; at K = 2 it is 32.
`describe()` (`injector.shared_spec.per_target[*].table`) reports `error_rows`,
`odd_in_a`, `error_digits` and `max_abs_error`.

`--cell-mode gather` keeps the old execution (one table read per product, on the GPU) as
the reference; `direct` still calls the twin on NumPy operand blocks (any width).

**Checked every call.** On every call `--check-rows` input vectors (default 2) are
recomputed against up to 16 outputs by the cell's NumPy twin itself, not the table (exact
int64 products in `exact` mode), and must equal the fast path bit for bit, or the run stops
with the row and output that differ. The rows are drawn from a generator seeded by the
target name, so a rerun checks the same rows. Counts: `checked_rows`, `checked_products`
per target. `--check-rows 0` disables it (recorded as `injector.shared_spec.check_rows`).

## 2. Unit in the loop: `unit_model`

A cell is one multiplier. A unit decides which inputs it uses, in which order it adds
them, how wide its accumulators are and what happens when one overflows; none of that is
visible to a cell twin, and all of it can change the model's accuracy. `unit_model` hands
each target's quantized input vectors and quantized weights to the study's golden model and
dequantizes what it returns.

```bash
tmi eval -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -t wikitext --limit 8 --max-length 2048 \
    --batch-size 1 --spec spec.json --stream-stats --output-dir out/ \
    --spec '{"policy": "unit_model", "include": ["*mlp.down_proj"],
             "config": {"model": "my_unit:matvec", "params": {"LANES": 16, "ACC_W": 24}}}'
```

**Golden-model interface.** `module:function` in the study's `model/`, imported as a cell
twin is (bridge.md): the directories put first on `sys.path` are `config.path` (and its
`model/`) when given, else the shared spec's directory and its `model/` (`spec.json` sits at
the study root).

```python
def matvec(x, w, **params):
    # x: int64 (rows, n_in), one quantized input vector per row ('quant.input')
    # w: int64 (n_out, n_in), the quantized weight rows ('quant.weight')
    # returns int64 (rows, n_out), the integers the unit writes back, or a dict:
    #   "out"       that array (required)
    #   "selected"  bool (rows, n_in): the inputs the unit used
    #   "acc_hwm"   int64 (rows,): largest |partial accumulator| (exact)
    #   "acc_bound" int64 (rows,): an upper bound on it
    #   "saturated" int64 (rows,): overflow events (saturations or wraps)
```

`matvec_torch` (the function's name plus `_torch`) in the same module is the fast path:
the same arguments as torch int64 tensors on the model's device, returning torch tensors.
When it exists it carries every row, and on every call `check_rows` rows (default 2) go
through the NumPy function too: `out` and every extra both return must be equal, or the run
stops. Without it (or with `"fast": "numpy"`) every row goes through NumPy on the CPU in
chunks of `chunk_rows` (default 64; 4096 on the torch path), so memory stays bounded; that
is the reference and is slow on a whole model (restrict `include`).

**Parameters, one source.** `params` are the golden function's keyword arguments. A
shared-spec `params` entry whose name is one of them fills it (`"K": 704` in `spec.json`
reaches `matvec(..., K=704)`); the same name set to another value in `params` is an error;
a name the function does not take is refused. The record's `params` are the effective
ones (shared-spec ones included), its `variant` names the function and the policy's own
`params` (`unit_model-vector_matvec.matvec-ACC_W24-LANES16+fxp-int8row.vllm+exact` for the
command above under the default law; no `.vllm` under `div`), and its `note` names the golden model and which path ran. The shared spec
must have the exact cell: a unit's golden model owns its products, and giving both is
refused. On the float path the policy refuses to run.

**Reference unit** `torch_model_injector.units.vector_matvec:matvec`, an example of the
interface and a usable model of a simple vector unit: optional top-`K` selection by
magnitude with lowest-index ties (the same set as `topk_activation` with
`tie="low_index"`), `LANES` lane accumulators fed in step order (input `i` in lane
`i % LANES`), `ACC_W`-bit two's-complement accumulators that saturate (`SAT=1`) or wrap
(`SAT=0`) after every add, then a lane-order reduction under the same rule. Its torch
path computes every output whose bound `sum_i |x_i w_i|` is inside the accumulator range as
one exact matmul (no add can overflow, so the order cannot matter) and replays the lanes
step by step only for vectors that could overflow; it reports `acc_bound` instead of the
exact `acc_hwm`. Note the order matters: an arithmetic tile that saturates after every MAC
in RTL while its Python model clamps once at the end disagrees as soon as a
partial sum saturates; a golden model here saturates where the hardware does.

## 3. Streaming statistics: `--stream-stats`

With `--stream-stats` (fixed-point runs), each target accumulates while the model runs and
`out/<label>.stream.json` is written beside the result document (`format: 1`,
`kind: "stream-stats"`; the result's `injector.shared_spec.stream_stats` holds its path):

| key | what |
|---|---|
| `input_int`, `weight_int` | histogram over every integer value (`lo`, `counts`), `min`, `max` |
| `input_scale` | range of the per-row (or per-tensor) input scales |
| `nonzero_inputs_per_row` | distribution of non-zero inputs per vector after the policy (the K the unit sees): `min`, `max`, `mean`, exact `values` when at most 128 distinct, else 64 `bins` |
| `acc` | `min`, `max`, `abs_max` of the integer results and `bits` (signed width holding them); with exact products also `abs_sum_max` = max over outputs of `sum_i |x_i w_i|` and `abs_sum_bits`: an accumulator of that width never overflows in any order |
| `selected` | unit only: per-row selected counts, per-input selection frequency quantiles, `inputs_never_selected` |
| `unit` | unit only: `acc_hwm_max`/`acc_bound_max` with their `_bits`, `saturated` |

`bits` is a lower bound on the accumulator a unit needs (partial sums can exceed the final
value); `abs_sum_bits` is an upper bound; the golden model's `acc_hwm` is exact for its own
order.

## 4. Backends: the same operator on the golden model, the RTL, or the card

`unit_model` runs the unit in one of four places, chosen by `backend` in its config. The
model, the quantization, the dequantization and the float output path stay the same; only
who computes the integers changes:

| `backend` | computes | through |
|---|---|---|
| `golden` (default) | the golden model in this process (`<function>_torch`, checked against NumPy), as in section 2 | nothing: no session |
| `fake` | the golden function, in the loopback fake runtime (`torch_model_injector.loopback`) | the runtime API, with its discipline |
| `sim` | the unit's RTL in the operator shell's simulation | `agentsparse.runtime` |
| `card` | the unit on the U280 in the operator slot | `agentsparse.runtime` |

```json
{"policy": "unit_model", "include": ["*mlp.down_proj"],
 "config": {"model": "torch_model_injector.units.vector_matvec:matvec",
            "params": {"LANES": 16, "ACC_W": 32, "SAT": 1, "K": 704},
            "backend": "card", "frames_per_call": 2048}}
```

**The runtime API** (`agentsparse/docs/design/operator-slot.md`; `opbackend.RuntimeSession`
states it as a typing protocol). One session per run, opened with `runtime.open(backend, unit,
params, **backend_options)` and shared by every targeted layer. Each layer loads its
quantized weights once as a resident operand: `sess.load("weights/<target>", w)`, where
`w` is the `(n_out, n_in)` int8 array in C order (the runtime lays it out for the card).
Each forward call sends that layer's quantized input vectors as int8 frames,
`frames_per_call` at a time (default: all rows of the forward call in one call):
`sess.call(x, resident=h)`. The results are reassembled in order and dequantized exactly
as on the golden path. The session closes when the run detaches. `backend_options` go to
`open` unchanged, except `runtime` (a module with the runtime's `open`, to use another
runtime) and `unit` (the unit's name in the runtime, default `model`). `backend_cfg` is
the per-call `cfg` dict (default `{}`).

**Runtime parameters and labels.**

- *Parameters.* A runtime with `unit_info(unit)` states the parameters its unit takes.
  Only those of `params` reach `runtime.open` (`K` for `topk_matvec`), with `N_IN` and
  `N_OUT` filled in from the layer. The injector golden model's own parameters (`LANES`,
  `ACC_W`, `SAT`) are dropped, and the document reports them as `dropped_params`.
- *Runtime-only parameters.* These go in `backend_options.params`, for example
  `{"DENSE": 1}` for the unit's dense baseline mode.
- *Record note.* `backend_options.record_note` is free text, such as the bitstream and its
  clock, appended to the function record's note.
- *Labels.* A backend run's file label carries only the backend's name (`-oncard`), never
  its options, and every label is capped at 160 characters with a short hash.
- *Writing the result.* A document that cannot be written under its name goes to a
  `run-<time>-<hash>.json` fallback and says so on stderr. The run's perplexity and its
  frames sent, checked and mismatching are printed to stdout before any file is written.

**Checks and failures.**

- *Per forward call (`check: "sample"`, the default).* `check_rows` frames (default 2) of
  every forward call are recomputed by the NumPy golden function and compared exactly. The
  positions come from a generator seeded by `(seed, target name)`. The seed is
  `check_seed` when given, else one drawn per process, so a rerun checks other frames.
  It is recorded as `check_seed` in each target's block, in the run's `check` block and
  in the function record. On TinyLlama `down_proj` this samples 2 of about 2,027 frames
  per call, 0.1 % of the run: the perplexity is that of the backend's integers, but
  after bf16 rounding a sparse low-bit error outside the sample can leave it unchanged.
- *Every frame (`check: "full"`).* Every row is also computed by the in-process golden
  model: its torch path on the model's device, itself checked against NumPy on
  `check_rows` rows per call. Every output word of every frame the backend returned is
  compared with it, on the integers, before dequantization or rounding. A mismatch does
  not stop the run. Frames and words compared and mismatching are counted
  (`frames_checked`, `words_checked`, `mismatches` (frames), `words_mismatched`). The
  first 16 mismatches per target are kept as `first_mismatches`, each with layer, forward
  call, backend call, frame within the call, row, output, both values and their
  difference (the run's `check` block keeps the first 32, and a warning goes to stderr at
  a target's first). The model goes on with the backend's integers, and the function
  record has `ok: false`. The golden model's weights stay on the device as int64: for
  TinyLlama's 22 `down_proj` that is 2.03 GB, and the measured peak was 1.9 GiB above
  the sampled check's (TinyLlama, the loopback fake standing in for the card, RTX A6000,
  2026-11).
- *Mismatches (sampled check).* A mismatch stops the run with a `BackendError` naming
  the layer, forward call, backend call, row and output.
- *Malformed results.* A result that is not an integer array of shape `(frames, n_out)`
  raises as well, as does a call that fails or times out in the runtime. A partial result
  is never used.
- *Simulation.* `sample_frames` (for `sim`) sends only that many frames per forward call
  to the backend. The others come from the in-process golden model, and every frame the
  backend computed is compared with it.
- *Golden-model extras.* `selected`, `saturated` and `acc_hwm` do not come back through
  the runtime. A `fake`, `sim` or `card` run reports `selected_density`, saturations and
  the unit's `--stream-stats` block only with `sample_frames`, where the golden model
  also computes every row.

**Accounting.** The policy stats carry `backend`, which holds the backend, its tier, and
the calls, frames sent, frames checked and mismatches of each layer.
`injector.shared_spec.backend` has the per-target blocks and the run totals, including
the wall-clock split:

- `session_open`, `weights_load`;
- `host_prep` (tensor to int8 frames and back);
- `backend_call` (wall time of `sess.call`);
- `backend_host`, `backend_transfer`, `backend_kernel`, the runtime's own `last_timing`,
  set where the backend can measure them;
- `check`, `counters`.

`counters_every` reads `sess.counters()` every N calls and sums them per layer
(`counters.sums` of each target; a peak counter named `*_max`, such as
`counters.res_occ_max`, is maximised instead: documents written before 2026-11-21 summed
it over the sampled calls). The run totals carry the same over every target in
`totals.counters` (`sums`, `samples` read of `calls`, `every_call`), including
`counters.res_active_cycles` when the shell has that counter (bitstream `opk3` on). It
defaults to 1 on the card and 0 elsewhere; one read costs about 70 to 140 µs on the card
(`agentsparse/docs/host-overhead.md`). A `sim` or `card` run writes this
block as `<label>.backend.json` beside the result document. It also adds a second record
block, so the document's `records` holds `[record, function block]`:

- `link: function` at tier `sim_rtl` or `fpga`;
- metrics `vectors` (frames run), `frames_checked`, `mismatches`, `bit_exact` (when
  frames were checked: a statement about the checked frames only), `words_checked`,
  `words_mismatched`, `check_every_frame`, `check_coverage` (frames checked over the
  model's rows), `rows_total`, `rows_from_golden` and `backend_coverage` (rows sent over
  the model's rows: below 1 with `sample_frames`, whose other rows are the in-process
  golden model's, and the note then says the model metric was computed on them),
  `check_seed` (a sampled check), `ppl`, and the wall-clock split as `wall_*_us`;
  the note says which check ran and names the first mismatches;
- `role`, `variant`, `params` and `workload` copied from the accuracy record (a run with
  `sample_frames` has the variant `<...>+backend-sample<N>`, not the full run's).

A run whose targets ran on different backends (or runtimes, units, tiers) has `backend`
and `tier` `mixed` in its totals and no function record.

The `fake` backend writes no function record: a fake proves nothing about hardware. The
fake posing as another backend reports its own tier, `model`, and its note starts with
`LOOPBACK FAKE`.

**The card backend** runs XRT inside the `tmi` process (Python 3.12, through the harness
ctypes shim) and needs `XILINX_XRT` set. Start the process from a shell that ran
`source /opt/xilinx/xrt/setup.sh`. Without it the run stops before its first forward
call, when the fixed-point path attaches, and says so. The runtime session acquires the host's
card lock (`<workspace>/.card.lock` by default, or `lock_path`) in-process for the session's
lifetime: do not wrap the run in an outer `flock` on the same file unless
`ASP_CARD_LOCK_HELD=1` is set, or it will deadlock waiting on its parent.

**Honesty rule (`agentsparse/docs/design/operator-slot.md`).** The card backend is there for
bit-exact function at model scale and for real-traffic counters. End to end it is slower
than the GPU path, which computes the same integers. Its wall-clock split shows where the
time of a run went. It is not a speed measurement of the unit and never a speed-up claim.
The baseline is the same unit in DENSE mode (`K` 0) in the same slot, never the GPU.
Every document and record says what was measured; the function record's note says it in
these words.

**The general operand form.** The runtime treats every operand as a card tensor:

- `sess.to(array, name, layout, channel)` returns a handle with `.cpu()` and `.free()`;
  `sess.empty(...)` allocates an output;
- `sess.call(*operands, out=None|"card"|tensor, cfg={})` is checked against the unit's
  operand signature: one `stream` operand, any number of `resident` ones, and one `out`.

`unit_model` uses the one-stream, one-resident sugar above. For other units,
`opbackend.Operator(backend, unit, params, options)` drives any signature from torch:
`op.to(t, name=..., layout=...)` (or `to_card(t, sess)`) moves a torch tensor and
`.cpu()` brings it back as one. `op(q, keys, values)` returns a torch tensor, or with
`out="card"` a card tensor that can feed the next call. The loopback fake carries a test
operator with two resident operands, `loopback:attend` (query stream, keys and values
resident, `((q @ keys.T) @ values) >> SHIFT`), so the general path is exercised from
the injector's tests. This is a thin wrapper, not a torch device type: `tensor.to("card")`
on a real `torch.Tensor` is out of scope.

## Measured

TinyLlama, `wikitext --limit 8 --max-length 2048 --batch-size 1`, all 22 `down_proj`
targets, int8 per-row inputs and weights, an RTX A6000 shared with another process (timings
vary by about 10 % between reruns), 2026-11, linear law `div` (the default before
2026-11-24). The result documents are not part of this repository:

| run | perplexity | before | after |
|---|---|---|---|
| exact int8 | 14.831242589214561 | 16.1 s run, 2.6 s fixed point | 18.2 s, 2.9 s (with checks) |
| sign-magnitude lower-OR cell K = 6 (approx-mul) | 14.993346283441385 | 753.2 s, 739.3 s | 62.8 s, 46.7 s |
| reference unit, `ACC_W=32` | 14.831242589214561 | - | 74.1 s |
| reference unit, `ACC_W=32, K=704` | 26.283625239371993 | - | 80.5 s |
| reference unit, `ACC_W=19` / `18` | 14.83361185889185 / 14.84740199868711 | - | 95.9 s / 121.4 s |

Both reproduced perplexities are bit-identical to the study's records; the cell path is
15.8x faster (12.0x on the whole run). Of a unit run, about 55 s is the per-call NumPy check
of 2 vectors.

Backends (section 4; same regime): the
`golden` backend reproduces 14.831242589214561 (dense) and 26.283625239371993 (`K=704`).
The loopback `fake` backend gives the same two numbers to every digit, with all 1,070,080
input vectors sent as int8 frames through `load`/`call` (4,180 calls of at most 256
frames, weights resident, 1,056 frames checked against NumPy, 0 mismatches), in 95.9 s and
103.0 s against 75.7 s and 69.2 s in process. These are wall-clock figures of a fake, not
of hardware.

On the card (an Alveo U280 with the framework's operator shell, its `topk_matvec` unit
linked at 281.1 MHz), the `topk_matvec` unit computed every one of
the run's 1,070,080 `down_proj` vectors. The perplexities are 26.283625239371993
(K = 704), 14.831242589214561 (DENSE) and 17.34770805125071 (K = 1408), equal to the
golden backend's to every digit, with 1,056 frames checked and 0 mismatches per run. The
kernel time was 173.8 s, 1,379.0 s and 346.6 s respectively, transfer 2 to 8 s and runtime
host time 1 to 2 s. That is bit-exact function at model scale with real-traffic counters,
slower end to end than the GPU and never a speed-up claim.
