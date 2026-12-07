# System check: a whole kernel against its emulator

`asp bridge system check` asks of a whole kernel the question the bridge asks of one unit
(`docs/bridge.md`): does it compute what the model it implements computes? It reads what a
run of the kernel exposed per decode step and per layer, feeds the study's emulator the
kernel's own state, and judges every step and layer under a rule that comes from the
arithmetic of the path that produced each value. It runs on the CPU with NumPy only, and
it never runs the kernel itself.

The check is for a quantised model running on the card or in simulation, against an
emulator that copies the kernel's arithmetic op by op. It is not a proof: it checks seeded
runs on chosen inputs, and errors the emulator shares with the kernel (a formula misread
from the model in both) pass it. It makes no timing or speed claim.

**What this version holds, and what it does not yet.** Built: the manifest and its
validator, the run-directory format (logical tensors), the emulator protocol, the
tolerance classes, tie recognition (by tap and by search) and the tie budget, the fault
library and the negative-control runs, the teacher-forced check, the free-running
divergence, the byte-for-byte comparison of two runs, the check document and its record,
the dossier table, the output guard, the rounding-rule tests at exact halves, and the
measurement of the tolerances from run directories (`asp bridge system measure`). Not
built: the audit of the emulator's arithmetic
(`asp bridge system audit` without `--describe`: a dtype tracer, an op-level comparison
against the kernel's own C++ ops), the declared image layout with its packer and the
reading of raw region dumps, the card session runner, and the task-level comparison of
card and emulator scores. Until the audit exists, a check's record says the emulator was
not audited.

## The pieces

```
 study                                   framework (agentsparse.bridge.system)
 system.toml        the manifest  ─────┐
 model/<emu>.py     the emulator  ─────┼──> asp bridge system check ──> check.json, check.md
 executor (any) ──> run directory ─────┘                              + one record per run
```

Execution and checking are kept apart. Any executor writes a **run directory** in one
format; the checker reads run directories. A check can therefore be repeated at no cost,
and its negative controls (faults planted in the emulator) need no second kernel run.

## The manifest (`system.toml`, format 1)

One file at the study root. Keys are strict at every level: an unknown key is an error.

```toml
[system]
format = 1
name = "tinydec"
emulator = "model/tinydec_emu.py:TinyDecEmulator"
dims = {layers = 2, d_model = 64, kv_heads = 2, head_dim = 16, d_ff = 128, vocab = 512}

[[probe]]                       # the block input entering layer l at step s
name = "block_in"
index = ["step", "layer"]       # layer runs 0..layers: layer = layers is the final norm's input
dtype = "float32"
shape = ["d_model"]
class = "fp-library"            # the arithmetic class of the path that produced it
region = "probe_io"             # where the kernel exposes it
teacher = "layer"               # the layer op fed [s, l] predicts [s, l + 1]

[[probe]]                       # the K/V codes the kernel appended
name = "kv_new"
index = ["step", "layer"]
dtype = "int8"
shape = [2, "kv_heads", "head_dim"]
class = "quantiser"
quantiser = "kv_quant"
region = "kv_cache"
history = true                  # earlier steps' appends are the layer's K/V history

[[probe]]
name = "token"
index = ["step"]
dtype = "int32"
shape = []
class = "exact"
region = "probe_tokens"
teacher = "head"                # the head's argmax on the final block input

[[probe]]                       # optional tap: a quantiser's codes inside a layer
name = "mlp_in_codes"
index = ["step", "layer"]
dtype = "int8"
shape = ["d_model"]
class = "quantiser"
quantiser = "mlp_in_quant"
region = "probe_taps"
optional = true                 # a run may lack it; ties there are then searched for

[[quantiser]]
name = "mlp_in_quant"
rule = {rounding = "half_even", qmax = 127}
eps_code = 1e-2                 # outer bound on how far from a boundary a tie may lie
delta_code = 2e-3               # the largest upstream error the arithmetic allows (codes)
tie_rate = 5e-5                 # the expected ties per code (the mean upstream error)
upstream = "fp-library"

[[region_guard]]                # bytes the kernel must not change
region = "kv_cache"
range = "prompt"

[tolerance]
fp-basic = {ulp = 0}
fp-library = {block_rel = 1e-4, max_tie_flips = 4}
tie_budget = {confidence = 0.999}
logit_tie = 4e-2                # free-running: the drift between two K/V histories
head_tie = 2e-4                 # teacher-forced token: the head's float error on one state
head_tie_rate = 1e-4            # teacher-forced logit ties expected per step
tie_k = 1.5                     # a tie lies within tie_k * delta_code of its boundary

[controls]
default = ["swap_rows:layer=1,op=q_proj,rows=0,1", "scale_lsb:op=o_proj",
           "drop_append:layer=0", "shift_pos:delta=1"]
```

`asp bridge system audit --describe` prints what a manifest declares without running
anything; `--format-only` checks the format alone, before the files it names (the
emulator, the layout, a measurement) exist, and still exits 2 on a real error. In format
1 a quantiser's rule is a table (`rounding`, `qmax`, optional `qmin` and `zero_point`); a
rule named from `spec.json` is refused. `layout`, when given, is named and digested but
not read.

**Optional keys added to format 1**. Each is optional and its absence means
what format 1 meant before, so every earlier manifest reads as it did; the format number
stays 1 for that reason. An older reader refuses a manifest that uses them (keys are
strict), which is the right failure: it would otherwise ignore a declaration.

| Key | Where | Meaning |
|---|---|---|
| `qmin` | `[[quantiser]] rule` | the smallest code; with it `qmax` is the largest code and codes are `clamp(round(v) + z, qmin, qmax)`. Without it the format-1 meaning: `round(v)` clamped to `[-qmax, qmax]`, then a static zero point added |
| `zero_point = "<probe>"` | `[[quantiser]] rule` | a per-vector zero point: the emulator passes its own (`codes(name, v, zero_point=z)`), the kernel dumps its own in that exact integer probe (index `[step, layer]`, or `[step]` at the head), and the two are compared |
| several `history = true` | `[[probe]]` | one history tensor per probe, each with its own quantiser; the layer is then fed a dict by probe name and the prompt state holds `history.<probe>` for each |
| `role` | `[[probe]]` | `token_fed` (the token fed at each step), `head_codes` (the head quantiser's codes), `top2_values` and `top2_ids` (the kernel's top-2 logits), `values` (a quantiser's values before rounding, read by `measure` only) |
| `measurement = {file, sha256}` | `[system]` | the measurement file the tolerances rest on (below) |
| `tie_k`, `head_tie`, `head_tie_rate`, `delta_code`, `tie_rate` | as before | (added in a later revision of this format) |

**Probe levels.** Tokens alone allow only the free-running comparison. Block inputs, the
K/V appends and the tokens (level 1) allow the teacher-forced check per step and layer.
Taps at every quantiser (level 2) add direct tie recognition and locate an error to an op.

## The run directory (format `system-run` 1)

```
<run dir>/
  run.json                     identity, digests, status
  probes/<region>/<probe>.npy  one logical array per probe: index axes first, then shape
  images/<region>.after.npy    a guarded region's range as read back after the run
  prompt_state.npz             the state the run started from: history (or history.<probe>
                               per history probe), token, position
  rules/<quantiser>.npz        optional: the kernel's rule vector (exact halves v, codes)
  log/                         the executor's own logs
```

`run.json` holds `manifest_sha256`, `executor` (`emulator`, `csim`, `rtl`, `card`,
`host`), `kernel` (what ran, by name and sha256), `identity` (a card run's identity),
`steps`, the prompt state's file and sha256, the guarded images' digests before and after,
every probe file with its sha256, `status` (`complete`, `not_started`, `card_error`,
`timeout`, `incomplete`) and the error text, and optionally `workload` (the run's prompt
or plan id: the record's workload, else the directory's name), `forced_tokens` (`"all"` or
the steps fed a forced token) and `rule_vectors`. `agentsparse.bridge.system.rundir.write`
writes one from logical arrays. The check refuses a run that is not `complete`, a run made
under another manifest, a probe file whose digest changed and a probe of the wrong dtype or
shape (exit 2); a missing optional probe is a gap.

## The emulator

A NumPy class in the study's `model/` whose ops are methods declared with their
arithmetic:

```python
from agentsparse.bridge.system import Emulator, op

class MyEmulator(Emulator):
    @op("rmsnorm", cls="fp-library", dtype="float32")
    def rmsnorm(self, x, w): ...
    @op("mlp_in_quant", cls="quantiser", quantiser="mlp_in_quant")
    def mlp_in_quant(self, x):
        absmax = np.max(np.abs(x))
        return self.codes("mlp_in_quant", x * (np.float32(127) / absmax)), absmax / 127
    @op("o_proj", cls="fp-basic", dtype="float32", linear=True, scale_bits=8)
    def o_proj(self, codes, scale, layer): ...
    def layer(self, ly, h_in, history, pos): ...   # the next block input
    def head(self, h): ...                        # logits
    def embed(self, token): ...                   # optional: layer 0's block input
```

Quantisers round through `self.codes(name, value_in_code_units, zero_point=None)`: it
applies the manifest's rule (`clamp(round(v) + z, qmin, qmax)`), records a tap (the codes,
the value before rounding and each code's zero point, for tie margins) and applies
overrides (codes forced at chosen elements, for tie explanation). The value passed is the
value **before** the zero point: rounding `v + z` instead differs from `round(v) + z` at an
exact half when `z` is odd. A quantiser whose zero point is a probe gets it from the
emulator per call; a static zero point is the manifest's. A quantiser is rounded at most
once per layer call. A layer appends its K/V codes through `self.append(history, codes)`
(`append_dict` for several histories). The checker calls `run_layer`, `run_head` and
`run_embed`, which set the layer, the overrides, any planted fault and any injected values
(the rule tests, below).

**One class, several configurations.** `self.configure_op(name, scale_bits=16,
cls="fp-basic")` changes an op's declaration for one emulator instance; the faults read
the instance's declaration (`self.decl(name)`). A study with two configurations whose ops
differ in scale format or class needs one class, not two.

## The rule per arithmetic class

| Class | Meaning | Rule |
|---|---|---|
| `exact` | integer arithmetic or bit-defined data: tokens, lookups, image bytes | equal |
| `quantiser` | a float-to-integer rounding | equal, except ties |
| `fp-basic` | IEEE float32 add, multiply, divide in the kernel's order | bit-equal, or a declared ulp bound |
| `fp-library` | paths through library functions (exp, square root, SiLU) | block error at most `block_rel` after at most `max_tie_flips` tie codes |

The **block error** of a probe instance is `max|kernel - emulator| / max|emulator|`; the
L2-relative error and the worst element's ulp distance are reported beside it. Each block
(one step, one layer) gets one verdict: `exact`, `clean` (within its rule), `tie`
(explained by tie codes) or `fail`. The verdict is per block, never a percentile over
blocks.

## The teacher-forced check

At each checked step `s` and layer `l` the emulator's layer is fed the kernel's own
`block_in[s, l]` and the kernel's own K/V history (the loaded prompt part plus the
kernel's appends of earlier steps). Its prediction is compared with the kernel's
`block_in[s, l + 1]`, its K/V append and its taps. The head is fed the kernel's final
block input and its argmax compared with the kernel's token (equal, or a **logit tie**:
the kernel's token within `head_tie` of the emulator's top logit). `head_tie` is not the
free-running `logit_tie`: here both heads see the same state, so their logits differ only
by the head's own float error, and a runner-up farther behind than that is a wrong
token. Logit ties have a budget like code ties: the binomial quantile over the tokens
judged at the declared `head_tie_rate` (else at the share of steps whose top-2 margin lies
within `head_tie`, an upper bound); the token line prints the count against the allowed
count. A head defect that acts only within the head's float error is below what this
check can see. Each step's block
input of layer 0 is compared with the emulator's embedding of the token fed, so a wrong
token fed back fails at the step that received it. The guarded regions are compared with
the loaded image at the end. `--steps` chooses the steps (`all`, `0-3`, `0,5,9`,
`first:4,sample:16,seed:1`). A check of a subset never reads as a full pass: its verdict
is `PASS ON A SUBSET (steps a-b of N)` (or `k of N steps`), exit 3, and its record carries
the steps checked and the run's total and is marked a subset in the dossier.

**The kernel's own head probes** (roles, where declared). `token_fed`: the step input is
compared with the embedding of the token actually fed. A run fed tokens other than its own
outputs (teacher forcing on the card, a prefill) is a **forced-token run**, and it is
**declared, never inferred**: `run.json` says `forced_tokens = "all"` or lists the steps.
Then its verdict reads `PASS, FORCED TOKENS (N of M steps)` (exit 3), its record note
starts `FORCED TOKENS:`, and the free-running comparison does not apply. A step whose token
fed differs from the previous step's output without that declaration is a failure ("token
fed at step s is not the token produced at s-1 and the run does not declare forced
tokens"): it is what a defect in the feedback path looks like, and inferring "forced"
from it would switch off the one rung that sees that path. Without the probe a forced run
fails its step inputs, since what was fed is unknown; a declaration without the probe is a
gap. `head_codes`: the head's input codes
are judged as a block's codes (ties forced, defects fail the token), and a per-step zero
point probe of the head's quantiser is compared. `top2_values` and `top2_ids`: the
kernel's token must be its own top-1 id, the two ids must differ, and its two logits
must equal the emulator's at those ids under the probe's class rule.

### Clamp bounds the data reach

A code past the declared clamp is a defect, but a wrong clamp the data never reach leaves
no trace in them. The check therefore names, per quantiser and bound, a bound the
emulator's codes did not reach over the checked blocks and heads: `clamp: attn_in_quant:
upper bound not reached (largest code seen 187 of 255)`. It is a line, not a verdict:
the bound is unchecked by this run, as an unexercised rounding rule is (`check.json`'s
`clamp` list holds every bound with its reach).

### Ties

A **tie** is a code off by exactly one at an element whose emulator value lies close
enough to the rounding boundary between the two codes (`k + 1/2`) for the declared
upstream error to have moved it across: within the **tie limit**
`min(eps_code, tie_k * delta)`. `delta` is the quantiser's `delta_code`, the largest error
in code units the arithmetic upstream of it allows (else the upstream class's own bound:
`block_rel * qmax` for `fp-library`, the ulp bound for `fp-basic`, zero for `exact`: an
exact path allows no tie at all). `eps_code` is only an outer bound. Anything else that
differs is a **defect**: a difference of two or more, an off-by-one farther from the
boundary than the tie limit, or past the clamp.

**Why `tie_k` is small (default 2).** An element whose value carries an error `e` can
change code only if it lies within `|e|` of a boundary, so a genuine tie never lies farther
than the error itself: by the error model the limit is `delta`. `delta_code` is a measured
envelope (the largest error seen over a finite sample), and `tie_k` leaves room for the
sample's tail; it is not room for a systematic error. A code flipped at ten times the
declared error is a defect, whatever `eps_code` says.

- **With a tap**, the kernel's codes are compared directly, in the order the layer rounds
  them. Ties are forced into the emulator and the layer recomputed; the codes downstream
  must then agree and the float probe meet its rule. A tie that does not explain the
  difference does not save the block.
- **Without a tap**, the explanation search tries, greedily, the candidate codes within the
  tie limit of a boundary at the unobserved quantisers, nearest first, and keeps the flip
  that most reduces the observed code differences and then the block error, at most
  `max_tie_flips` codes in all. A block still outside its rule fails with the best
  residual reached. The search fits up to `max_tie_flips` codes to the kernel's own
  output; in a run where every block already carries a defect it can turn an occasional
  block into a tie block, so a failing run is read by its first failing block.

Every tie is listed with its step, layer, quantiser, element, value, margin, both codes and
how it was found.

**A code outside the declared clamp** is a defect wherever it is, whatever the emulator
computed. **With a tie limit of 0** (an exact upstream: `delta_code = 0`, or upstream
`exact`) no differing code is a tie; a code that differs at an exact half, across that
half, is reported as `rounding rule differs at an exact half` and fails its block.

### The tie budget

Ties are not defects, but many of them are a sign. An element whose value carries an
error `e` flips when its fractional part lies within `|e|` of the boundary on the side the
error points to: for a uniform fractional part a chance of `|e|`. The expected tie rate
per code is therefore the **mean** upstream error in code units, at most `delta`. A study
that has measured that mean (with every code forced equal, the emulator's and the
kernel's values compared) declares it as `tie_rate`; without it the budget uses `delta`,
an honest but loose bound, since the largest error is far above the mean. Per quantiser
the check takes the binomial quantile at the declared confidence over the codes checked
and fails the run when the ties exceed it. The output line gives, per quantiser, the ties
with their directions, the codes checked, the bound and **the bound as a factor of the
expected count**, the observed rate against the declared one, and the tie limit:

```
    o_in_quant: 7 ties in 65536 codes (2 up, 5 down), at most 26 allowed, 2.0x the expected 13.1 (rate 0.00011 against 0.0002 from tie_rate; tie limit 0.009 code)
```

The budget scales with the codes checked, not with run length or context length: its
slack is about three standard deviations, `3 * sqrt(expected)`, so a longer run sees a
smaller excess.

### The direction test

Genuine ties fall on both sides of the boundary about equally: the kernel's code above
the emulator's as often as below. A systematic bias (a kernel that rounds `v + b`, a scale
off in one direction at one quantiser) puts them on one side. Per quantiser, once there
are at least 10 ties, a two-sided sign test below 1e-3 fails the check with "ties are
one-sided at Q: N up, M down"; all of 11 on one side is the smallest one-sided count that
fails. It catches a one-directional error whose flips stay within the tie limit and whose
number stays within the budget. It does not catch a symmetric excess (more noise in both
directions: that is the budget's), a bias whose effect changes sign with the value (a
scale error moves positive and negative values in opposite directions, and so splits up
and down), nor any bias at a quantiser with fewer than 10 ties.

**What tinydec shows** (K1 with a planted `v + b` at one quantiser, 256 steps, four
prompts, taps): `b = 0.004` code fails on every prompt at every quantiser tried (defects
beyond the tie limit, the rate, and the direction). These are measured floors on given
prompts, not guarantees (set A: the 4 prompts the check was built with; set B: 8 fresh
prompts chosen independently of it):

| Bias, 256 steps | Caught |
|---|---|
| 2e-4 code at `down_in_quant` | 4 of 4 of set A; 7 of 8 of set B |
| 1e-4 code at `down_in_quant` | 3 of 4 of set A; 2 of 8 of set B |
| 5e-4 code at `o_in_quant`, `kv_quant`, `mlp_in_quant` | 4 of 4 of set A; at `o_in_quant` 7 of 8 of set B |
| 2e-4 code at `o_in_quant` | 2 of 4 of set A; 1 of 8 of set B |
| 1e-3 code at `o_in_quant` | 8 of 8 of set B |

A smaller bias than the floor is not caught by a run of this length: it moves fewer codes
than the budget's slack, which shrinks relative to the expected count as the run grows.

**The sign-following blind spot.** A value biased as `v + b * sign(v)` (an error that moves
values away from zero, as a scale too large does) flips codes up for positive values and
down for negative ones: the direction test sees a balanced count, and only the budget is
left. On set B's prompts it passes up to about **3e-4 code** at `o_in_quant` and
`kv_quant` (6e-4 caught on 7 of 8, 1e-3 on all) and **1e-4 code** at `down_in_quant` (3e-4
caught on all). That is about a three-thousandth of an LSB.

## The rounding rule at exact halves

The two round-to-nearest rules (`half_even`, `half_away`) differ only at an exact
`k + 1/2`. Float data rarely hold one, so a run's own values seldom exercise the rule: a
kernel rounding half away from zero can pass every block. Three things close the gap:

- **The run's own halves.** The check counts, per quantiser, the emulator's values at an
  exact half over the checked blocks, and how many of them sit at a quantiser whose codes
  the run dumps (there the two rules were compared). The verdict block prints, per
  quantiser, `checked on the kernel's rule vector (N halves)`, `exercised by this run at N
  observed halves (codes compared)` or `not exercised by this run (N halves seen)`.
- **The kernel's rule vectors** are the kernel's own report. A run directory may carry,
  per quantiser, `rules/<Q>.npz`: exact halves `v` and the kernel's codes for them at zero
  point 0. The check feeds the same values through the emulator's quantiser (the injection
  hook: the framework replaces the values `codes()` would round) and compares; a
  difference fails the run (`rounding rule differs at an exact half at Q: N of M codes of
  the kernel's rule vector differ`), whoever produced the vector. A vector **exercises**
  the rule only when `run.json` declares it produced on the datapath
  (`rule_vectors_source = "datapath"`: the values driven through the kernel's own
  quantiser, as a rule-vector mode of the kernel or its C simulation would) and it holds
  exact halves of both parities (the two rules differ at one parity on each side of zero)
  with at least one compared code. The line prints the declaration: `kernel-reported rule
  vector (produced by: datapath | model | undeclared, source declared in run.json; N even and
  M odd halves)`: the source is the run's own word, not verified. A vector
  computed from the declared rule (`"model"`) agrees with the emulator by construction and
  proves nothing about the datapath. The standard vector is `k + 1/2` for `k` from `qmin`
  to `qmax - 1` (at most 4,096, spread over the range), which holds both parities and both
  signs.
- **The rule self-test** (always): the emulator's codes for the standard vector against
  the declared rule computed independently (floor and fraction, not `rint`). It catches
  an emulator that does not follow its own declaration (a `codes()` override, a rounding
  of its own); it says nothing about the kernel.

**A soft verdict where it matters.** At a quantiser whose tie limit is 0 (an exact
upstream, `delta_code = 0`, where the rule alone decides the codes) a rule this run did
not exercise softens the verdict: `PASS, ROUNDING RULE NOT EXERCISED at: Q1, Q2` (exit 3,
record note prefix `ROUNDING RULE NOT EXERCISED:`). A manifest may name, per quantiser,
evidence that covers the rule elsewhere: `rule_evidence = "<record id>"` (the framework's
id form, `YYYYMMDDTHHMMSS-xxxxxx`) or `"sha256:<64 hex digits>"` (a file); any other form
is a manifest error (exit 2). The check looks a record id up in the study's records
(`results/records.jsonl` of the study around the manifest). When it finds an ok record
of a unit at a simulation tier or higher (`sim_c`, `cosim`, `sim_rtl`, `sim_gate`,
`fpga`), the line says `covered by record <id> (ok, tier T, unit U; found in the study's
records)` and the verdict is not softened for that quantiser. Otherwise (a file digest,
an id not found, a record not ok or at a lower tier) the line says `covered by <ev>
(declared; why not resolved)` and the verdict reads `PASS, ROUNDING RULE BY DECLARED
EVIDENCE at: Q` (exit 3, record note prefix `ROUNDING RULE BY DECLARED EVIDENCE:`): a
declaration alone does not make a plain pass. The record's own content (that it tests
the rule) is the study's claim; the check verifies its id, status, tier and unit only.

The `round_rule` control is caught only by the kernel's data: by a block whose dumped
codes sit at an exact half, or by the kernel's rule vector. Without either it is reported
not caught, with the halves the run held (`this run holds N exact halves at Q (M where its
codes were compared) and no rule vector for it`), so a reader sees why.

## Negative controls

A check that passes says nothing until something wrong is shown to fail it. Every check
runs the manifest's default controls (`--controls all` adds one of each kind from the
library, `--controls none` runs none). A control plants one fault **in the emulator** and
re-runs the check on the same run directory, stopping at the first judgment that fails
there and held in the clean run.

| Control | Fault | Stands for |
|---|---|---|
| `swap_rows:op=O,rows=A,B[,layer=L]` | two output rows of a linear op swapped | a lane or row mapping error |
| `scale_lsb:op=O[,row=R]` | one output row's scale off by one LSB of the op's scale format | an off-by-one in scale rounding |
| `round_rule:Q=half_away` | the other rounding rule at one quantiser | a rounding-rule mix-up |
| `drop_append[:layer=L]` | the layer's K/V append missing when it attends | an appender error |
| `shift_pos[:delta=D]` | the position off by `D` | position bookkeeping |
| `f64:op=O` | one float32 op done in float64 | an emulator in the wrong precision |

A control is **caught** (with the step, layer and probe that caught it and the error it
produced there), **not caught** (a blind spot of the check at this tolerance, with the
largest error it produced) or **not applied** (it names an op the emulator lacks, or
changed nothing: a gap). Each control's entry also says how many blocks its run judged
before it stopped. The **separation line** sets the clean run's largest block error, the
rule and the smallest error among the controls caught side by side, and flags a rule
that does not lie between the first and the third.

A pass whose controls were not all caught, or that ran none, reads `PASS, SENSITIVITY NOT
SHOWN for: ...` and exits 3. It never reads as a plain pass.

## Free-running tokens

The emulator also decodes on its own from the run's prompt state. Tokens are never a pass
criterion by themselves: a lane swap can leave every token unchanged, and two correct
sources part at the first near-tie. The first divergence, if any, is **explained** when
every step before it and the step itself were checked teacher-forced and passed, and the
emulator's top-2 margin on the kernel's own state there is below `logit_tie`. An
unexplained divergence fails the check. When a step before it was not checked (a
`--steps` subset), the divergence is `NOT JUDGED: steps before it were not checked`, a
gap, never "explained". Later differences are not judged: the two texts have parted.

`logit_tie` has to cover the drift between the two states: after the first tie the
emulator's own K/V history differs from the kernel's, and their logits part by more
than either state's last bits. It is therefore a measured declaration (tinydec: below),
and at its value about one decode step in nine of a clean tinydec run (up to one in six)
has a top-2 margin small enough for a divergence there to be explained. The check's own
free-running line says so whenever it explains one ("a margin this small occurs at N % of
this run's checked steps, so this explanation is weak evidence"). It is not a backstop for
quantiser or head defects; the tie limit, the budgets and the direction test are.

## Measuring the tolerances

`asp bridge system measure MANIFEST RUN_DIR ... --out FILE` runs the procedure tinydec's
declarations came from, on run directories, and writes a measurement file (format
`system-measure` 1). Per step and layer, the emulator fed the kernel's own state:

1. the observed quantisers' codes are forced to the kernel's, in the order the layer
   rounds them, and the off-by-one codes at each quantiser are counted with every
   quantiser before it already forced (the tie rate);
2. where the run carries a quantiser's `values` probe (the kernel's values before
   rounding, in code units), `|kernel value - emulator value|` with every code forced: its
   largest value (the `delta_code` envelope) and its mean (the expected tie rate);
   without one, the ties' largest margin, a lower bound;
3. the block error of the next block input with every code forced;
4. the head: the emulator's logits at the kernel's top-2 ids against the kernel's top-2
   values, where dumped; the teacher-forced logit ties seen;
5. the top-2 margin on the kernel's state at each run's first free-running divergence.

The file names the emulator's digest and each run by its `run.json` digest, its workload
and **the kernel that produced it** (from `run.json`: the executor, the kernel's name and
its digest or build id, or the card's xclbin digest; `unidentified` when it names none),
and gives the declarations the documented factors suggest (`delta_code` the
largest error, `tie_rate` twice the mean, `block_rel` 2.2 times the largest block error,
`head_tie` twice the largest head error, `logit_tie` 1.15 times the largest divergence
margin).

**Bias signatures.** With a quantiser's values the measurement has its signed errors, and
it looks for what a defect leaves and a float error does not: a mean error at least a
quarter of the largest (a constant shift dominates; clean tinydec shows 1 to 7 %), or a
one-sided or sign-following mean error at least half the mean |error| that does not grow
with the value (the smaller half of `|v|` showing at least half the larger half's error).
A scale error is sign-following too, but it grows with `|v|`, and is not flagged; it is
measured. Without values (codes only, or fewer than 1000) the bias is not checked, and
`measure` says so per quantiser. A quantiser with a signature gets **no suggested
declaration**
(`BIAS SIGNATURE: ...; no declaration is suggested`), and a check whose cited measurement
shows one counts it a gap.

A manifest cites the file as `[system] measurement = {file, sha256}`. The check then
reports `tolerances: calibrated on N runs of <kernel> (file, sha256 ...)` when the file
has that digest, was made with the same emulator, shows no bias signature, and **covers**
the declarations: every declared bound at or above the measured value. Otherwise the check
says why and counts it a gap (exit 3). A measurement covers a declaration only if it holds
an entry for it: every declared quantiser, the block probe, the head where `head_tie` is
declared above 0 (the measured runs must dump the top-2 logits), the divergence margins
where `logit_tie` is; a declaration with no entry is named ("kv_quant not measured (no
entry in the measurement)"). A cited file that is not a measurement (not JSON, not an object,
a key missing, a non-number where a number belongs) is a usage error: one line, exit 2.

### Self-calibrated tolerances

A measurement taken on the kernel under check is a calibration of that kernel, not
independent evidence: a defective kernel measured on itself covers its own defect. The
identities are what each `run.json` declares, and the line prints both, each marked
`(declared in run.json)`: `calibrated on N runs of <measured> (declared in run.json; file,
sha256 ...); checked run: <checked> (declared in run.json)`. Two runs are the same kernel
when their digests (the kernel's `sha256` or `build_id`, or the card's xclbin digest) are
equal, whatever their names or executors; a run on either side without a digest leaves
the identity unverified, which counts as the same kernel. Then the line ends `:
SELF-CALIBRATED (the same kernel digest as the run under check; ...)` or `(identity
unverified: ...)`, and the verdict is `PASS, TOLERANCES SELF-CALIBRATED` (exit 3, record note prefix)
unless every declaration lies within its **class ceiling**, what the arithmetic class
itself bounds so that a calibration cannot have widened it:

| Class | Ceiling |
|---|---|
| quantiser with an `exact` upstream | `delta_code` and `tie_rate` 0 |
| quantiser with an `fp-basic` upstream | at most 4 ulp at the largest code (`4 * 2^-23 * max(|qmin|, |qmax|)`): an fp-basic path in the kernel's order is bit-equal, and 4 ulp leave room for a declared reassociation of a short sum |
| quantiser with an `fp-library` upstream, `fp-library` block probe | none: the library's error is what was calibrated |
| `fp-basic` block probe | at most 4 ulp |
| `head_tie`, `logit_tie` | 0 |

Within the ceilings a self-calibrated check may pass plainly: the declarations say no more
than the arithmetic class does. tinydec's own `measurement.json` was taken on K1, the
kernel its tests check, so tinydec does not cite it (its checks read "declared, not
measured"); a copy that cites it reads `PASS, TOLERANCES SELF-CALIBRATED`.
The output guard applies to `--out`; a study commits the file beside its manifest.

Runs made under an earlier version of the manifest are measured (their probes must still
match it), since citing the measurement changes the manifest; each run's manifest digest
is recorded.

## How a study reaches exit 0

Exit 3 is the honest result of a check that leaves something unshown, and it is the clean
result of the reference kernels as they stand (tinyasym, and the exact toy configurations of a
decode-step transformer kernel built with this framework).
Its record stays `ok: true`, with the verdict in its note (decided 2026-11-27), and `asp
next` lists it: for each point (run checked, executor tier) whose latest system-check
record is a soft pass, one step that blocks nothing, naming each verdict, its detail (the
steps checked, the controls caught, the quantisers named, the gaps) and what would lift
it, as the list below says (`bridge.system.record.soft_verdicts`). `PASS WITH GAPS` is one
of them, and a pass whose verdict leads with another qualifier lists its gaps at the end of
its record note (`; gaps: ...`), so they are named too. A later plain pass of the point
removes the step; a later soft pass replaces it with its own. The phrases are one set
(`bridge.system.verdicts`), written by the checker and read by the record, `asp next` and
the dossier; the tests read them back from records the real check produced, verdict by
verdict. Two runs whose `run.json` declare the same workload name are one point: the
later one's check stands for both.
A plain `PASS` needs all of:
- **the rounding rule exercised** at every quantiser with a tie limit of 0: exact halves
  of both parities observed in the run's compared codes, or the kernel's own rule vector
  produced on its datapath (`rule_vectors_source = "datapath"`), or a `rule_evidence`
  record the check finds in the study's records (an ok unit record at a simulation tier
  or higher);
- **tolerances not self-calibrated**: declared and not cited, or cited from a measurement
  of another kernel's runs (another digest), or within the class ceilings;
- **every default control caught** (else SENSITIVITY NOT SHOWN);
- **every step checked** (else PASS ON A SUBSET);
- **no forced tokens** (else FORCED TOKENS), and declarations not loose against the
  budget (else DECLARATIONS LOOSE).

## Declared, not measured

Unless a cited measurement covers them (above), every tolerance is a declaration, and the
verdict block and the record say "tolerances declared, not measured". A declaration can buy slack a defect uses: with `eps_code` 5e-2, `delta_code`
3e-3, `tie_rate` 1e-2 and `tie_k` 20 a value biased as `v + 4e-3 * sign(v)` stays within
every rule. The check therefore compares each quantiser's declared rate with what the run
shows and flags `DECLARATION LOOSE at Q: observed r against declared R` when the expected
count is at least 10 times the ties seen plus one (`(observed + 1) * 10 <= expected`). A
loose declaration turns a pass into `PASS, DECLARATIONS LOOSE at: ...`, exit 3.

The factor 10: a declaration measured as tinydec's were sits at about twice the mean rate,
so a clean run shows about half its expected count; 10 leaves a factor 5 of room for a
short run and a quiet prompt. For a correct declaration the chance of the flag is
`P(X <= expected / 10 - 1)` for a binomial count, below 1e-6 from an expected count of 20,
and the flag cannot fire below an expected count of 10, so a short run is never flagged
for having seen no tie. It flags declared slack only where the run has enough codes to
show it.

## Two runs byte for byte

`--against RUN_DIR2` compares two runs of the same plan on two builds of a design whose
logic after reset is meant to be equal (a relink with another floorplan or reset tree, a
new mode run at an old mode's settings). Every probe, the prompt state and every guarded
read-back must be byte-equal; the first difference is named by probe and index.

## What a check writes

- `check.json` (format `system-check` 1): the inputs and their digests, the command line
  and the exact re-run command, the tolerance tables as applied, every block's verdict and
  errors, every tie, every defect, every control, the separation line, the divergence and
  the metrics the record carries.
- `check.md`: the same as tables.
- Inside a study, one record per run (`--no-record` writes none): `link: function` at the
  executor's tier, the marker `tools.system_check = "1"`, the digests that bind it. The
  record kind is not yet part of the results contract (below). The dossier
  lists these records in a table of their own ("System checks") and in no other table,
  answer or check.

The documents go to `--out DIR`, by default `<study build dir>/system/<run name>/`. An
output path inside a checkout of the framework, the injector or the study template is
refused (exit 2); the checkout is told by its top-level package marker, not its name.

Exit codes (`agentsparse/exits.py`): 0 pass; 1 a failure, or nothing judged (`NO
VERDICT`, `ok: false`); 2 bad inputs (a manifest problem, a run that did not complete, a
digest that differs, a member of the run directory missing or unreadable, an output path
inside a tool repository), always one line and no traceback; 3 a pass with gaps (an
optional probe missing, a control not applied, a divergence not judged, a cited
measurement that does not cover the declarations), with sensitivity not shown, with loose
declarations, on a forced-token run, or on a subset of the steps.

## The reference kernels: tinydec and tinyasym

The framework's tests use `tinydec` (`tests/fixtures/system/tinydec/`), a toy decoder of
our own with random seeded weights and no checkpoint: 2 layers, `d_model` 64, 4 query
heads over 2 K/V heads of 16, an MLP of 128, a vocabulary of 512. Its arithmetic exercises
every class: int8 weights with an 8-bit-mantissa per-row scale and int8 per-token
activations with integer products summed exactly (`fp-basic` epilogue), RMSNorm with a
square root, softmax and SiLU with `exp` (`fp-library`), a rotary table, int8 K/V codes
appended to the cache (`quantiser`), the embedding and the argmax (`exact`).

- **K0** (`model/tinydec_emu.py`) is the emulator.
- **K1** (`kernel_k1.py`) is a NumPy stand-in for the kernel: the same ops in float32,
  except its `exp` (range reduction and a degree-5 polynomial), its reciprocal square root
  (an 8-bit seed and one Newton step) and its tree-ordered RMSNorm sum. It differs from K0
  the way a kernel differs from its emulator: last bits in the library paths, carried into
  the block outputs through the per-token scales, and genuine ties at the quantisers. It
  writes run directories, and it carries planted defects for the tests: a lane swap, an op
  through float16, a value with symmetric noise, a value rounded as `v + b`, a code flipped
  at a chosen margin, codes moved by one or two, a wrong token fed back, ties at the head
  broken to the later index, a write into the guarded region.

**Its declarations are measured, not guessed** (`system.toml`, which cites
`measurement.json`: `asp bridge system measure` over 8 K1 runs of 256 steps that dump their
values probes, so every check of tinydec reports its tolerances as measured):

- `delta_code` and `tie_rate` per quantiser: with every quantiser's codes forced to K1's
  (so only the local float error is measured), `|K1 value - K0 value|` over 16 prompts of
  256 steps. The largest error sets `delta_code` (rounded up: `o_in_quant` 6e-3,
  `down_in_quant` 2.5e-3, `mlp_in_quant` 2e-3, `kv_quant` 1.2e-3, `attn_in_quant` 5e-5);
  about twice the mean error sets `tie_rate` (2e-4, 3e-5, 5e-5, 1e-4, 5e-6). The mean
  error is the expected tie rate, and the measured rates agree with it (`o_in_quant` 1.0e-4
  mean error, 9.5e-5 ties per code). `eps_code` is 1e-2 everywhere, an outer bound only;
  `tie_k` is 1.5.
- `logit_tie` 4e-2: genuine free-running divergences over 40 prompts of 512 steps had
  top-2 margins on the kernel's state up to 0.035 (median about 0.006); a smaller value
  fails clean runs.
- `head_tie` 2e-4 and `head_tie_rate` 1e-4: on the kernel's own state the two heads'
  logits differed by up to 7.5e-5 over 40 prompts of 512 steps when the head's codes
  agreed, so a top-2 gap moves by at most about 1.5e-4; no step of those 20480 had a
  teacher-forced logit tie. The head's codes disagreed at one step in 20480 (a tie at its
  quantiser, moving the logits by 1e-2); such a step at a near-tie would fail the token
  check, a chance of about one in a million steps that is accepted, not explained.
- `block_rel` 1e-4: the largest clean block error over those prompts is 4.6e-5. The
  weakest default control, `scale_lsb:op=o_proj` (one LSB of an 8-bit-mantissa scale on
  one of 64 rows: the smallest scale error that format can have, not a size chosen to be
  caught), leaves 1.6e-4 to 4.8e-3 depending on the prompt. The rule lies a factor 2.2
  above the clean error and 1.6 below the weakest control on the worst prompt; the
  separation line prints both and is flagged if they ever cross.

With these declarations a clean 512-step run's tie budget is two to three times its
expected count and within about three times what clean runs show: at `o_in_quant` at most
26 ties allowed where 16 clean prompts showed 3 to 11. Before these declarations the same
run allowed 456.

The tests show clean K1 runs passing on eight prompts with genuine ties recognised by tap
and, without taps, by search; every default control caught at step 0 with its layer
named and its run stopped at its first new failure; a lane swap failing its block at the
step and layer it was planted; a value rounded as `v + 0.004` failing on four prompts; a
bias of 5e-4 code failing on rate and direction with no single defect; a code flipped at
margin 0.03 every other step failing at every flipped step, with taps and by search;
symmetric noise failing on rate alone; a two-code difference read as a defect; a wrong
token fed back failing the step that received it, its divergence unexplained; a
divergence at an exact logit tie explained; a subset of steps reading as a subset.

**tinyasym** (`tests/fixtures/system/tinyasym/`) is the second reference kernel, for what
tinydec does not have: per-token asymmetric activation codes `clamp(rne(x * inv) + z, 0,
255)` with the zero point a probe per vector (and a power-of-two `inv`, so that inputs on a
grid of 1/256 land on exact halves often), three histories (key codes, value codes and a
per-token value-scale code clamped to `[1, 65535]`), and the head's codes, zero point and
top-2 logits as probes. Its stand-in is the emulator's own arithmetic, so every path is
exact (`delta_code = 0`, the block probe `fp-basic` at 0 ulp). Its planted defects: the
shifted-value rounding `rne(v + z)` (caught at the exact halves with odd `z`, as a rule
difference), half away from zero where the data hold halves (caught) and where they hold
none (passes, the verdict saying `not exercised by this run (0 halves seen)`, until the
run carries rule vectors: then it fails), a zero point dumped one off, a value-scale code
written below its clamp, forced tokens (with the `token_fed` probe: `PASS, FORCED
TOKENS`; without: the step inputs fail), a head code and a top-2 logit dumped off.

Two things tinydec shows about the check itself:

- **A per-token quantiser right after a normalisation sees almost no tie.** The
  normalisation's error is a common factor of the whole vector, and the per-token scale
  divides it out; ties there come only from last-bit rounding. Ties appear where an
  elementwise error precedes the quantiser (after softmax or SiLU) or where the scale is
  fixed (the K/V codes).
- **`round_rule` is a blind spot of float data.** The two round-to-nearest rules differ
  only at an exact `k + 1/2`, which tinydec's float values never hold, so the control
  changes nothing visible in the run, and the check reports it not caught with the halves
  it saw (0). The kernel's rule vectors are where the rule is checked (tinyasym shows
  both cases).

**Op declarations per configuration** (`configure_op`, above) replace a second emulator
class when two configurations differ only in an op's scale format or class.

```
python -m pytest tests/test_system_check.py tests/test_system_formats.py
```

## Its records (not yet in the results contract)

> The results contract does not define this record kind yet; this section is what the
> code writes, drafted as the contract's future section "System checks". The dossier
> lists these records in their own table, and no other table, answer or check reads them.

A run of a whole kernel judged step by step against the study's emulator
(`asp bridge system check`, `agentsparse.bridge.system`) is **one record per run
directory judged**: `link: function`, `tier` of the executor that wrote the run
directory (`emulator` -> `model`, `csim` -> `sim_c`, `rtl` -> `sim_rtl`, `card` and
`host` -> `fpga`), `unit` the manifest's system name, `workload` the run's declared
workload (`run.json`), else the run directory's name. Metrics: `steps_checked`, `steps_total`, `subset` (true when `--steps` left steps
unchecked), `blocks_checked`, `blocks_exact`, `blocks_clean`,
`blocks_tie`, `blocks_failed`, `ties`, `ties_tap`, `ties_search`, `tie_margin_max`
(codes), `ties_expected_max` (the sum of the per-quantiser tie budgets),
`ties_one_sided` (quantisers whose ties failed the direction test), `declarations_loose`
(quantisers flagged loose), `tolerances_measured` (true when a cited measurement covers
the declarations), `forced_steps` (steps fed a token other than the kernel's own),
`halves_seen` and `halves_observed` (exact halves among the emulator's values, and those
where the kernel's codes were compared), `rule_vectors_checked`, `rule_unexercised`
(quantisers whose rounding rule this run did not exercise),
`exact_mismatches`, `argmax_equal`, `logit_ties`, `logit_ties_allowed`, `tokens_failed`,
`guard_bytes_changed`,
`block_err_{median,p95,max}`, `controls`, `controls_caught`, `weakest_control_err` (the
weakest caught control's relative block error, whatever the probe's class),
`weakest_control_ulp` (its ulp distance; the separation line of an `fp-basic` probe is in
ulp),
`divergences`, `divergences_explained`, `divergences_not_judged`,
`first_divergence_step`,
`divergence_margin_min`, `divergence_explain_share` (the share of checked steps at which a
divergence would be explained), `judgments`, `bit_exact`; a comparison of two runs byte for byte
(rung `4b`) `probes_compared`, `probes_equal`, `bit_exact`. `tools`: `system_check = "1"`
(the marker), `rung` (`1` a C simulation, `3` another executor, `4b` a pair), `executor`,
`manifest_sha256`, `emulator_sha256`, `audit_record` (`none` until an audit record
exists), `layout_sha256`, `plan_sha256`, `images_sha256`, `rundirs_sha256`,
`tolerance_rule`, `controls_run`, `kernel`, `system_verdict` (the verdict itself; a reader takes it from there, and from the note only
for an older record) and,
at tier `fpga`, the identity of "Card
runs" (`identity_unverified` when the run directory names none). `ok` follows the
check's verdict: false when any block, step input, token, guarded byte, tie budget or
free-running divergence fails, and false when nothing was judged (no verdict); a pass
whose negative controls were not all caught, or that ran none, has `ok: true` and a note
that starts `SENSITIVITY NOT SHOWN:`; a pass on a subset of the steps has `ok: true`, a
note that starts `SUBSET:` and `metrics.subset` true, and the dossier marks it as a check
of a subset only; a pass with loose declarations has `ok: true` and a note that starts
`DECLARATIONS LOOSE:`; a forced-token run's note starts `FORCED TOKENS:`. Every note ends
with the tolerances' source: "tolerances declared, not measured", or "tolerances measured
(file, digest, N runs)" when a cited measurement covers them. The dossier lists them in a table of their own
("System checks") and in no other table, answer or check; `asp next`, the design
browser and the flow's repeat check leave them out (`dossier.evidence.is_call_path_run`),
except that `asp next` lists a soft pass (below).
`asp results validate` reads a system check stamped `ok: true` whose metrics show a
failed block, token or guarded byte, an unexplained divergence or no judgment as a
misread record.

**Not drafted here:** the reading of an `accuracy` record at tier `fpga` (task scores
from the card against the emulator), which the design note also asks for; no producer in
this version writes one.
