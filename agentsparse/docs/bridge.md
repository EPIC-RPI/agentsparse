# The algorithm bridge: captured tensors into the hardware flow

Contract: `docs/contracts/bridge.md`. Package: `agentsparse.bridge`. The bridge
checks two things. First, the unit you build computes what the policy evaluated on the
model computes, on the model's real data. Second, the accuracy reported for the policy is
the accuracy of the integer design you build.

Running example: `topk_activation` on TinyLlama's `down_proj` against the `topk-matvec`
unit, a top-k column-select matrix-vector unit built as a study of its own (the
framework's operator version of it is `agentsparse/harness/operator/units/topk_matvec/`).

The same question asked of a whole kernel, step by step against an emulator with its
arithmetic, is `asp bridge system check` (`docs/system-check.md`).

## 1. One specification for both sides

Put `spec.json` at the study root:

```json
{"format": 1,
 "params": {"K": 704, "N_IN": 5632},
 "quant": {"input":  {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"},
           "weight": {"dtype": "int8", "scheme": "symmetric", "scale": "per_row_absmax"}},
 "arithmetic": {"cell": "exact"}}
```

- Every name in `params` must exist in `model/config.py` `PARAMS`. `finalize()` takes
  those names from the file, so the study's base point becomes `K=704, N_IN=5632`. After
  you add or change `spec.json`, run `asp regress --regen` once: the committed header is
  now stale.
- The injector fills policy fields from `params` case-insensitively (`K` fills `k`).
- Use `per_row_absmax` for a unit that sees one vector at a time. A `per_tensor_absmax`
  input scale spans a whole forward call, so it cannot be recomputed from a capture
  (`bridge.quantize` refuses and asks for the capture's own scale).
- State the tie rule in `contract.md` (topk-matvec: "ties to the lower index"). That is
  the policy's `tie="low_index"`.

## 2. Accuracy of the integer design (injector)

```bash
tmi eval -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -t wikitext --limit 8 --max-length 2048 \
    --batch-size 1 --spec @identity.json --spec @topk704.json --spec spec.json --output-dir fxp
```

Each result document carries a `record` block (`link: accuracy`, `tier: eval`).

**An arithmetic cell's twin** is named the same way everywhere (contracts `bridge.md` and
`harness.md`): `"arithmetic": {"cell": "module:function", "params": {"K": 4}}`, the twin
called as `function(a, b, K=4)`, `module` imported with the study's `model/` and the cell
sidecar's directory on the path. For a replay cell, `asp replay eval` writes that
specification from the sidecar at each `--set` / `--grid` point, runs `tmi eval` with the
path set (no hand-set `PYTHONPATH`), the cell only on `--layers`, and records the results
with the exact cell as the baseline of every point:

```bash
asp replay eval --cell hw/rtl/mul_or_sm.toml --grid K=4,8 --set CORR=0 --layers 10 \
    -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 --include '*mlp.down_proj'
```

## 3. Capture the real tensors (injector)

```bash
tmi capture -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 --target model.layers.10.mlp.down_proj \
    --samples 50 --weight-rows 64 --policy @topk704.json --spec spec.json --out captures
```

This writes `captures/model.layers.10.mlp.down_proj.{npz,capture.json}`, holding the float
arrays, the integers the fixed-point path used (`input_int`, `weight_int`, scales; under
law `vllm` also `input_inverse`, the reciprocal the input codes were made with: capture
format 2, 2026-11-24, which `bridge.check` uses for a per-tensor input), the policy's
`selected` and the exact accumulator `output_int`. Inspect and check it:

```bash
asp bridge info  captures/model.layers.10.mlp.down_proj
asp bridge check captures/model.layers.10.mlp.down_proj   # spec agreement + bit-exact quantization
```

From Python, the same checks are a few calls:

```python
from agentsparse import bridge

cap = bridge.load("captures/model.layers.10.mlp.down_proj")  # a validated Capture
spec = bridge.spec(".")                                        # the study's spec.json
ints = bridge.quantize(cap.arrays, spec)   # input_int, input_scale, weight_int, ...
report = bridge.check(cap, spec)           # bit-equal to the capture's own integers
```

`cap.arrays` maps role to array and `cap.manifest` is the parsed `.capture.json`.

`check` re-quantizes the float arrays under the study's spec and compares the result bit
for bit with the capture's integers. The comparison fails on a *scale rounding*
difference. The injector computes `absmax / qmax` through torch, and on CUDA torch
multiplies by the float32 reciprocal instead of dividing, so the result can differ from a
CPU run by one ulp. The real layer-10 capture (CUDA) differs on 4 of 50 input scales and
1 of 64 weight scales, and that moves 1 of 281,600 input integers and 6 of 360,448 weight
integers. `check` reports which rule reproduces the capture (`scale_rounding=reciprocal`
for CUDA, `div` for CPU). With `--scale-rounding div` it fails and names the first
mismatching element.

The codes follow the spec's linear law (`quant.law`, contract `bridge.md`): `vllm`, the
default since 2026-11-24, makes input codes as `x * fl32(qmax / absmax)`; `div`, the law
before, as `x / s`. A capture taken before 2026-11-24 is a `div` capture: under a spec
that leaves the law to its default, `check` says the integers follow law `div` and
`asp bridge check` lists `quant.law: capture 'div' != study 'vllm'`. Re-capture, or set
`"law": "div"` in the spec's `quant` to keep working with the old captures (the test
fixture `tests/fixtures/bridge/spec.json` does). Stating it changes the spec's sha256,
which the old captures' manifests hold; `check_spec` finds the captured version in the
file's git history and accepts an edit that only names the capture's law
(`bridge.spec.law_written_since`), and staleness compares the effective law, so neither
the captures nor the records go stale.

## 4. Replay in the golden tests and testbenches

```bash
asp regress --replay captures/model.layers.10.mlp.down_proj [--replay-vectors N --replay-seed S]
```

These options are the same as setting `ASP_REPLAY`, `ASP_REPLAY_VECTORS` and
`ASP_REPLAY_SEED`. `--replay-vectors N` sub-samples the capture to `N` vectors, drawn
without replacement by `numpy.random.default_rng(S)` and kept in capture order. The study
uses the replay in three places:

- **Golden tests.** Add `model/conftest.py` with
  `from agentsparse.bridge.fixtures import replay  # noqa: F401`. A test that takes the
  `replay` fixture runs on the captured vectors and is skipped when no capture is given.
- **cocotb testbench.**

  ```python
  from agentsparse.bridge.tb import replay_vectors
  REPLAY = replay_vectors(rows=PARAMS["N_OUT"], n_in=PARAMS["N_IN"])  # None without --replay

  @cocotb.test(skip=REPLAY is None)
  async def test_replay_capture(dut):
      w = REPLAY["weight_int"]
      for vec in REPLAY:
          await run_vector(dut, vec["input_int"], w)   # bit-exact against the golden model
  ```

  If the capture's width differs from the point's `N_IN`, `replay_vectors` raises an
  error; it never truncates.
- **Records.** Function records of a replay run (golden, agreement, `sim_rtl`) carry
  `workload = "<model>:<capture>:<N>vec[:seed<S>]"`. Cost records do not, because they do
  not depend on the data.

The replayed integers are the capture's own, used only after `check` has shown that the
spec reproduces them. A capture without integers is quantized with the spec.

## 5. The agreement check

Copy the template and edit the lines marked `EDIT`:

```bash
cp $(python -c "import agentsparse.bridge, pathlib; print(pathlib.Path(agentsparse.bridge.__file__).parent / 'data/check_agreement.py')") model/check_agreement.py
```

`asp regress` runs it after the golden tests. It compares the golden model's selection,
as an index set, with `selected`, and the golden output with `output_int`, on every
replayed vector. It also flags a capture policy field that disagrees with the point's
parameters (for example `k=704` against `--set K=128`). The outcome becomes a record:
`link: function`, `tier: model`, metrics `agree`, `vectors`, `mismatches`. A selection
mismatch where every differing index has exactly the boundary magnitude is reported as
**tie-only**, meaning the two sides break ties differently. With no capture, or a capture
that has no `selected` or `output_int`, the step reports a skip.

A **baseline** run (`asp regress --role baseline --set K=704 --replay <capture at
k=704>`, with `[baseline]` in study.toml) stands for the candidate point K=704: the
capture's policy is compared with that candidate point, not with the baseline's own
(K = N_IN), and the step reports a skip saying either that the capture is the candidate's
job (its reference is the policy's; the baseline's function is checked against its own
golden model on the same vectors by the simulation step) or that it is not a valid input
for this baseline (taken at another K); see `docs/contracts/bridge.md`, *Agreement check*.

Measured on topk-matvec:

| replay | point | result |
|---|---|---|
| layer-10 capture, policy `k=704` (tie `any`, CUDA) | K=704, N_IN=5632, N_OUT=64 | agree, 50/50 vectors; 49 tie at the boundary |
| slice N_IN=1024, policy reference `k=128` tie `any` on CUDA | K=128, N_IN=1024 | agree, 50/50; 46 tie |
| same slice, reference `k=128` tie `any` on **CPU** | K=128, N_IN=1024 | disagree, 44/50 vectors, all 44 tie-only |

The unit's rule ("lower index wins") is `low_index`. On these inputs CUDA `torch.topk`
(torch 2.14) happens to keep the lowest indices too, and CPU `topk` does not. Evaluate
the policy with `tie="low_index"` so that its result does not depend on the device.

## 6. A smaller configuration for simulation

K=704 over N_IN=5632 is too large to simulate comfortably. Slice the capture:

```bash
asp bridge slice captures/model.layers.10.mlp.down_proj --columns 1024 --out captures
asp regress --set K=128 --set N_IN=1024 --replay captures/model.layers.10.mlp.down_proj.in1024 --through sim_rtl
```

The slice keeps the first columns (and optionally rows) of the float arrays. It drops the
integer arrays, because a shorter row has its own scale and the spec recomputes them. It
also drops `output`, `output_int` and `selected` and sets `policy` to null, because they
depend on all the columns and on `k`. The manifest records all of this under `derived`.
An agreement check on a plain slice therefore reports a skip. To check agreement on a
sliced configuration, recompute a policy-side reference on the sliced input using
`TopKActivation(k=128)` with `fixed_point.quantize` and `exact_int_matmul` (or take a fresh
capture at that configuration).

On that slice the RTL replayed 50 real vectors bit-exactly against the golden model
(`sim_rtl`, 5/5 tests, 1.1289 cycles per element over the testbench).

## 7. Accuracy next to cost

```bash
asp results import fxp/*.json float/baseline.json
asp results table --columns link,tier,variant,params.K,params.N_IN,ppl,density,agree,bit_exact,cycles_per_elem,lut
```

`import` fills the study fields (study, visibility, unit, harness), the id and the
source. It renames a block parameter to the study's spelling when it matches a `PARAMS`
name case-insensitively, so the policy's `k` becomes `K`. It refuses a document that has
no `record` block. Importing the same document twice appends nothing the second time, so
`asp results import DIR` (every `*.json` under the sweep's output directory that has a
record block) can be repeated after each finished lane. A document outside the study is
copied to `results/imported/` and cited there; `tools.injector_commit` (and
`tools.injector_dirty`, when the document says) name the injector checkout that produced
it, since `source.commit` is the study's. An accuracy baseline without params (the dense
model) pairs with nothing until it is recorded per candidate point: `--pair-on workload`.
`--dry-run` shows the records it would append.
