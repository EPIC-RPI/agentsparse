# Working in torch-model-injector (for agents and people)

This tool exists so that a policy proposal — "read the KV cache this way",
"prune these weights that way" — can be evaluated against a real model with
accuracy and achieved efficiency reported together, then cleanly undone. Most
of what follows is the contract that keeps those numbers honest.

## Start here (60 seconds)

```bash
tmi policies                 # what can be injected, with config fields and defaults
tmi tasks [--kind module]    # curated tasks, which policy kind each suits, regime knobs
tmi targets MODEL --spec S   # what a spec would hit in MODEL (no weights loaded)
tmi validate S               # is this spec well-formed? (offline)
tmi eval -m MODEL -t TASK --baseline --spec S1 --spec S2 --output-dir out/ --dry-run
```

Drop `--dry-run` to run. One model load serves the baseline and every spec;
each run writes `out/<label>.json` and a comparison table prints at the end.
`tmi compare out/*.json` re-renders it later (`--columns` picks stats). Full
reference: `docs/CLI.md`.

Two policy kinds, neither is the default. **Module policies** wrap an
`nn.Linear` (MLP projections, `lm_head`): activation or weight sparsity,
quantization. Evaluate them on `wikitext` at the model's native context
(`--max-length 2048` for TinyLlama) with a few documents (`--limit 8`); the
sequence length is not the experiment. **Attention policies** change KV-cache
reads; for them the sequence length *is* the experiment (contract item 4).
Your own policy, without installing anything: `tmi new-policy NAME --dir DIR`,
then `--policy-path DIR` on every command (or `TMI_POLICY_PATH=DIR`).

Toward hardware: `--spec spec.json` (a *shared specification*: params +
quantization + arithmetic cell, `../agentsparse/docs/bridge.md`) makes
`tmi eval` compute every injected `nn.Linear` the way the integer unit does,
and `tmi capture` records a target's real input/weight/output tensors (and
their integer forms) for testbenches. Result documents carry a `record` block
(`link: accuracy`, `tier: eval`) ready to append as an evidence record.

## The contract

1. **A policy is a structured object.** A proposal is a `Policy` subclass with
   a JSON-serializable config, registered by name. Never a loose kwargs dict,
   a global, or an edited constant. `tmi new-policy NAME` scaffolds one;
   `docs/POLICY_AUTHORING.md` explains the two kinds (module, attention).
2. **A result is accuracy + efficiency + provenance, in one document.** The
   runner emits it (`docs/schemas/result.schema.json`). Task metrics without
   the policy's `stats()` are not a result. Numbers in `stats()` that are
   estimated (e.g. KV bytes transferred) are named as estimates.
3. **Baselines are eager.** Models load with `attn_implementation="eager"`;
   attention policies run under the injector's registered interface with
   eager-equivalent math. If a baseline and a candidate differ in anything
   but the spec — model, dtype, `--max-length`, `--limit`, seeds — the
   comparison is invalid. `tmi compare` warns on mixed models; you check the
   rest (`_run_meta`).
4. **State the regime.** For attention policies the sequence length is the
   experiment. `_run_meta.max_length` is recorded automatically; say in prose
   what it was and which prefill mode the policy used. For module policies say
   which targets (`include`) and whether the run was float or fixed point.
5. **Validate before loading.** Specs and tasks are checked before the model
   is touched, so a typo costs seconds, not a 3B-parameter load. Use
   `tmi targets` when writing include patterns; a clause that matches nothing
   is an error by default.
6. **Restore is not optional.** `inject_spec` / `uninject` round-trip
   bit-exactly; the `Evaluator` always uninjects in a `finally`. Don't keep
   an injected model around between runs.
7. **Negative results get written down** next to positive ones, in the
   results README of the study, not deleted.

## The search loop

1. `tmi tasks` → pick the task whose regime matches the question; note its
   `requires` line and the suggested flags.
2. `tmi eval ... --baseline --dry-run` → confirm tasks resolve and specs parse.
3. Run the baseline and 2–4 candidates in one `tmi eval`; keep `--output-dir`
   per study. Change one axis per candidate and say why in the study README.
4. `tmi compare` → read deltas against the baseline *and* the efficiency
   column together. A candidate is only better if both are acceptable.
5. When a new policy *class* is needed: `tmi new-policy`, tests first, then
   evaluate. A new class is a separate commit from a study.

## Gotchas we hit (so you don't)

- GPT-NeoX: once, in September 2026 (transformers 5.10, lm-eval 0.4.13),
  `EleutherAI/pythia-160m` scored lambada accuracy 0.03 through lm-eval although its
  loss computed directly with transformers looked sane. Not investigated; we have not
  evaluated GPT-NeoX models since. gpt2 uses `Conv1D`, which matches no default target.
  The injector is tested on Llama-family (and OPT) models.
- lm-eval task deps: RULER needs `wonderwords` + `nltk` (in the `eval`
  extra); `tmi tasks` shows what is missing.
- Long contexts: eager attention materialises `(heads × L × S)` float32
  scores; ~6–9 GB per layer at 8k tokens for 1B–8B models. Use `--batch-size 1`
  and (for SparQ) the default `q_chunk`.
- `--limit` is per task and, for `wikitext`, counts documents; each document
  is scored in consecutive windows of `--max-length` tokens (one window at
  8192, two or three at 2048). `docs/EVAL_PROTOCOL.md` explains the columns.
- Head dim matters for channel budgets: `r=32` keeps a quarter of a 128-dim
  head (Llama-3.2-3B) but half of a 64-dim head (Llama-3.2-1B, TinyLlama).
- Keep `--max-length` at or below the model's trained context
  (`_run_meta.native_context`; TinyLlama 2048, Llama 3.x 131072): above it the
  dense baseline is out of distribution and absolute numbers mean little.
  `tmi eval` warns. Which transfer number to quote per prefill mode is in
  `docs/EVAL_PROTOCOL.md`.
- Fixed point: a policy must compute through `module(x)`; one that reads
  `module.weight` itself is refused on the fixed-point path (it would silently
  evaluate float). Top-k over int8 values ties heavily (TinyLlama `down_proj`,
  k=704: ~139 inputs share the boundary magnitude for ~70 slots), and
  `torch.topk` breaks ties by lowest index on CUDA but not on CPU: use
  `topk_activation`'s `tie="low_index"` for a device-independent rule and state
  the unit's rule in the study's contract.
- Input `per_tensor_absmax` spans a whole forward call (batch × window): on
  TinyLlama it takes dense int8 from 14.87 to 102.7 ppl (outlier tokens set
  the scale). Per-vector units are `per_row_absmax`.
- Log-likelihoods are scored in float32 (`--softmax-dtype`, default). lm-eval's own
  default scores in the model dtype; with bf16 every TinyLlama wikitext perplexity
  fell on a 0.0074 grid, which hid or flipped single-layer effects
  (`docs/EVAL_PROTOCOL.md`). Never compare against a baseline scored the old way.
- Cell parameters go in the shared spec (`"arithmetic": {"cell": "m:f", "params":
  {...}}`, keyword arguments of the twin). `record.role` is `baseline` only for no or
  identity policy with exact products; pass `--reference-spec spec.json` so only the
  study's reference quantization counts (`docs/CLI.md`).
- Fast twins: an 8x8 cell runs as an exact int8 matmul plus one indicator matmul per
  activation value with a non-zero error row (`--cell-mode table`); the old per-product
  gather is `--cell-mode gather`. Every call re-checks `--check-rows` vectors against the
  NumPy twin, so a wrong fast path stops the run instead of shifting a perplexity.
  `torch._int_mm` refuses <= 16 rows and cuBLASLt rejects some counts above that (17, 24);
  `intkernels.int8_matmul` pads, so never call `_int_mm` directly.
- A *unit* (selection + accumulation order + width + saturation) is `unit_model` with the
  study's golden model, not a cell; saturation must happen where the hardware does it
  (after every add), not once at the end (`docs/STREAMING.md`).
- A unit's `backend` (`fake`, `sim`, `card`) runs it through the operator runtime;
  `backend: fake` is the loopback fake and never evidence. The card backend needs
  `XILINX_XRT` in the shell that starts `tmi` (`source /opt/xilinx/xrt/setup.sh`), and its
  wall-clock is never a speed-up: the GPU path computes the same integers faster
  (`docs/STREAMING.md` section 4).
- `tmi capture` refuses captures over `--max-mb` (default 256) before loading
  weights and prints the `--samples` / `--weight-rows` that would fit; a full
  TinyLlama `down_proj` weight alone is 46 MB in float32.
- Expected noise: lm-eval's `[Task: …] metric … aggregation is not` lines and
  accelerate's kernel-version warning. Real failures say `error:` and exit
  non-zero.
- Gated models (Llama 3.x) need a one-time `hf auth login` on the host; the
  HF cache is user-global.

## Repository map

- `torch_model_injector/` — `policy.py` (base), `attention.py` (attention
  kind + interface registration), `inject.py`/`target.py` (wrap, select,
  restore), `spec.py` (spec parsing, composite clauses), `targets.py`
  (discovery), `policies/` (registry, `--policy-path` loader, built-ins),
  `eval/` (`Evaluator`, `compare`, task catalog, `record` fields),
  `fixed_point.py` (shared spec, quantization, exact integer matmul, cells),
  `compressed_checkpoint.py` (a published W8A8 checkpoint with its stored codes,
  `docs/W8A8_CHECKPOINT.md`),
  `intkernels.py` (int8 tensor-core matmul, residual cell tables), `unit.py`
  (`unit_model`: a golden model in the loop), `units/` (reference vector unit),
  `opbackend.py` (`unit_model` backends golden/fake/sim/card through the operator
  runtime, `Operator` for any operand signature), `loopback.py` (fake runtime for tests),
  `stream_stats.py` (`--stream-stats`),
  `capture.py` (`tmi capture`), `opcapture.py` (operator-frame captures from any
  policy), `sharedspec.py` (the shared-spec parser and quantization, torch-free: the
  hardware framework imports it), `cli.py`.
- `studies/tmi_studies/` — study code as a plugin tree (`--policy-path
  studies/tmi_studies`; the core imports nothing from it): `block_topk.py`,
  `scaled_page.py`, `sparq.py`, `frames.py`, `hwcost.py`, `calibrate.py`, `cli_sparq.py`
  (`tmi calibrate`, `tmi hwcost`), `units/` (their golden models; `spa_core`, `spa_frame`
  torch-free). Its tests are `studies/tests/`.
- `docs/` — `CLI.md`, `POLICY_AUTHORING.md`, `EVAL_PROTOCOL.md`, `INSTALL.md`,
  `schemas/`. Result documents of studies are kept with the studies, not here.
- `tests/` — CPU suite; `-m network` tests pull the tiny hub Llama. Run outputs never
  enter the repository (`.gitignore`, `tests/test_repo_hygiene.py`).
