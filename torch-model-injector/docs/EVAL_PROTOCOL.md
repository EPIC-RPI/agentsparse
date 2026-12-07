# Evaluation protocol

Every result document (`tmi eval -o …json` or `--output-dir …`) carries task metrics, per-layer
policy stats (for SparQ: estimated KV-cache bytes transferred vs dense,
realized r/k, retained mass), and `_run_meta` with the backend that ran, the
context cap (`max_length`), generation length, and task metadata. The
sequence-length regime is therefore always recoverable from the document; a table
made from the documents should restate it in prose.

## Models

| role | model | heads / KV heads / head dim | trained context |
|---|---|---|---|
| development | TinyLlama/TinyLlama-1.1B-Chat-v1.0 (ungated) | 32 / 4 / 64 | 2048 |
| reporting | meta-llama/Llama-3.2-1B | 32 / 8 / 64 | 131072 |
| reporting | meta-llama/Llama-3.2-3B | 24 / 8 / 128 | 131072 |
| reporting | meta-llama/Llama-3.1-8B-Instruct | 32 / 8 / 128 | 131072 |

Head dim matters for SparQ: `r` is an absolute channel count, so `r=32` keeps a
quarter of a 128-dim head (the paper's regime) but half of a 64-dim head.
**Trained context matters for the regime:** keep `--max-length` at or below it,
or the dense baseline itself is out of distribution (TinyLlama at 4096 scores
word perplexity ~500 vs ~16 at 2048). `tmi eval` warns when the cap exceeds it
and records the model's value as `_run_meta.native_context`. The gated models
need a one-time `hf auth login` plus acceptance of Meta's licence on the model page.

## Module policies (MLP and other `nn.Linear` targets)

A module policy acts on each token's vector independently, so the context
length is not the experiment: score **`wikitext` at the model's native
context** (`--max-length 2048 --batch-size 1` for TinyLlama) with a few
documents (`--limit 8`, about 49 k scored tokens), baseline in the same
invocation. Name the targets (`"include": ["*mlp.down_proj"]`) and report the
efficiency stat with the perplexity (`act. density`, `columns read`, `weight
bytes read`). For an accuracy number next to perplexity add `lambada_openai`
(`--limit 500`). Evaluate the design actually built with a shared
specification (`--spec spec.json`, fixed point; `docs/CLI.md`), and compare it
against both the float policy and the fixed-point `identity` run, so the
quantization and the sparsity costs are separated. The attention protocol
below does not apply.

## Log-likelihood precision

`tmi eval` scores in float32 (`--softmax-dtype float32`, the default, recorded as
`_run_meta.softmax_dtype`): lm-eval's `log_softmax` runs on float32 logits and each
window's token log-probabilities are summed in float32, the windows of a document and
the documents in Python floats. lm-eval's own default (`--softmax-dtype model`) does
both in the model dtype; for a bf16 model each window total is then a bf16 number
(steps of 8 to 32 nats for windows of 1 k to 8 k nats), and a document total is a
multiple of 8. On TinyLlama wikitext (`--limit 8 --max-length 2048`, 32 341 words)
16 nats of total log-likelihood are 0.0074 word perplexity at 14.86, which is the grid
every earlier perplexity of that setup fell on (14.8426, 14.8500, 14.8573, 14.8647,
14.8721). Measured on the A6000, same model and flags, the per-document totals of
lm-eval's default are all multiples of 8 and differ from the float32 totals by -43.8 to
+13.6 nats; float64 scoring agrees with float32 to 1e-6 in word perplexity:

| run (TinyLlama, wikitext, `--limit 8 --max-length 2048 --batch-size 1`) | model dtype (old) | float32 (now) |
|---|---|---|
| float dense | 14.8133 | 14.7902 |
| int8 per-row, exact products (`identity` on `*mlp.down_proj`) | 14.8647 | 14.8312 |
| int8, product LSB cleared on layer 9's `down_proj` only | 14.8647 (+0) | 14.8607 (+0.0294) |
| int8, product LSB cleared on layer 10 only | 14.8721 (+0.0074) | 14.8597 (+0.0284) |
| int8, product LSB cleared on layer 11 only | 14.8500 (-0.0147) | 14.8454 (+0.0142) |

The old path missed the layer-9 change, rounded the layer-10 one to one grid step, and
got the sign of the layer-11 one wrong. The model's logits are still bf16 (the
`lm_head` output); that rounding is per token and does not hide
single-layer effects of this size (layers 9 and 10 above now differ by 0.0010).
Documents written before this option (before 2026-11-20) were scored in the model dtype:
their perplexities carry the grid, and their records' workload has no `:logprob=` suffix,
so they do not pair with float-scored ones. Do not compare a float-scored run against an
older baseline; rerun the baseline (`tmi compare` warns when the documents differ in
`softmax_dtype`).

## Tasks and regimes (attention policies)

1. **Long-context perplexity — `wikitext`** (wikitext-2 document-level, rolling
   loglikelihood). lm-eval tokenizes each document and scores it in
   consecutive windows of `--max-length` tokens; `--limit N` selects N
   documents, and a document longer than the cap yields several windows (the
   `n_samples` in `task_info` counts documents). With `--max-length 8192`
   every wikitext-2 document is one window; with 2048 most span two or three.
   In the compare table `kv len` is the window length seen per attention
   call (≈ the cap when windows are full) and `attended pos` is the mean
   causal prefix a query actually attends to (≈ half of that). SparQ runs with `prefill="sparse"`: every scored token is
   attended with SparQ over its own prefix, i.e. what a SparQ decode of that
   token computes. This is the stricter regime (no dense prompt).
2. **QA / generation — `ruler_qa_squad`** (RULER's SQuAD with distractor
   passages, F1 on a 32-token greedy answer). `--max-length 4096` and
   `--metadata '{"max_seq_lengths":[4096]}'` size the inputs to ~4k tokens.
   SparQ runs with `prefill="dense"`: the prompt is processed densely and only
   decode steps read the cache sparsely — the paper's deployment protocol,
   and the phase where KV-cache bandwidth binds.

Baselines are always `attn_implementation="eager"`; SparQ policies run under
the injector's interface with eager-equivalent math, so the only difference
between a baseline and a policy run is the policy.

**Which transfer number to quote.** `transfer` (`mean_transfer_ratio`) is the
policy's estimated KV-cache bytes read divided by the dense read, over the
whole run. With `prefill="sparse"` that is the number. With `prefill="dense"`
the prompt rows are dense and dominate the byte count, so quote
`transfer (sparse rows)` (`mean_transfer_ratio_sparse_rows`): the decode-phase
ratio, which is the bandwidth-bound phase.

## Commands

SparQ is a study plugin (`studies/tmi_studies/sparq.py`), loaded with `--policy-path`:

```bash
P="--policy-path studies/tmi_studies"
M=meta-llama/Llama-3.2-3B
W="-t wikitext --limit 16 --dtype bfloat16 --batch-size 1 --max-length 8192"
tmi eval $P -m $M $W --baseline \
    --spec '{"policy":"sparq","config":{"r":32,"k":128}}' --output-dir out/wt/

Q="-t ruler_qa_squad --limit 100 --dtype bfloat16 --batch-size 1 --max-length 4096 \
   --metadata {\"max_seq_lengths\":[4096]}"
tmi eval $P -m $M $Q --baseline \
    --spec '{"policy":"sparq","config":{"r":32,"k":128,"prefill":"dense"}}' --output-dir out/qa/
```

Memory note: eager attention materialises an `(heads × L × S)` float32 score
matrix; at 8k tokens that is ~6–9 GB per layer for these models. SparQ
processes query rows in chunks (`q_chunk`, default 1024) so its transient
memory scales with `q_chunk × S`.
