# torch-model-injector

Generic, restorable model surgery for sparsity and efficiency research on PyTorch models.

Select target modules in any PyTorch/HuggingFace model (by type, name glob, or predicate),
wrap them with a structured, JSON-serializable **Policy**, run the model or a full lm-eval
benchmark, collect the policy's achieved-efficiency statistics alongside accuracy, and
cleanly restore the original model. No per-model integration files, no method
monkey-patching, no global state.

## Status and authorship

This is experimental research software, released as it is used by one research group.
The code and documentation were written by AI coding agents, directed by the human
authors, who set the goals, reviewed the results and decided what to keep. Expect
interfaces to change and rough edges outside the tested paths; a number holds only in the
setting stated beside it. What works, what belongs to particular studies and what is weak:
[`ROADMAP.md`](ROADMAP.md).

## First run (CPU, no account needed)

After `pip install -e ".[eval]"` (see Install), with the ungated TinyLlama (about 2.2 GB,
downloaded on first use) and a built-in policy that keeps the 704 largest inputs of every
MLP `down_proj`:

```bash
S='{"policy":"topk_activation","config":{"k":704},"include":["*mlp.down_proj"]}'
tmi policies                                   # what can be injected, with config fields
tmi targets TinyLlama/TinyLlama-1.1B-Chat-v1.0 --spec "$S"   # what the spec hits; no weights
tmi eval -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -t wikitext --max-length 2048 --limit 2 \
    --batch-size 1 --device cpu --baseline --spec "$S" --output-dir runs/first/
tmi compare runs/first/*.json                  # perplexity delta vs the baseline + density
```

On 8 CPU cores the `tmi eval` line took about 20 minutes (two wikitext documents, baseline
and policy) and gave word perplexity 17.27 for the baseline and 27.82 with the policy
(activation density 0.125). Add `--dry-run` to `tmi eval` to check the spec and the task
in seconds without running. On a GPU drop `--device cpu` (the default is `cuda:0`) and
raise `--limit`.

```python
from torch_model_injector import inject_spec, uninject, collect_stats

report = inject_spec(model, {"policy": "magnitude_prune", "config": {"sparsity": 0.5},
                             "include": ["*mlp*"]})
...  # run the model / an eval
stats = collect_stats(model)   # per-target achieved efficiency, policy configs
uninject(model)                # original model back, bit-exact (see note below)
```

`uninject` restores every wrapped module. Two exceptions: `MagnitudePrune` with
`keep_original=False` keeps no copy to restore, and on models with tied embeddings
(Llama-3.2-1B and 3B) `magnitude_prune` on `lm_head` also prunes `embed_tokens` while
injected, since they share one parameter (restore brings both back).

New here? Read `AGENTS.md` (the contract and the search loop), then `docs/CLI.md`.

## Module policies: a Linear's inputs or weights

Nothing here assumes attention. A module policy wraps any `nn.Linear` (an MLP
projection, `lm_head`, …); `topk_activation` keeps the `k` largest inputs per token and
reports the weight columns and bytes a matrix-vector unit would then read:

```bash
tmi targets TinyLlama/TinyLlama-1.1B-Chat-v1.0          # *.mlp.down_proj ×22 [5632→2048]
tmi eval -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 -t wikitext --max-length 2048 --limit 8 \
    --batch-size 1 --baseline --output-dir out/ \
    --spec '{"policy":"topk_activation","config":{"k":704},"include":["*mlp.down_proj"]}'
# the same policy computed the way an int8 unit computes it (bridge shared spec):
tmi eval ... --spec @topk704.json --spec spec.json --output-dir out/
# real tensors of one target for a testbench (input, weight, output, selected, integers):
tmi capture -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 --target model.layers.10.mlp.down_proj \
    --samples 50 --weight-rows 64 --policy @topk704.json --spec spec.json --out cap/
```

A unit, not only a cell: `unit_model` streams every target's quantized vectors through a
study's golden model (lanes, accumulator width, saturation, tie rule), and
`--stream-stats` records operand histograms and accumulator magnitudes beside the result
(`docs/STREAMING.md`).

Regime: a module policy acts per token, so score `wikitext` at the model's native
context (`--max-length 2048` for TinyLlama) on a few documents; `lambada_openai` adds a
short-context accuracy (`tmi tasks --kind module`). Your own policy needs no install:
`tmi new-policy NAME --dir mypolicies/` then `--policy-path mypolicies/` on any
subcommand (or `TMI_POLICY_PATH`). The fixed-point path and capture format are in
`docs/CLI.md` (`tmi eval`, `tmi capture`).

## Design rules

- **Policies are structured objects.** A proposal is a `Policy` subclass with a
  JSON-serializable config — never a loose kwargs dict or an edited constant. Static
  transforms live in `prepare()`, dynamic behavior in `forward()`, and every policy
  reports achieved efficiency through `stats()`.
- **Composition, not patching.** Targets are replaced by a wrapper holding the original
  module and its policy. State is explicit and local; `uninject()` restores everything.
- **Two policy kinds, one entry point.** Module policies (`Policy`) wrap a submodule's
  forward. Attention policies (`AttentionPolicy`) replace the attention math of a
  HuggingFace model through transformers' registerable `AttentionInterface`: one
  attention function and the eager mask builder are registered under the injector's key,
  each targeted attention module carries its own policy instance, and
  `attn_implementation` is switched to the key and restored on `uninject()`. Untargeted
  layers run the eager reference, and every attention policy must implement
  eager-equivalent math so baseline-vs-policy comparisons stay fair.
- **Accuracy travels with efficiency.** The eval runner
  (`tmi eval`, `torch_model_injector.eval`) runs lm-eval in-process and emits one JSON
  document with task results, per-target policy stats, and run metadata (including the
  context cap, so the sequence-length regime is always stated). Models are loaded with
  eager attention so baseline-vs-injected comparisons are apples-to-apples. The Llama
  evaluation protocol is in `docs/EVAL_PROTOCOL.md`.

## Built-in policies and study plugins

`policies/` ships two textbook module policies that double as templates for new ones:
`MagnitudePrune` (static weight pruning; unstructured/row/column) and `TopKActivation`
(dynamic per-token activation sparsity). `IdentityAttention` is the reference attention
policy: eager attention through the policy path, reproducing the eager baseline exactly.
`unit_model` runs a study's golden model in the loop. Register built-in policies in
`torch_model_injector/policies/__init__.py`; load your own with `--policy-path` or an
entry point (`docs/POLICY_AUTHORING.md`).

Study code lives in a plugin tree beside the core, `studies/tmi_studies/` (the core
imports nothing from it). Its policies and commands exist only when it is loaded, with
`--policy-path studies/tmi_studies` (or `TMI_POLICY_PATH`):

- **SparQ (`studies/tmi_studies/sparq.py`):** SparQ Attention (Ribar et al.,
  arXiv:2312.04985), with hardware-friendly channel-group, position-block,
  calibrated-permutation (`tmi calibrate`) and cache-layout options (`tmi hwcost`); see
  `docs/CLI.md` and `docs/decisions.md`.
- **Block-sparse attention (`studies/tmi_studies/block_topk.py`):** page-wise (Quest)
  and cluster-wise (STARC, including packed clusters) KV selection with an integer
  two-call golden model (`docs/BLOCK_ATTENTION.md`).
- **Precision-scaled packed pages (`studies/tmi_studies/scaled_page.py`):** a
  precision-scaled paged-attention study's policy, its fused-frame golden
  (`units/spa_frame.py`, NumPy only) and the engine in the loop (`engine=`,
  `units/spa_engine.py`).

```bash
tmi eval --policy-path studies/tmi_studies -m meta-llama/Llama-3.2-3B -t wikitext \
    --max-length 8192 --limit 16 --batch-size 1 --baseline \
    --spec '{"policy":"sparq","config":{"r":32,"k":128}}' --output-dir out/
```

```python
from torch_model_injector import inject, uninject, collect_stats
from torch_model_injector.attention import AttentionPolicy, eager_attention

class HalfKV(AttentionPolicy):
    name = "half_kv"
    def attention(self, module, q, k, v, attention_mask, *, scaling, dropout=0.0, **kw):
        ...  # q: (B, H, Lq, D); k/v: (B, H_kv, Lkv, D); mask: additive float or None
        return eager_attention(module, q, k, v, attention_mask, scaling=scaling, dropout=dropout)

inject(model, HalfKV, include=["model.layers.[0-9].self_attn"])
```

## Documentation

- `AGENTS.md` — the contract, the search loop, gotchas. Start here.
- `ROADMAP.md` — status: what works, what is study-specific, what is weak.
- `docs/CLI.md` — every `tmi` subcommand and the result-document format.
- `docs/POLICY_AUTHORING.md` — writing module and attention policies, registering
  out-of-tree ones via entry points.
- `docs/STREAMING.md` — fast cell twins, a unit's golden model in the loop, streaming
  statistics, and operator runtime backends (`golden`, `fake`, `sim`, `card`).
- `docs/NETLIST_EMULATION.md` — exact GPU emulation of a synthesized cell netlist (`tmi emu`,
  `--cell-netlist`).
- `docs/W8A8_CHECKPOINT.md` — a published W8A8 checkpoint (compressed-tensors) loaded with
  its stored int8 codes; its arithmetic against its reference runtime (vLLM).
- `docs/APPROX_CHECK.md` — a model against the same model with one operation replaced by
  its hardware definition.
- `docs/EVAL_PROTOCOL.md` — the evaluation protocol (regimes for module and attention
  policies).
- `docs/decisions.md` — dated design decisions and their evidence.
- `docs/schemas/` — JSON schemas for specs and result documents.

## Install

```bash
python -m pip install -e .            # core (torch + numpy)
python -m pip install -e ".[eval]"    # + lm-eval/transformers/task deps for benchmark runs
python -m pip install -e ".[dev]"     # + pytest/ruff/jsonschema
```

`docs/INSTALL.md` has the full recipe, the tested versions and the test commands.

## Relation to the AgentSparse framework

Developed as the model-evaluation part of AgentSparse, whose hardware framework sits
beside this directory in the public repository (`../agentsparse`). The core, `tmi eval`,
`compare`, `sweep`, `capture` and the fixed-point path need nothing from it. These do,
with `agentsparse` importable (`PYTHONPATH=../agentsparse`): `tmi approx-check` (the
integer goldens of its cells), the `sim`, `fastsim` and `card` backends of `unit_model`
and of the study engines (the operator runtime; `card` also needs an Alveo card with the
framework's shell), and operator-frame captures. In the other direction, the framework
imports this package's shared-spec parser, reference vector unit and the plugin tree's
frame golden, and runs `tmi` for its accuracy link (`asp replay eval`).

## Models, datasets and licences

Nothing of the models or datasets below is redistributed here: no weights, no
calibration files derived from them, no dataset text. They are downloaded by the Hugging
Face libraries on your machine, under their own terms, which you accept yourself.

- **TinyLlama** (`TinyLlama/TinyLlama-1.1B-Chat-v1.0`): Apache-2.0, ungated; the
  development model.
- **Meta Llama 3.x** (`meta-llama/Llama-3.2-1B`, `Llama-3.2-3B`,
  `Llama-3.1-8B-Instruct`, and the W8A8 export of the last in `docs/W8A8_CHECKPOINT.md`):
  the Llama 3.2 and Llama 3.1 community licences; gated, so accept the licence on the
  model page and run `hf auth login` once.
- **wikitext** (`EleutherAI/wikitext_document_level`, wikitext-2): CC BY-SA 3.0.
- **LongBench** tasks (2WikiMQA, HotpotQA, MuSiQue and others, through lm-eval), RULER
  (`ruler_qa_squad`, built on SQuAD) and LAMBADA: each under its own licence, as listed
  on its dataset page.
- Two functions of `torch_model_injector/attention.py` (`repeat_kv`, `eager_attention`)
  restate the Llama eager attention of Hugging Face transformers (Apache-2.0); see
  `NOTICE`.

## Licence

Apache-2.0 (`LICENSE`). Copyright 2026 The AgentSparse Authors; see `NOTICE`.
