# Status

torch-model-injector `0.2.0.dev0`, experimental. This page says what works, what belongs to
particular studies, and what is weak. The project's roadmap is the framework's,
`../agentsparse/docs/ROADMAP.md` in the public repository.

## Works (covered by the CPU test suite)

- **Injection.** Module and attention policies on any `nn.Linear` or HuggingFace attention
  module, selected by type, glob or predicate; composite per-layer specs; restore with
  `uninject` (the exceptions are in the README). Built-ins: `identity`,
  `magnitude_prune`, `topk_activation`, `identity_attention`, `unit_model`. Out-of-tree
  policies through `--policy-path` or entry points, with no install.
- **Evaluation.** `tmi eval` runs lm-eval in-process with eager baselines and float32
  log-likelihood scoring and writes one document per run (task metrics, per-target
  policy statistics, run settings, provenance). `tmi compare` (baseline named, mixed
  settings warned about), `tmi sweep` (resumable, several lanes), `tmi validate`,
  `tmi targets`, `tmi tasks`.
- **Toward hardware.** The fixed-point path (a shared spec: int8 quantization under a
  named law, exact integer products, arithmetic cells by table, netlist or direct call,
  each fast path re-checked against a NumPy twin on every call); `unit_model` with a
  study's golden model in the loop; tensor captures for testbenches; a published W8A8
  checkpoint loaded with its stored codes; netlist emulation of a synthesized cell.
- **Operator backends.** `golden` and the loopback `fake` run here. `sim`, `fastsim` and
  `card` run through the AgentSparse operator runtime (`../agentsparse`); `card` has run
  TinyLlama's `down_proj` on an Alveo U280 bit-exact against the golden model (a function
  check, slower than the GPU, never a speed claim).

## Study-specific (the plugin tree, `studies/tmi_studies/`)

Loaded only with `--policy-path studies/tmi_studies`; the core imports nothing from it.
Their options and statistics follow the studies they served and may change with them.

- **SparQ** (`sparq`, `tmi calibrate`, `tmi hwcost`): run on Llama-3.2-1B and 3B in
  September 2026. `hwcost`'s microsecond figures are estimates from a request-efficiency
  model anchored on measurements of one agent-written HLS core, labelled as estimates.
- **Block-sparse attention** (`block_topk_attention`, Quest pages and STARC clusters) with
  its integer two-call golden model (`docs/BLOCK_ATTENTION.md`).
- **Precision-scaled packed pages** (`scaled_page_attention`), the fused-frame golden
  `units/spa_frame.py` (imported by the AgentSparse framework) and the engine in the loop.

## Weak, untested or known defects

- **One dependency set tested** (`docs/INSTALL.md`: Python 3.12, torch 2.14, transformers
  5.16.1, lm-eval 0.4.13). The floors in `pyproject.toml` are read from the imports, not
  tested; there are no upper bounds. Attention policies use transformers' private
  `_global_mapping` and may break on a transformers release.
- **Model families.** Developed on Llama-family models (TinyLlama, Llama 3.x) and smoke
  tested on OPT. `gpt2`'s `Conv1D` matches no default target. A GPT-NeoX model scored
  near zero once (September 2026, not investigated).
- **GPU paths** (int8 tensor-core matmuls, the netlist CUDA kernel, the card backend) are
  covered only by tests marked `gpu` or by runs on our machines; the CPU suite and CI do
  not exercise them.
- **`approx-check`** is Llama-specific (RMSNorm, SiLU MLP) and needs the framework's
  integer goldens; its second pass mark rests on one control case on one model.
- **Block-sparse attention** runs at batch size 1 only.
- **`tmi new-policy NAME` without `--dir`** writes into the installed package; use
  `--dir`.
- **Compatibility code** for result documents written before late November 2026 (the
  `div` law, older label rules) is kept so those documents still read the same.
- **Result documents store absolute paths** (`record.artifacts`, `shared_spec.path`).
- **Golden-model shifts.** The online-softmax rescale of the frame goldens shifts int64
  by an unclamped amount (`acc >>= up`); a shift of 64 or more relies on NumPy's and
  PyTorch's behaviour instead of a clamp that mirrors the RTL.
- **No result documents ship here.** Numbers quoted in the docs are stated with their
  model and setting; the runs themselves are kept with their studies.
