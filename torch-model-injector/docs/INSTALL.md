# Installation

Use a dedicated Python environment (conda, mamba or venv) for the injector; the commands
below assume it is active, so `python` and `pip` are its own.

## Recipe (from scratch)

```bash
mamba create -y -n tmi python=3.12 && mamba activate tmi   # or: python -m venv .venv
python -m pip install torch                  # pick the wheel for your CUDA (or CPU) setup
cd torch-model-injector
python -m pip install -e ".[eval,dev]"       # package + lm-eval/transformers + task deps
                                             #   + test tools
```

`pip install -e .` alone gives the core (torch and numpy): policies, injection and the
fixed-point path without benchmarks. The `eval` extra adds lm-eval, transformers and the
task dependencies that `tmi eval`, `tmi targets` and `tmi capture` need.

Verify:

```bash
python -m pytest -q -m "not gpu and not network"   # CPU suite: about 70 s on 8 cores
ruff check .
tmi tasks                                          # no "MISSING" lines expected
tmi eval -m hf-internal-testing/tiny-random-LlamaForCausalLM -t lambada_openai --limit 4 \
    --batch-size 4 --device cpu --baseline --spec '{"policy":"identity_attention"}' \
    --output-dir runs/tmi-smoke
# => identical metrics for baseline and identity_attention (downloads a tiny model)
```

Continuous integration for this directory is the public repository's root workflow
(`.github/workflows/` at the top level); this directory has none of its own, since
GitHub runs only the root's. `-m network` runs the tests that download that tiny model; `-m gpu` needs CUDA. Tests that
need the hardware framework (`approx-check`, the `sim`/`card` backends, operator-frame
captures) skip unless `agentsparse` is importable (`PYTHONPATH=.:../agentsparse` in the
public repository).

Reference versions (the only set tested): Python 3.12, torch 2.14.0 (CUDA 13.0 wheel),
numpy 2.5.2, transformers 5.16.1, lm-eval 0.4.13, datasets 5.0.1, pandas 3.0.5. The
resolved set is locked in `docs/requirements.lock.txt` (regenerate with
`pip list --format=freeze`, so conda-forge packages emit version pins rather than local
`file://` URLs); use it to pin exact versions when reproducing a result document byte for
byte. The floors in `pyproject.toml` are what the code's imports need (transformers 4.56
for `masking_utils` and `from_pretrained(dtype=)`, lm-eval 0.4.13 for float32 scoring);
versions between those floors and the reference set have not been tried.

## Notes

- **transformers internals.** Attention policies register through transformers'
  `AttentionInterface` and `masking_utils.AttentionMaskInterface`, and use their private
  `_global_mapping` to check for and remove the injector's registration on `uninject()`;
  models switch through `model.set_attn_implementation`. A transformers release that changes those can break attention policies
  (module policies do not use them); `tests/test_attention.py` is the check.
- **Connecting from `agentsparse` (`asp replay eval`):** set `"tmi"` in
  `~/.config/agentsparse/site.json` (or export `ASP_TMI=/path/to/envs/tmi/bin/tmi`) so
  hardware studies invoke this environment's `tmi` command on the GPU.
- **Gated models** (Meta Llama 3.x) need a one-time `hf auth login` plus acceptance of
  Meta's licence on the model page; the token and the model cache are per user
  (`HF_HOME`, by default `~/.cache/huggingface/`).
- **Expected noise:** lm-eval prints `[Task: wikitext] metric … aggregation is not`
  lines for each task load, and accelerate warns about kernels older than 5.5.
  Both are harmless.
- On RHEL 8 a fresh conda-forge Python resolves its own `libstdc++`; no
  `LD_LIBRARY_PATH` workaround is needed. If you see `GLIBCXX_… not found`
  you are not in the fresh environment.
- **Netlist emulation** (`--cell-netlist`, [NETLIST_EMULATION.md](NETLIST_EMULATION.md))
  needs no extra Python package. Its CUDA kernel is compiled with the system
  CUDA compiler (`/usr/local/cuda/bin/nvcc`, `$TMI_NVCC`, or `$CUDA_HOME`);
  without `nvcc`, the pure-PyTorch fallback runs automatically.
- **Model families:** the injector is developed and tested on Llama-family models (and
  OPT). `gpt2`-style `Conv1D` models match no default linear targets. Once, in September
  2026 (transformers 5.10, lm-eval 0.4.13), a GPT-NeoX model (`EleutherAI/pythia-160m`)
  scored near zero on lambada through lm-eval while its loss computed directly looked
  sane; this was not investigated.
