#!/usr/bin/env bash
# Re-scoring of every perplexity with the fixed injector (float32 log-softmax, 2026-11-20),
# through the parameterised cells and `asp replay eval` (records appended as it goes), called
# through scripts/replay_eval.py so the specs keep spec.json's linear law (see there).
# One output directory per invocation: each invocation re-runs the exact baseline under the
# same document name (mul_exact-exact.json), which must not overwrite a cited document.
set -uo pipefail
cd "$(dirname "$0")/.."
# needs `asp` on PATH (the environment the agentsparse package is installed in) and a GPU
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
SM=cells/param/mul_or_sm_kc.toml
BW=cells/param/mul_or_bw_kc.toml
COMMON=(-m TinyLlama/TinyLlama-1.1B-Chat-v1.0 --include '*mlp.down_proj')
OUT=results/eval/f32
python scripts/replay_eval.py --cell $SM $BW mul_trunc6 --grid K=2,4,6,8 --set CORR=0 --layers 10 "${COMMON[@]}" --out $OUT/L10
python scripts/replay_eval.py --cell $SM $BW --grid K=4,6,8 --set CORR=1 --layers 10 "${COMMON[@]}" --out $OUT/L10-corr
python scripts/replay_eval.py --cell $SM --grid K=2,4,6,8 --set CORR=0 "${COMMON[@]}" --out $OUT/all-sm
python scripts/replay_eval.py --cell $BW --set K=2 --set CORR=0 "${COMMON[@]}" --out $OUT/all-bw
