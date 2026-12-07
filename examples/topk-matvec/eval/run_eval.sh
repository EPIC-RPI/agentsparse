#!/bin/bash
# Accuracy against K (brief Q1): float and int8 (spec_eval.json), tie low_index. Run from
# eval/. Needs the injector's `tmi` (set TMI to its path if it is not on PATH), a GPU, and
# TinyLlama-1.1B-Chat-v1.0 and wikitext from the Hugging Face Hub (or its cache).
# Log-likelihoods are scored in float32. Documents are written to <out>/float and <out>/fxp
# (default out: f32), then imported with `asp results import`.
set -e
TMI=${TMI:-tmi}
M=TinyLlama/TinyLlama-1.1B-Chat-v1.0
OUT=${1:-f32}
COMMON="-m $M -t wikitext --limit 8 --max-length 2048 --batch-size 1 --softmax-dtype float32"
$TMI eval $COMMON --baseline --spec @topk704.json --spec @topk1056.json --spec @topk1408.json --output-dir $OUT/float
$TMI eval $COMMON --spec @identity.json --spec @topk704.json --spec @topk1056.json --spec @topk1408.json \
    --spec spec_eval.json --reference-spec spec_eval.json --output-dir $OUT/fxp
