#!/bin/bash
# Brief Q4: the projection, run from the study root after scripts/record_traffic.py.
# The package's request_pricing with per-side fixed cycles read from each side's
# `preamble_cycles` (the selector's pass 1 and scan; the dense baseline's 2 cycles), then
# end_to_end_share with down_proj's share of the weight bytes, computed from TinyLlama's
# config.json (a copy is in data/, see data/ATTRIBUTION.md). Needs `asp` on PATH.
set -e
asp project request_pricing --tier model --set fixed_from=preamble_cycles
read LAYER MLP < <(python3 - <<'PY'
import json
c = json.load(open("data/tinyllama-1.1b-chat-v1.0.config.json"))
h, i = c["hidden_size"], c["intermediate_size"]
kv = c["num_key_value_heads"] * (h // c["num_attention_heads"])
print(h * i / (2 * h * h + 2 * h * kv + 3 * h * i), h * i / (3 * h * i))
PY
)
asp project end_to_end_share --tier projection --set share=$LAYER --label "down_proj share of a decoder layer's weight bytes"
asp project end_to_end_share --tier projection --set share=$MLP --label "down_proj share of the MLP block's weight bytes"
