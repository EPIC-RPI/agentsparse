#!/bin/bash
# Real down_proj tensors of TinyLlama layers 1, 10 and 20 for the replay harness and
# scripts/real_error.py. Run from the study root. Needs the injector's `tmi` (set TMI to
# its path if it is not on PATH), a GPU (or patience on a CPU), and TinyLlama-1.1B-Chat-v1.0
# and wikitext from the Hugging Face Hub (or its cache). 32 token vectors and the first 64
# weight rows per layer (the replay runs use 8 tokens x 64 rows x 1,024 features): about
# 2.7 MB per layer.
set -e
TMI=${TMI:-tmi}
$TMI capture -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --target model.layers.1.mlp.down_proj --target model.layers.10.mlp.down_proj \
    --target model.layers.20.mlp.down_proj --samples 32 --weight-rows 64 --spec spec.json \
    -t wikitext --limit 8 --max-length 2048 -o captures
# The injector writes the spec file's absolute path into each manifest; keep it relative
# to the study root so the capture reads the same on any checkout.
python3 - <<'PY'
import json, os, pathlib
root = pathlib.Path.cwd().resolve()
for m in pathlib.Path("captures").glob("*.capture.json"):
    d = json.loads(m.read_text())
    p = (d.get("spec") or {}).get("path")
    if p and os.path.isabs(p):
        d["spec"]["path"] = os.path.relpath(p, root)
        m.write_text(json.dumps(d, indent=2) + "\n")
PY
