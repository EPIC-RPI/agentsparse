#!/bin/bash
# Real layer-10 tensors for the hardware (bridge). Run from the study root. Needs the
# injector's `tmi` (set TMI to its path if it is not on PATH), a GPU (or patience on a CPU),
# and TinyLlama-1.1B-Chat-v1.0 and wikitext from the Hugging Face Hub (or its cache).
# 50 token vectors, the first 16 weight rows (the unit's N_OUT): about 2.1 MB per capture.
set -e
TMI=${TMI:-tmi}
M=TinyLlama/TinyLlama-1.1B-Chat-v1.0
CAP="-m $M --target model.layers.10.mlp.down_proj --samples 50 --weight-rows 16"
$TMI capture $CAP --policy @eval/topk704.json --spec spec.json --out captures/k704
$TMI capture $CAP --policy @eval/topk1056.json --spec eval/spec_eval.json --out captures/k1056
$TMI capture $CAP --policy @eval/topk1408.json --spec eval/spec_eval.json --out captures/k1408
# The injector writes the spec file's absolute path into each manifest; keep it relative
# to the study root so the capture reads the same on any checkout (asp bridge check
# resolves it from the study root and falls back to the recorded numerics without it).
python3 - <<'PY'
import json, os, pathlib
root = pathlib.Path.cwd().resolve()
for m in pathlib.Path("captures").glob("*/*.capture.json"):
    d = json.loads(m.read_text())
    p = (d.get("spec") or {}).get("path")
    if p and os.path.isabs(p):
        d["spec"]["path"] = os.path.relpath(p, root)
        m.write_text(json.dumps(d, indent=2) + "\n")
PY
