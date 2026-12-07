"""Regenerate the test capture: a subset of the real TinyLlama layer-10 down_proj capture.

    python tests/fixtures/bridge/make_capture.py SOURCE_STEM

SOURCE_STEM is the capture written by
``tmi capture -m TinyLlama/TinyLlama-1.1B-Chat-v1.0 --target model.layers.10.mlp.down_proj
--samples 50 --weight-rows 64 --policy @topk704.json --spec spec.json`` (CUDA, torch 2.14).
Whole samples and whole weight rows are taken, nothing is recomputed, so every array keeps
the injector's own values: samples 17 and 42 (17 has a scale where CUDA's reciprocal
rounding differs from a division, 42 an input integer that moves with it), 0 and 1; weight
rows 0, 1, 2 and 22 (row 22 has the same scale effect). ``output``/``output_int`` keep the
columns of those rows.
"""

import json
import sys
from pathlib import Path

import numpy as np

SAMPLES = [0, 1, 17, 42]
ROWS = [0, 1, 2, 22]

src = Path(sys.argv[1])
out = Path(__file__).parent / "l10_subset"
man = json.loads(src.with_name(src.name + ".capture.json").read_text())
d = dict(np.load(src.with_name(src.name + ".npz")))
per_sample = ("input", "output", "position", "selected", "input_int", "input_scale",
              "output_int")
row0 = ("weight", "bias", "weight_int", "weight_scale")
for k in list(d):
    if k in per_sample:
        d[k] = d[k][SAMPLES]
    if k in row0:
        d[k] = d[k][ROWS]
    if k in ("output", "output_int"):
        d[k] = d[k][:, ROWS]
np.savez_compressed(out.with_name(out.name + ".npz"), **d)
man["arrays"] = {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in d.items()}
man["samples"] = len(SAMPLES)
man["weight_rows"] = {"start": 0, "count": len(ROWS)}
man["spec"]["path"] = None
man["derived"] = {"from": "model.layers.10.mlp.down_proj (tmi capture, 50 samples, 64 rows)",
                  "tool": "tests/fixtures/bridge/make_capture.py",
                  "samples": SAMPLES, "rows": ROWS,
                  "note": "whole samples and rows of the original; nothing recomputed"}
out.with_name(out.name + ".capture.json").write_text(json.dumps(man, indent=2) + "\n")
print("wrote", out)
