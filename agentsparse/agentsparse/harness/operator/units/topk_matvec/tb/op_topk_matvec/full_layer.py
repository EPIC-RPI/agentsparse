"""Build the full-size replay vectors for ``test_capture.py``: the real layer-10
``down_proj`` activations of a capture (``input_int``) and the layer's whole weight
(2048 x 5632), quantized with the capture's shared specification.

The study's captures hold 64 weight rows only, so the full weight is read from the cached
model checkpoint (no network) and quantized here with ``agentsparse.bridge`` (per-row
absmax, the capture's spec); rows 0..63 must equal the capture's ``weight_int`` and the
golden model's outputs on rows 0..63 must equal its ``output_int``, or the script stops.
Needs ``safetensors`` and ``torch`` (the ``tmi`` env)::

    PYTHONPATH=<repo> <conda-prefix>/envs/tmi/bin/python full_layer.py CAPTURE.npz OUT.npz
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

from agentsparse.bridge.docpaths import named_path
from agentsparse.bridge.quant import quantize_one
from agentsparse.bridge.spec import load_spec
from agentsparse.harness.operator.units.topk_matvec.model import tkm

HUB = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def checkpoint(model: str) -> Path:
    pattern = HUB / f"models--{model.replace('/', '--')}" / "snapshots" / "*" / "*.safetensors"
    files = sorted(glob.glob(str(pattern)))
    if not files:
        raise SystemExit(f"no cached checkpoint for {model} under {HUB}")
    return Path(files[0])


def capture_spec(capture: str | Path) -> tuple[dict, object]:
    """A capture's manifest and the spec it was taken with: named relative to the manifest
    since 2026-12-02, absolute before (``bridge.docpaths``), never from the working
    directory."""
    manifest = Path(str(capture).replace(".npz", ".capture.json"))
    meta = json.loads(manifest.read_text())
    return meta, load_spec(named_path(manifest, meta["spec"]["path"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("capture", help="<name>.npz of a down_proj capture taken with a spec")
    ap.add_argument("out", help="output .npz with x (frames, n_in) and w (n_out, n_in)")
    args = ap.parse_args()
    from safetensors import safe_open

    cap = np.load(args.capture)
    meta, spec = capture_spec(args.capture)
    name = meta["module"] + ".weight"
    with safe_open(str(checkpoint(meta["model"])), framework="pt") as fh:
        w_float = fh.get_tensor(name).float().numpy()
    w_int, _ = quantize_one(w_float, spec.weight, role="weight")
    rows = meta["weight_rows"]
    sub = w_int[rows["start"]:rows["start"] + rows["count"]].astype(np.int64)
    if not np.array_equal(sub, cap["weight_int"]):
        raise SystemExit("re-quantized weight rows differ from the capture's weight_int")
    k = int(meta["policy"]["config"]["k"])
    got = tkm.topk_matvec(cap["input_int"], sub, K=k)["out"]
    if not np.array_equal(got, cap["output_int"]):
        raise SystemExit("golden model disagrees with the capture's output_int")
    np.savez(args.out, x=cap["input_int"].astype(np.int8), w=w_int.astype(np.int8),
             k=np.array(k))
    print(f"{args.out}: x {cap['input_int'].shape}, w {w_int.shape}, K {k}; rows "
          f"{rows['start']}..{rows['start'] + rows['count'] - 1} and output_int agree")


if __name__ == "__main__":
    main()
