"""A check that does not go through the model's output: which q/k row order the published
file uses. The published, dequantised q and k rows are SpinQuant's rows of
``W diag(g) R1`` (the norm gain folded in, then an orthogonal R1 on the input side), so each
row's norm equals the norm of the float row times the gain. The Hugging Face float
checkpoint stores q and k in rotate-half order. Compare the published row norms with the
float rows' norms in Meta's interleaved order (``to_interleaved``) and in the identity order.

Usage (environment ``tmi``): ``python model/export/check_qk_layout.py [--ckpt FILE]
[--float FILE]``; the defaults are the two checkpoints' files in the Hugging Face hub cache
(``HF_HUB_CACHE``, model/export/dk_data.py). Neither checkpoint is in this snapshot.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dk_data import HF_HUB  # noqa: E402

CKPT = HF_HUB / ("models--meta-llama--Llama-3.2-1B-Instruct-SpinQuant_INT4_EO8/snapshots/"
                 "b8c08c95d0476ccb6fc86e9410818d602ecca19d/consolidated.00.pth")
FLOAT = HF_HUB / ("models--meta-llama--Llama-3.2-1B-Instruct/snapshots/"
                  "9213176726f574b556790deb65791e0c5aa438b6/model.safetensors")
HD = 64


def to_interleaved(w, heads):
    """The rows of each head from rotate-half order to interleaved pairs.

    Rotary position embedding rotates channel pairs. Meta's checkpoints store a head's pair
    i as rows (2i, 2i + 1); the Hugging Face checkpoints store the first elements of all
    pairs in the head's first HD/2 rows and the second elements in its last HD/2 rows
    (rotate-half), the order Hugging Face's Llama conversion script writes when it converts
    Meta's checkpoints (transformers, ``models/llama/convert_llama_weights_to_hf.py``). Row
    2i + j of a head in Meta's order is therefore row j * HD/2 + i in Hugging Face's.
    """
    half = HD // 2
    rows = [h * HD + j * half + i for h in range(heads) for i in range(half) for j in range(2)]
    return w[rows]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ckpt", type=Path, default=CKPT, help="Meta's SpinQuant INT4 checkpoint")
    ap.add_argument("--float", type=Path, default=FLOAT, help="the float checkpoint (safetensors)")
    a = ap.parse_args(argv)
    sd = torch.load(a.ckpt, map_location="cpu", mmap=True, weights_only=True)
    out = {}
    with safe_open(a.float, "pt") as f:
        for ly in (0, 7, 15):
            g = f.get_tensor(f"model.layers.{ly}.input_layernorm.weight").float()
            for hf, me, heads in (("q_proj", "wq", 32), ("k_proj", "wk", 8)):
                wf = f.get_tensor(f"model.layers.{ly}.self_attn.{hf}.weight").float() * g[None, :]
                c = sd[f"layers.{ly}.attention.{me}.weight"].float()
                s = sd[f"layers.{ly}.attention.{me}.scales"].float()
                wp = (c.view(c.shape[0], -1, 32) * s[:, :, None]).view(c.shape)
                npub = wp.norm(dim=1)
                # the keys as the original run wrote them: "un_permute" is the name SpinQuant's
                # converter gives this reordering; the reordering itself is to_interleaved
                for name, w in (("un_permute", to_interleaved(wf, heads)), ("identity", wf)):
                    r = npub / w.norm(dim=1)
                    out[f"l{ly}.{me}.{name}"] = float((r - 1).abs().mean())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
