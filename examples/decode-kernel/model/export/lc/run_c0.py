"""The float anchor C0 of the long-context confirmation (the study's run notes, not published): Llama-3.2-1B-Instruct in
float32 under Hugging Face (SDPA attention), greedy, on the same items; the protocol's HF
arms prefill all N prompt rows. One result file per items file, written by rename (a rerun
skips the files done).

    python lc/run_c0.py --items DIR --out DIR      (env tmi, one GPU)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from items import TOK

STOP = [128009, 128008, 128001]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--items", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    from transformers import AutoModelForCausalLM

    snap = sorted((TOK / "snapshots").iterdir())[-1]
    model = AutoModelForCausalLM.from_pretrained(str(snap), dtype=torch.float32,
                                                 attn_implementation="sdpa").cuda().eval()
    (a.out).mkdir(parents=True, exist_ok=True)
    for f in sorted(a.items.glob("*.jsonl")):
        res = a.out / f.name
        if res.exists():
            continue
        lines = []
        for line in f.read_text().splitlines():
            it = json.loads(line)
            ids = torch.tensor([it["ids"]], device="cuda")
            t0 = time.time()
            with torch.no_grad():
                g = model.generate(ids, attention_mask=torch.ones_like(ids),
                                   max_new_tokens=it["new"], do_sample=False,
                                   eos_token_id=STOP, pad_token_id=STOP[0])
            gen = g[0, ids.shape[1]:].tolist()
            lines.append(json.dumps({"id": it["id"], "task": it["task"], "length": it["length"],
                                     "n": len(it["ids"]),
                                     "arms": {"C0": {"ids": gen, "decode_s": time.time() - t0}}}))
        tmp = res.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + "\n")
        os.replace(tmp, res)
        print(f"{f.name}: {len(lines)} items", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
